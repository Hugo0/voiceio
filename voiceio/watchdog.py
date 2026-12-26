"""Health watchdog: periodic checks of the daemon's backends + resume recovery."""
from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable

from voiceio import bubble, power, tray
from voiceio.hotkeys import pynput_backend

if TYPE_CHECKING:
    from voiceio import config
    from voiceio.core.decoders.base import Decoder
    from voiceio.idle_audio import IdleAudio
    from voiceio.ibus.session import IBusSession
    from voiceio.recorder import AudioRecorder
    from voiceio.streaming import StreamingSession
    from voiceio.typers.manager import TyperManager

log = logging.getLogger("voiceio")

_HEALTH_CHECK_INTERVAL = 10  # seconds between health checks

# Asleep for longer than this between two health checks: re-probe everything.
_RESUME_THRESHOLD = 3  # seconds


class Watchdog:
    """Every ``_HEALTH_CHECK_INTERVAL``: decoder worker, audio stream,
    tray, shortcut (macOS), typer and IBus engine; a full re-probe after suspend/resume.

    It never mutates the daemon's state machine itself: ``is_idle`` /
    ``is_recording`` read it, ``on_decoder_failed`` and ``on_decoder_ok`` ask
    the daemon to enter and leave ERROR, and typer/platform changes go through ``typers``' IDLE-gated
    swap helpers.
    """

    def __init__(
        self,
        cfg: config.Config,
        *,
        decoder: Decoder,
        recorder: AudioRecorder,
        typers: TyperManager,
        ibus: IBusSession,
        session: Callable[[], StreamingSession | None],
        is_idle: Callable[[], bool],
        is_recording: Callable[[], bool],
        on_decoder_failed: Callable[[], None],
        on_hotkey: Callable[[], None],
        shutdown: threading.Event,
        idle_audio: IdleAudio | None = None,
        on_decoder_ok: Callable[[], None] = lambda: None,
        find_keyboard: Callable[[], None] = lambda: None,
        run_unstarted: Callable[[], None] = lambda: None,
    ):
        self._cfg = cfg
        self._decoder = decoder
        self._recorder = recorder
        self._typers = typers
        self._ibus = ibus
        self._session = session
        self._is_idle = is_idle
        self._is_recording = is_recording
        self._on_decoder_failed = on_decoder_failed
        self._on_hotkey = on_hotkey
        self._shutdown = shutdown
        self._idle_audio = idle_audio
        self._on_decoder_ok = on_decoder_ok
        self._find_keyboard = find_keyboard
        self._run_unstarted = run_unstarted

        # Audio stream recovery backoff
        self._stream_fail_count = 0
        self._next_stream_retry: float = 0

    def start(self) -> None:
        threading.Thread(
            target=self._loop, daemon=True, name="health-watchdog",
        ).start()

    def _loop(self) -> None:
        """Periodic health check: decoder worker, IBus engine, audio stream."""
        slept_before = power.asleep_secs()
        while not self._shutdown.is_set():
            self._shutdown.wait(_HEALTH_CHECK_INTERVAL)
            if self._shutdown.is_set():
                break

            slept = power.asleep_secs()
            nap, slept_before = slept - slept_before, slept

            try:
                self._run_unstarted()
                if nap > _RESUME_THRESHOLD:
                    log.info("System resume detected (asleep for %.0fs), re-probing all backends", nap)
                    self.on_resume()
                self.check()
            except Exception:
                log.debug("Health check error", exc_info=True)

    def on_resume(self) -> None:
        """Re-probe all backends after system suspend/hibernate.

        Sleep/hibernate breaks connections to system services (IBus, audio,
        tray D-Bus, ydotoold) across all platforms. Instead of catching each
        failure individually, do a single sweep to restore everything.
        """
        self._typers.refresh_platform()

        # Audio: reopen stream (device may have changed or died). A stream
        # closed by the idle policy opens fresh on the next hotkey. A recording
        # begun since the resume watches its own stream: reopening one that
        # works would cost words.
        self._stream_fail_count = 0
        self._next_stream_retry = 0
        seen = self._recorder.seen      # before the look at the state
        if not self._recorder.is_parked and not self._is_recording():
            try:
                self._recorder.reopen_stream(seen)
                log.info("Resume: audio stream reopened")
            except Exception:
                log.warning("Resume: audio stream reopen failed", exc_info=True)

        # Typer: re-probe if on a fallback backend (e.g. clipboard instead
        # of ibus) — the preferred backend may be available now.
        self._typers.try_upgrade(reason="resume")

        if self._typers.typer.name == "ibus":
            self._ibus.on_resume()

        # Tray: restart if subprocess died
        if self._cfg.tray.enabled and not tray.is_alive():
            log.info("Resume: restarting tray")
            tray.restart(self._on_hotkey)

        # Transcriber: ensure worker is alive
        if not self._decoder.healthy():
            try:
                self._decoder.recover()
                log.info("Resume: decoder worker restarted")
            except RuntimeError:
                log.error("Resume: decoder worker failed")

    def check(self) -> None:
        """Run one health check cycle."""
        # Check decoder worker
        usable = self._decoder.healthy()
        if not usable:
            if self._is_recording():
                log.warning("Transcriber worker died during recording")
            try:
                self._decoder.recover()
                usable = True
                log.info("Transcriber worker recovered")
            except RuntimeError:
                log.error("Transcriber worker permanently failed")
                self._on_decoder_failed()
        if usable:
            self._on_decoder_ok()
        self._find_keyboard()

        # Check audio stream (covers ALSA underrun, PulseAudio/PipeWire
        # restart, device disconnect, stale callback heartbeat). Backoff only
        # defers the reopen attempt — tray, idle audio, typer and IBus checks
        # below must keep running. While recording, VoiceIO._watch_mic looks
        # far more often, and without the backoff.
        seen = self._recorder.seen      # first: a recording may begin at any moment
        ok, reason = (True, "") if self._is_recording() else self._recorder.stream_health()
        if not ok:
            now = time.monotonic()
            if now >= self._next_stream_retry:
                never_fired = "since open" in reason
                log.warning("Audio stream unhealthy: %s — reopening (attempt %d)",
                            reason, self._stream_fail_count + 1)
                try:
                    self._recorder.reopen_stream(seen)
                    if never_fired:
                        # The previous reopen succeeded in opening a stream that
                        # never delivered a single callback. Back off and keep the
                        # error badge lit until callbacks actually resume instead of
                        # hammering PortAudio every 10s forever.
                        self._stream_fail_count += 1
                        delay = min(10 * (2 ** (self._stream_fail_count - 1)), 300)
                        self._next_stream_retry = now + delay
                        tray.set_error(True)
                        log.warning(
                            "Audio stream reopened with zero callbacks on prior open "
                            "(next retry in %ds)", delay,
                        )
                    else:
                        self._stream_fail_count = 0
                        self._next_stream_retry = 0
                        tray.set_error(False)
                        log.info("Audio stream recovered")
                except Exception:
                    self._stream_fail_count += 1
                    # Backoff: 10s, 20s, 40s, 80s, max 5min
                    delay = min(10 * (2 ** (self._stream_fail_count - 1)), 300)
                    self._next_stream_retry = now + delay
                    tray.set_error(True)
                    log.error("Audio stream recovery failed (retry in %ds)", delay)
        elif self._stream_fail_count > 0:
            # Wait for at least one real callback on a freshly reopened stream
            # before clearing backoff, so a dead stream doesn't reset backoff
            # during its initial 5s grace window.
            opened_at = getattr(self._recorder, "_opened_at", 0.0)
            if opened_at == 0.0 or getattr(self._recorder, "has_received_callback", True):
                self._stream_fail_count = 0
                self._next_stream_retry = 0
                tray.set_error(False)

        # Idle audio policy: close the streams once the warm window ran out,
        # reopen them when it is wanted again (plugged into AC).
        if self._idle_audio is not None:
            self._idle_audio.tick()

        # Check tray subprocess (restart if died / lost D-Bus registration)
        if self._cfg.tray.enabled and not tray.is_alive():
            log.warning("Tray subprocess died, restarting")
            tray.restart(self._on_hotkey)

        pynput_backend.restart_dead_listeners()     # macOS

        # Recording bubble helper (macOS): respawn it if it exited
        if not bubble.is_alive():
            bubble.restart()

        # Typer upkeep: only touch typer/platform while IDLE, and only through
        # the lock-guarded swap helpers (never hot-swap under a live recording).
        if self._is_idle():
            self._typers.health_upkeep()

        if self._typers.typer.name == "ibus":
            idle = self._is_idle()
            self._ibus.health_tick(idle)
            # Mid-recording: don't re-force the source; if the user switched
            # away from voiceio, fall back to clipboard for this session.
            if not idle and self._ibus.hijacked():
                self._fall_back_to_clipboard()

    def _fall_back_to_clipboard(self) -> None:
        clip = self._typers.clipboard_fallback()
        if clip is None:
            return
        session = self._session()
        if session is not None:
            session.set_typer(clip)
