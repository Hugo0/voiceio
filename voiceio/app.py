"""Main VoiceIO engine: explicit state machine with generation-based cancellation."""
from __future__ import annotations

import dataclasses
import faulthandler
import functools
import logging
import math
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from voiceio import bubble, config, memory, platform as plat, presence, tray
from voiceio.audio_source import SpeechSpans, speech_of
from voiceio.commands import CommandProcessor
from voiceio.core.decoders.base import Bias, transcribe_timeout
from voiceio.core.pipeline import Pipeline
from voiceio.hotkeys import activity, chain as hotkey_chain
from voiceio.hotkeys.base import DEBOUNCE_SECS as _DEBOUNCE_SECS, HotkeyBackend
from voiceio.hotkeys.socket_backend import SocketHotkey
from voiceio.recorder import AudioRecorder
from voiceio.state import (
    DaemonState,
    DaemonStateMachine,
    OutputDisposition,
    ToggleAction,
)
from voiceio.streaming import StreamingSession
from voiceio.core.decoders import build_decoder
from voiceio.privacy import describe_transcript
from voiceio.typers import chain as typer_chain, typer_options
from voiceio.typers.manager import TyperManager
from voiceio.vad import load_vad
from voiceio.watchdog import Watchdog

log = logging.getLogger("voiceio")
_HOTKEY_MODES = ("toggle", "hold", "auto")

# Historical alias kept for tests and callers inspecting the daemon state enum.
_State = DaemonState


@dataclasses.dataclass
class _AppLookup:
    """Which app a dictation goes to, looked up while it is recorded."""
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    level: str | None = None    # its polish level, "" = the general one; None: not known


_NO_MIC = "No microphone answers. Connect one, then press the shortcut again."

# How long a press, and a text to be typed, waits for the system to say whether
# the session is in use, and how often it is asked during a recording.
_SESSION_WAIT_SECS = 0.25
_SESSION_ANSWER_SECS = 2.0
_SESSION_CHECK_SECS = 2.0

# Restarts this close together are one problem that goes on. From the second on,
# the mic stays closed this long unless a dictation needs it, and with every one
# longer: systemd gives up after 5 starts in 5 minutes.
_RESTART_SERIES_SECS = 300.0
_MIC_HOLD_SECS = (0.0, 0.0, 60.0, 120.0, 180.0)


def _recent_restarts() -> int:
    """How often in a row the audio stack made the daemon restart, up to now."""
    path = config.LOG_DIR / "restarts"
    try:
        if time.time() - path.stat().st_mtime > _RESTART_SERIES_SECS:
            return 0
        return int(path.read_text())
    except (OSError, ValueError):
        return 0


def _note_restart() -> None:
    try:
        (config.LOG_DIR / "restarts").write_text(str(_recent_restarts() + 1))
    except OSError:
        log.warning("Could not note the restart", exc_info=True)


# While recording: how often the mic is checked, how long it may send nothing
# at all, how often a mic that is gone is tried again, and how long it must send
# steadily to count as back. After _MIC_GONE_SECS the recording ends: the user
# may have left with the headset.
_MIC_CHECK_SECS = 0.5
_MIC_QUIET_SECS = 2.0
_MIC_RETRY_SECS = 3.0
_MIC_STEADY_SECS = 2.0
_MIC_GONE_SECS = 120.0
_MIC_ALERT_EVERY_SECS = 60.0
# A recording without one word for this long was started by accident.
_NO_WORDS_SECS = 120.0

# How long a finished dictation may wait for it.
_APP_LOOKUP_SECS = 1.0
# How long texts that were not typed are what paste-last types.
_UNTYPED_SECS = 600.0
# How long a cancel may wait for the typer to take back what it showed.
_CANCEL_WAIT_SECS = 0.25


@dataclasses.dataclass
class _Output:
    """A stopped dictation until its text is typed: the next one waits for it."""
    until: float   # but no longer than this (monotonic): its decode hangs
    rid: int
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    # Of _undoing, what began before its stop. Not what came later: a paste-last
    # that waits for the health check comes after this one there.
    before: tuple[threading.Event, ...] = ()


# On top of what a decode may take: the text pipeline, and the typing.
_OUTPUT_EXTRA_SECS = 30.0


def _paste_last(part: bool) -> str:
    """For a notification about a text not typed. `part`: not all of it."""
    return ("Part of it may be there already. `voiceio paste-last` types all of it." if part
            else "`voiceio paste-last` types it.")


class _Delivery:
    """The lock held while a text is typed. When it is let go, this keeps what
    the typer says about the text: the next dictation uses the same typer."""

    begun = refused = unfinished = in_clipboard = False

    def __init__(self, lock: threading.Lock, typers: TyperManager) -> None:
        self._lock, self._typers = lock, typers

    def __enter__(self) -> None:
        self._lock.acquire()

    def begin(self) -> None:
        """The text is typed now: what the typer says from here on is about it."""
        if self.begun:
            return
        self.begun = True
        for name in ("refused", "unfinished", "in_clipboard"):
            if getattr(self._typers.typer, name, False) is True:
                setattr(self._typers.typer, name, False)

    def __exit__(self, *exc) -> None:
        if self.begun:
            for name in ("refused", "unfinished", "in_clipboard"):
                setattr(self, name, getattr(self._typers.typer, name, False) is True)
        self._lock.release()


class _PendingStop:
    """A stop that waits out a tail: the words still on their way when the
    user let go or pressed stop (release_tail_ms, audio.input_latency_ms)."""

    def __init__(self, rid: int, tail: float, on_due) -> None:
        self.rid = rid
        self.timer = threading.Timer(tail, on_due, args=(self,))
        self.timer.daemon = True


# Cleanup at exit must end: launchd and systemd wait for the process, and
# launchd kills a stopping agent after 20s. Each step is quick or bounded by
# its own timeouts (3s for a helper process or an ibus call).
_SHUTDOWN_TIMEOUT_SECS = 10.0
# A stopping daemon holds the PID lock for up to its bounded shutdown, and
# launchd kills a stopping agent after 20s.
_PID_LOCK_WAIT_SECS = 30.0
# At shutdown, output in flight gets this long to finish typing (inside the
# launchd 20s budget, before the bounded teardown steps).
_SHUTDOWN_DRAIN_SECS = 5.0


def _write_state_file(text: str) -> None:
    try:   # best-effort: only `service restart` and a starting daemon read it
        tmp = config.STATE_PATH.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(config.STATE_PATH)
    except OSError:
        pass


def _limit_label(secs: float) -> str:
    """audio.max_recording_secs for a notification: "30 min", "90 s"."""
    if secs >= 60 and secs % 60 == 0:
        return f"{int(secs // 60)} min"
    return f"{secs / 60:.1f} min" if secs >= 60 else f"{secs:g} s"


def _read_state_file() -> str:
    try:
        return config.STATE_PATH.read_text().strip()
    except OSError:
        return ""


def _run_bounded(steps: list[tuple[str, Callable[[], object] | None]], timeout: float,
                 always: list[tuple[str, Callable[[], object] | None]] = ()) -> None:
    """Run the named steps in order, then `always`, skipping None. A step that
    raises is logged and the next one runs. If they are not done after
    ``timeout`` seconds, log the step that hangs, run the `always` steps not
    started yet (restoring the input source must not wait behind a hung
    step), and exit the process."""
    lock = threading.Lock()
    current = ["start"]
    started: set[str] = set()
    gave_up, exited = threading.Event(), threading.Event()

    def give_up() -> None:
        with lock:
            gave_up.set()
            log.error("Shutdown: step '%s' still running after %.0fs, exiting anyway",
                      current[0], timeout)
            pending = [(n, f) for n, f in always if f is not None and n not in started]
        for name, step in pending:
            try:
                step()
            except Exception:  # noqa: BLE001 — exiting anyway
                log.exception("Shutdown: step '%s' failed", name)
        try:
            os._exit(1)
        finally:
            exited.set()   # reached only when _exit is stubbed (tests)

    deadline = threading.Timer(timeout, give_up)
    deadline.daemon = True
    deadline.start()
    try:
        for name, step in [*steps, *always]:
            if step is None:
                continue
            with lock:
                claimed = not gave_up.is_set()
                if claimed:
                    current[0] = name
                    started.add(name)
            if not claimed:   # give_up runs the rest, then exits
                exited.wait()
                return
            try:
                step()
            except Exception:  # noqa: BLE001 — the steps after it still run
                log.exception("Shutdown: step '%s' failed", name)
    finally:
        deadline.cancel()


class VoiceIO:
    def _get_sm(self) -> DaemonStateMachine:
        sm = self.__dict__.get("_sm")
        if sm is None:
            sm = DaemonStateMachine()
            self.__dict__["_sm"] = sm
        return sm

    def _publish_state(self, value: DaemonState) -> None:
        # Only the instance holding the PID lock speaks for the daemon: a
        # second launch must not overwrite the running one's state.
        if not getattr(self, "_publishes_state", False):
            return
        self._show_bubble()
        text = value.value
        if value is DaemonState.IDLE and self._output_pending():
            # Batch mode is IDLE while its decode and typing still run:
            # `service restart` must not take that as done.
            text = DaemonState.FINALIZING.value
        self._state_written = text
        _write_state_file(text)

    def _republish_idle(self) -> None:
        """Output in flight is done: a state file still saying "finalizing"
        over an IDLE daemon (batch mode) says idle again."""
        with self._hotkey_lock:
            if (getattr(self, "_publishes_state", False) and self._get_sm().is_idle
                    and getattr(self, "_state_written", None) == DaemonState.FINALIZING.value
                    and not self._output_pending()):
                self._state_written = DaemonState.IDLE.value
                _write_state_file(DaemonState.IDLE.value)

    def _output_pending(self) -> bool:
        if self._get_sm().batch_generations:
            return True
        lock = self.__dict__.get("_outputs_lock")
        if lock is None:
            return False
        with lock:
            return self.__dict__.get("_outputs", 0) > 0

    def _show_bubble(self) -> None:
        """The bubble mirrors the daemon state: recording, then processing
        while a final or batch decode runs, hidden otherwise."""
        sm = self._get_sm()
        if sm.state is DaemonState.RECORDING:
            bubble.show("recording")
        elif sm.state is DaemonState.FINALIZING or sm.has_cancellable_batch:
            bubble.show("processing")
        else:
            bubble.show("idle")

    @property
    def _state(self) -> DaemonState:
        return self._get_sm().state

    @_state.setter
    def _state(self, value: DaemonState) -> None:
        self._get_sm().state = value
        self._publish_state(value)

    @property
    def _generation(self) -> int:
        return self._get_sm().generation

    @_generation.setter
    def _generation(self, value: int) -> None:
        self._get_sm().generation = value

    @property
    def _recording(self) -> int:
        return self._get_sm().recording_id

    @_recording.setter
    def _recording(self, value: int) -> None:
        self._get_sm().recording_id = value

    @property
    def _cancelled(self) -> set[int]:
        return self._get_sm().cancelled

    @_cancelled.setter
    def _cancelled(self, value: set[int]) -> None:
        self._get_sm().cancelled = value

    @property
    def _stop_announced(self) -> int:
        return self._get_sm().stop_announced

    @_stop_announced.setter
    def _stop_announced(self, value: int) -> None:
        self._get_sm().stop_announced = value

    def __init__(self, cfg: config.Config):
        self.cfg = cfg

        # Import graphical env vars early so typer/platform detection
        # sees DISPLAY, WAYLAND_DISPLAY, XDG_SESSION_TYPE, XDG_CURRENT_DESKTOP
        # even when started as a systemd user service before the desktop
        # session has exported them.
        plat.import_graphical_env()

        # Fresh detection (clears lru_cache in case anything warmed it)
        platform = plat.redetect()
        log.info(
            "Platform: display=%s desktop=%s",
            platform.display_server, platform.desktop,
        )

        # Select backends
        self._hotkey = hotkey_chain.select(platform, cfg.hotkey.backend)
        typer = typer_chain.select(platform, cfg.output.method, **typer_options(cfg))

        # Socket backend runs alongside native hotkey for extra robustness
        self._socket: SocketHotkey | None = None
        self._no_evdev = False
        self._told_shut_out = False
        if self._hotkey.name != "socket":
            self._socket = SocketHotkey()
        elif platform.desktop not in ("gnome", "kde"):
            # Socket backend has no physical hotkey listener — user must bind
            # `voiceio toggle` to a key in their WM config.
            from voiceio.hotkeys.evdev import access_hint as evdev_access_hint
            from voiceio.setup.hotkey import _wm_bind_lines
            log.warning(
                "Hotkey backend is 'socket' on desktop '%s'. "
                "Physical hotkey capture is not available. "
                "Bind 'voiceio toggle' to a key in your window manager config "
                "(e.g. i3: bindsym Ctrl+Alt+v exec voiceio toggle). "
                "Or enable evdev hotkeys: %s",
                platform.desktop, evdev_access_hint(),
            )
            print(
                f"\n  NOTE: No physical hotkey listener available on '{platform.desktop}'.\n"
                f"  Bind 'voiceio toggle' to a key in your WM config:\n"
                + "".join(f"    {wm + ':':<15}{line}\n" for wm, line in _wm_bind_lines(cfg.hotkey.key)) +
                f"  Or enable evdev hotkeys: {evdev_access_hint()}\n",
            )

        print(f"Loading model '{cfg.model.name}'...", end="", flush=True)
        t0 = time.monotonic()
        self.decoder = build_decoder(cfg.model)
        # What loading (and merging a LoRA) left behind. Now, before the mic opens.
        memory.give_back()
        print(f" ready ({time.monotonic() - t0:.1f}s)")

        # VAD, vocabulary, commands
        vad = load_vad(cfg.audio)
        self.recorder = AudioRecorder(cfg.audio, vad=vad)

        self._recording_bias = Bias()
        self._recording_pipeline: Pipeline | None = None
        self._app_lookups: dict[int, _AppLookup] = {}
        from voiceio.quiet_audio import QuietAudio
        self._quiet = QuietAudio(cfg.audio.pause_media, cfg.audio.duck_volume)
        from voiceio.mic_gain import MicGain
        self._mic_gain = MicGain(cfg.audio.auto_gain, cfg.audio.device)
        self._notified_gain_restore = False

        self._command_processor = CommandProcessor(enabled=cfg.commands.enabled, editing=cfg.commands.editing)
        self._streaming = cfg.output.streaming

        # LLM post-processing (optional, requires Ollama)
        # Processor is kept even when unavailable — is_available() has a retry cooldown
        self._llm = None
        if cfg.llm.enabled:
            from voiceio.llm import LLMProcessor
            self._llm = LLMProcessor(cfg.llm, cfg.model.language)
            if self._llm.is_available():
                log.info("LLM: %s via %s (mode=%s)",
                         cfg.llm.model or "auto", cfg.llm.base_url, self._llm.describe_mode())
            else:
                log.warning("LLM enabled but Ollama not available (will retry)")

        # LLM post-processing (optional, cloud or local OpenAI-compatible API, final pass only)
        self._postcorrect = None
        if cfg.postcorrect.enabled:
            from voiceio.postcorrect import PostCorrector
            self._postcorrect = PostCorrector(cfg)
            if self._postcorrect.is_available():
                log.info("PostCorrect: %s (mode=%s)",
                         cfg.postcorrect.model or cfg.cloud.model,
                         self._postcorrect.describe_mode())
            else:
                log.warning("PostCorrect enabled but no API key resolved (disabled)")

        # The shared engine: this decoder plus the user's vocabulary,
        # corrections, prompt history and text pipeline (same as the server).
        from voiceio.core.engine import Engine
        self.engine = Engine.from_config(
            cfg, decoder=self.decoder, commands=self._command_processor,
            postcorrect=self._postcorrect, llm=self._llm,
        )
        self._corrections = self.engine.corrections

        # Explicit state machine (pure core in voiceio.state)
        self._sm = DaemonStateMachine()
        self._session: StreamingSession | None = None
        # The session whose final pass is running (state FINALIZING).
        self._finalizing: StreamingSession | None = None
        self._record_start: float = 0
        self._last_clip_warn: float = 0
        self._context_title: str | None = None
        self._context_titles: dict[int, str | None] = {}
        # Prune retained recordings over the size cap (startup housekeeping)
        from voiceio import retention
        threading.Thread(
            target=retention.prune, args=(cfg.data,), daemon=True,
        ).start()
        if cfg.model.screen_vocabulary:
            # Word frequency tables load in ~1s; not on the first dictation.
            from voiceio.context_terms import warm
            threading.Thread(target=warm, args=(cfg.model.language,), daemon=True).start()

        # Hotkey deduplication
        self._hotkey_lock = threading.Lock()
        self._last_hotkey: float = 0
        self._hotkey_mode = cfg.hotkey.mode
        if self._hotkey_mode not in _HOTKEY_MODES:
            log.warning("hotkey.mode %r unknown (%s), using toggle",
                        cfg.hotkey.mode, " | ".join(_HOTKEY_MODES))
            self._hotkey_mode = "toggle"
        # (press time, recording id) while the key that started it is down
        self._held: tuple[float, int] | None = None
        # A stop waiting out its tail; the recording is still RECORDING.
        self._pending_stop: _PendingStop | None = None

        # TTS (text-to-speech)
        self._tts_engine = None
        self._tts_player = None
        self._reading: threading.Event | None = None   # set to stop the read-aloud
        self._announcer = None
        from voiceio.spool import Spool
        self._spool = Spool()
        self._kept: list[Path] = []     # decode failed: decoded again by _retry_failed
        self._untyped = {}
        self._password_rids, self._pasted = set(), set()
        self._tts_hotkey = None
        if cfg.tts.enabled:
            from voiceio.tts import select as tts_select
            from voiceio.tts.player import TTSPlayer
            self._tts_engine = tts_select(cfg.tts)
            if self._tts_engine:
                self._tts_player = TTSPlayer()
                # A key backend of its own for the TTS key. Never a second
                # socket listener: it would steal the path from dictation.
                # On the socket path, `voiceio speak` is the TTS key.
                tts_hotkey = hotkey_chain.select(platform, cfg.hotkey.backend)
                if tts_hotkey.name != "socket":
                    self._tts_hotkey = tts_hotkey
                log.info("TTS: engine=%s, hotkey=%s", self._tts_engine.name, cfg.tts.hotkey)
            elif cfg.tts.engine == "auto":
                # The default config: read aloud once an engine is installed.
                log.info("TTS: no engine installed, read-aloud hotkey off")
            else:
                log.warning("TTS: engine '%s' is configured but unavailable", cfg.tts.engine)

        # Optional key that cancels a dictation (read only, never grabbed: the
        # key also reaches the focused app). Needs a backend that sees keys.
        self._cancel_hotkey = None
        if cfg.hotkey.cancel_key:
            if self._hotkey.name in ("evdev", "pynput"):
                self._cancel_hotkey = hotkey_chain.select(platform, self._hotkey.name)
            else:
                log.warning("hotkey.cancel_key needs the evdev or pynput hotkey backend "
                            "(have %s); use `voiceio cancel` instead", self._hotkey.name)

        self._shutdown = threading.Event()
        self._closing = False   # shutdown began: no new dictation
        # Mic + chime streams between dictations ([audio] keep_warm).
        from voiceio.idle_audio import IdleAudio
        self._idle_audio = IdleAudio(
            cfg.audio.keep_warm, cfg.audio.warm_minutes,
            recorder=self.recorder,
            cues=lambda: self.cfg.feedback.sound_enabled,
            lock=self._hotkey_lock,
            can_close=self._audio_idle,
        )
        self._pid_release_lock = threading.Lock()
        # IBus engine process + input-source claim (only while recording).
        from voiceio.ibus.session import IBusSession
        self._consents = {}
        self._ibus = IBusSession(
            lambda: self.platform,
            is_idle=self._is_idle,
            generation=lambda: self._recording,
        )
        # Batch mode is IDLE again before its thread types the text; a typer
        # swap must also wait for output in flight (a mid-commit swap to IBus
        # would commit through a source never claimed for that recording).
        self._outputs = 0
        self._last_output: _Output | None = None   # of the last stop
        # Held while a finished text is typed. Before _hotkey_lock, never in it.
        self._typing = threading.Lock()
        self._unstarted: list = []      # see _output_thread
        self._outputs_lock = threading.Lock()
        self._typers = TyperManager(
            platform, typer,
            ibus=self._ibus,
            method=cfg.output.method,
            auto_fallback=cfg.health.auto_fallback,
            lock=self._hotkey_lock,
            is_idle=lambda: self._is_idle() and not self._outputs,
            state=lambda: self._state,
            shutdown=self._shutdown,
            options=typer_options(cfg),
        )
        self._watchdog = Watchdog(
            cfg,
            decoder=self.decoder,
            recorder=self.recorder,
            typers=self._typers,
            ibus=self._ibus,
            session=lambda: self._session,
            is_idle=self._is_idle,
            is_recording=lambda: self._state == _State.RECORDING,
            on_decoder_failed=self._on_decoder_failed,
            on_decoder_ok=self._on_decoder_ok,
            on_hotkey=self.on_tray_click,
            shutdown=self._shutdown,
            idle_audio=self._idle_audio,
            find_keyboard=self._find_keyboard,
            run_unstarted=self._run_unstarted,
        )

    @property
    def platform(self) -> plat.Platform:
        return self._typers.platform

    def _is_idle(self) -> bool:
        return self._get_sm().is_idle

    def _audio_idle(self) -> bool:
        """Nothing needs the audio streams: no recording, no finalizer or
        batch output in flight (its commit chime), no TTS playing."""
        tts = self._tts_player is not None and self._tts_player.is_playing()
        return self._is_idle() and not self._outputs and not tts

    def _output_thread(self, target, *args) -> None:
        """Run a finalizer that types text, counted as output in flight: from
        here, not from the thread's first step, or the typer could be swapped
        in between. Under _hotkey_lock."""
        with self._outputs_lock:
            self._outputs += 1

        def run() -> None:
            try:
                target(*args)
            finally:
                with self._outputs_lock:
                    self._outputs -= 1
                    done = not self._outputs
                self._idle_audio.touch()
                if done:
                    self._republish_idle()
        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError:    # out of threads: the words must not be lost with it
            log.exception("No thread for finishing a dictation: the health check does it")
            self._unstarted.append(run)

    def _run_unstarted(self) -> None:
        """What found no thread to run on, on this one."""
        while True:
            with self._outputs_lock:
                if not self._unstarted:
                    return
                run = self._unstarted.pop(0)
            run()

    def request_shutdown(self) -> None:
        """Request graceful shutdown from an external signal handler."""
        self._shutdown.set()

    # ── Hotkey entry points ─────────────────────────────────────────────

    def on_hotkey(self, at: float | None = None) -> None:
        """Toggle recording. Called by hotkey backends (evdev, socket).

        ``at``: when the key event arrived. Read before the lock either way:
        a press waiting behind a slow start is the same press, not a new one."""
        now = time.monotonic() if at is None else at
        with self._hotkey_lock:
            if getattr(self, "_closing", False):
                return
            if now - self._last_hotkey < _DEBOUNCE_SECS:
                return
            self._last_hotkey = now
            self._toggle()

    def on_tray_click(self) -> None:
        activity.was_tray()
        self.on_hotkey()

    def on_hotkey_press(self, at: float | None = None) -> None:
        """Key down, from a backend that also reports the release (evdev,
        pynput, `voiceio toggle --press`). Toggles like on_hotkey, and arms
        push-to-talk when this press started the recording."""
        pressed_at = time.monotonic() if at is None else at
        with self._hotkey_lock:
            if getattr(self, "_closing", False):
                return
            resumed = False
            if pressed_at - self._last_hotkey >= _DEBOUNCE_SECS:
                self._last_hotkey = pressed_at
                resumed = self._stop_pending_for() is not None
                self._toggle()
            # A debounced press can be the same keypress that the DE shortcut
            # (socket) just used to start recording: arm for that one too. A
            # press that withdrew a pending stop is held like a fresh one.
            started = (self._state == _State.RECORDING
                       and (resumed or pressed_at - self._record_start < _DEBOUNCE_SECS))
            self._held = (pressed_at, self._recording) \
                if started and self._hotkey_mode != "toggle" else None

    def on_hotkey_release(self, at: float | None = None) -> None:
        """Key up: ends a push-to-talk recording ("hold", or "auto" held past
        hold_ms) after a short tail, so the last word isn't clipped.

        ``at``: when the key came up, from a backend that reads keys on a
        thread of its own (evdev): a slow start must not stretch a tap."""
        released_at = time.monotonic() if at is None else at   # before the lock
        with self._hotkey_lock:
            held, self._held = self._held, None
            if not self._get_sm().decide_release(
                held=held,
                released_at=released_at,
                mode=self._hotkey_mode,
                hold_ms=self.cfg.hotkey.hold_ms,
            ):
                return
            latency = self.cfg.audio.input_latency_ms
            self._stop_after(max(0, self.cfg.hotkey.release_tail_ms) + latency,
                             announce=latency > 0)

    def _stop_by_hand(self) -> None:
        """A stop press (toggle, or a tap in auto mode). Under _hotkey_lock."""
        latency = self.cfg.audio.input_latency_ms
        if latency > 0:
            self._stop_after(latency, announce=True)
        else:
            self._do_stop()

    def _stop_after(self, tail_ms: int, announce: bool) -> None:
        """Keep recording ``tail_ms`` more, then stop: audio still in transit
        is what the user said last. With ``announce`` the stop chime and tray
        come now, at the press, not when the tail ends. A press meanwhile
        withdraws the stop (_resume); cancel drops it. Under _hotkey_lock."""
        if self._stop_pending_for() is not None:
            return
        pending = _PendingStop(self._recording, tail_ms / 1000, self._stop_due)
        self._pending_stop = pending
        self.recorder.mark_stop_press()
        try:
            if announce:
                self._announce_stop()
            pending.timer.start()
        except Exception:
            log.exception("Could not wait for the last words: stopping now")
            self._do_stop()
            return
        log.debug("Stopping in %d ms (audio still on its way)", tail_ms)

    def _stop_pending_for(self) -> _PendingStop | None:
        """The pending stop of the recording in progress, if any."""
        pending = self._pending_stop
        if (pending is not None and self._state == _State.RECORDING
                and pending.rid == self._recording):
            return pending
        return None

    def _take_pending_stop(self) -> None:
        pending, self._pending_stop = self._pending_stop, None
        if pending is not None:
            pending.timer.cancel()

    def _stop_due(self, pending: _PendingStop) -> None:
        """The tail is over. A stale timer (its stop withdrawn, cancelled, or
        overtaken by another stop or a newer recording) does nothing."""
        with self._hotkey_lock:
            if self._pending_stop is not pending:
                return
            self._pending_stop = None
            if self._state == _State.RECORDING and self._recording == pending.rid:
                self._do_stop()

    def _stop_cue(self) -> None:
        """Volume back, then the stop chime. Never in the way of the stop: a
        chime without a thread to play it left the microphone on."""
        try:
            self._quiet.stop(then=lambda: self._play_record_cue(start=False))
        except Exception:
            log.exception("The stop chime failed (stopping anyway)")

    def _announce_stop(self) -> None:
        """What a stop shows and sounds like: volume back, stop chime, tray."""
        self._stop_cue()
        tray.set_recording(False)
        if self._streaming:
            tray.set_processing(True)
        self._stop_announced = self._recording

    def _resume(self) -> None:
        """A press during the stop tail: not done yet, keep recording the same
        dictation. Undoes what _announce_stop showed."""
        self._take_pending_stop()
        self.recorder.mark_stop_press(False)
        # An auto-stop that fired during the tail was single-shot: re-arm.
        self.recorder.set_on_auto_stop(self._auto_stop_for(self._recording))
        if self._stop_announced == self._recording:
            self._stop_announced = 0
            if self._streaming:
                tray.set_processing(False)
            tray.set_recording(True)
            self._play_record_cue(start=True)
            self._quiet.start(duck_after=self._start_cue_secs())
        log.info("Stop withdrawn: still recording")

    def cancel(self) -> None:
        """Abandon the current dictation: type nothing, keep nothing (no
        history, no retained audio), no commit chime. Only the stop chime
        says the mic is off."""
        undone, recording = None, False
        with self._hotkey_lock:
            self._held = None
            sm, session = self._get_sm(), self._finalizing
            if sm.state is DaemonState.RECORDING:
                recording = True
                rid, session, undone = self._cancel_recording()
            elif sm.state is DaemonState.FINALIZING and session is not None:
                if not session.mark_cancelled():
                    log.info("Cancel: the text is already out")
                    return
                rid, undone = self._cancel_output(), self._to_undo()
            elif not self._streaming and sm.has_cancellable_batch:
                rid = self._cancel_output()   # batch decode in flight
            else:
                return
        self._undo(rid, session, undone, recording=recording)

    def _undo(self, rid: int, session: StreamingSession | None,
              undone: threading.Event | None, *, recording: bool = True) -> None:
        """The rest of a cancel: what may wait for the disk or a typer. Never
        with _hotkey_lock held. `recording`: it was cancelled before its stop,
        so no finalizer ends it."""
        def take_back() -> None:
            try:
                if session is not None:
                    with self._typing:
                        session.cancel()
            except Exception:
                log.exception("Cancel: cleanup failed (the dictation is dropped anyway)")
            finally:
                try:
                    if recording:
                        self._end_recording(rid)
                finally:
                    if undone is not None:
                        undone.set()
        # A typer that hangs must not keep the thread that reads the keys.
        thread = threading.Thread(target=take_back, daemon=True, name="cancel")
        try:
            self._spool.cancel(rid)
            thread.start()
        except Exception:
            log.exception("Cancel: the cleanup got no thread of its own")
            take_back()
        else:
            thread.join(_CANCEL_WAIT_SECS)

    # Of the cancelled dictations, set once the words they had typed are deleted,
    # and of a paste-last, set once it is typed. No dictation types anything
    # before that, or the deletion of its own or their drafts would hit it.
    _undoing: tuple[threading.Event, ...] = ()

    def _to_undo(self) -> threading.Event:
        """Under _hotkey_lock."""
        undone = threading.Event()
        self._undoing = (*(e for e in self._undoing if not e.is_set()), undone)
        return undone

    def _cancel_recording(self) -> tuple[int, StreamingSession | None, threading.Event]:
        """Under _hotkey_lock; the result is for _undo, after it."""
        self._take_pending_stop()
        # Cancelled first: whatever fails below, nothing of it is kept.
        rid, was_announced = self._get_sm().cancel_recording()
        self._publish_state(self._get_sm().state)
        session, self._session = self._session, None
        if session is not None:     # now: the next recording may begin before _undo
            session.mark_cancelled()
            session.detach()
        try:
            if was_announced:   # cancelled during the stop tail
                if self._streaming:
                    tray.set_processing(False)
            else:
                self._stop_cue()
        except Exception:
            log.exception("Cancel: the tray failed (the dictation is dropped anyway)")
        try:
            self.recorder.set_on_auto_stop(None)
            self.recorder.set_on_dead_stream(None)
            self.recorder.set_on_speech_pause(None)
            self.recorder.stop()   # the audio is dropped here
            tray.set_recording(False)
        except Exception:
            log.exception("Cancel: cleanup failed (the dictation is dropped anyway)")
        finally:
            self._context_titles_map().pop(rid, None)
            self._idle_audio.touch()
        log.info("Recording cancelled")
        return rid, session, self._to_undo()

    def _cancel_output(self) -> int:
        """The newest stop's finalizer: its output is suppressed (generation)
        and it keeps nothing (_cancelled). Returns its recording id."""
        sm = self._get_sm()
        sm.cancel_output()
        self._publish_state(sm.state)
        self._finalizing = None
        tray.set_processing(False)
        log.info("Dictation cancelled while finalizing")
        return self._last_output.rid

    def _discard_cancelled_audio(self, extra: dict) -> None:
        """Drop retained audio for a cancelled dictation."""
        if extra.get("audio"):
            from voiceio import retention
            retention.discard_audio(extra["audio"])

    # Texts that did not (all) reach the app, by when they were spoken (see
    # spool.spoken), until paste-last typed them: the notification promises
    # that. In memory only; the history file may not have them (off, disk full).
    # Some time after the last one, a dictation that is typed takes their place:
    # it is the "last" one then.
    _untyped: dict[tuple[float, int], str] = {}
    _untyped_at = 0.0
    # What paste-last typed of them: a recovery that brings all of it says so.
    _pasted: set[tuple[float, int]] = set()
    # The last one, if a password field refused it: perhaps a password, so
    # never typed together with others. Until the next dictation.
    _refused: str = ""
    _password_rids: set[int] = set()    # recordings begun in a password field
    _app_lookups: dict = {}
    # What the settings said when each recording began (see _finish).
    _consents: dict[int, tuple] = {}

    def _keep_untyped(self, spoken: tuple[float, int], text: str) -> None:
        with self._hotkey_lock:
            self._refused = ""
            self._untyped[spoken] = text
            self._untyped_at = time.monotonic()

    def paste_last(self) -> None:
        """Type the last dictation again (`voiceio paste-last`), or all that
        were not typed: the last one now, not when its turn comes."""
        from voiceio import history
        with self._hotkey_lock:
            untyped = {} if self._refused else dict(self._untyped)
            text = self._refused or "\n\n".join(untyped[k] for k in sorted(untyped))
        text = text or history.last_text()
        if not text:
            log.info("paste-last: no dictation in history")
            from voiceio import feedback
            feedback.notify("VoiceIO: nothing to type", "There is no dictation in the history."
                            if self.cfg.history.enabled else
                            "The history is off, so no dictation is kept.")
            return
        with self._hotkey_lock:
            if self._state != _State.IDLE:
                log.info("paste-last: ignored while dictating")
                return
            before = self._undoing
            self._output_thread(self._type_again, text, untyped, before, self._to_undo())

    def _type_again(self, text: str, untyped: dict[tuple[float, int], str],
                    before: tuple[threading.Event, ...], done: threading.Event) -> None:
        """`untyped`: the entries of _untyped that `text` consists of, if it does.
        Typed after `before`, and before anything of a later dictation: that
        could delete it with its own drafts."""
        try:
            for undone in before:
                undone.wait()
            self._paste_now(text, untyped)
        finally:
            done.set()

    def _paste_now(self, text: str, untyped: dict[tuple[float, int], str]) -> None:
        # The IBus engine knows the text field only while it has the input
        # source. A password field gets nothing; what the engine does not
        # reach gets a paste (clipboard copy + the paste chord).
        typer = self._typers.typer
        ibus = typer.name == "ibus"
        if ibus:
            self._typers.begin(None)
        self._typing.acquire()
        try:
            if self._away():
                log.info("paste-last: ignored, the session is locked or left")
                return
            field = typer.claimed_field() if ibus else ""
            if field == "password":
                self._notify_refused()
                return
            paste = self._typers.clipboard_fallback() if ibus and field != "focused" else None
            if self._away():    # again: the field took a while to answer
                log.info("paste-last: ignored, the session was locked or left meanwhile")
                return
            if field == "focused":
                typer.prepare()
                typer.type_text(text)
                if self._not_all_typed(typer):
                    return
            elif paste is not None:
                paste.type_text(text)
            else:
                self._typers.type_with_fallback(text)
            if getattr(paste or self._typers.typer, "in_clipboard", False) is True:
                self._notify_in_clipboard()
                return
            log.info("paste-last: typed %s", describe_transcript(text))
            with self._hotkey_lock:
                if self._refused == text:
                    self._refused = ""
                if untyped:
                    self._withheld = False
                    self._pasted.update(untyped)
                for key, typed in untyped.items():
                    if self._untyped.get(key) == typed:     # else: recovered in full since
                        del self._untyped[key]
        except Exception:
            log.exception("paste-last failed")
            if self._copy_untyped(text):
                self._notify_in_clipboard()
            else:
                from voiceio import feedback
                feedback.notify("VoiceIO: your text could not be typed",
                                "`voiceio doctor` shows what is wrong.", urgent=True)
        finally:
            self._typing.release()
            if ibus:
                self._typers.end(None)

    def _not_all_typed(self, typer) -> bool:
        """The typer reached a password field, or lost the focus halfway: say
        so. The caller keeps the text for paste-last."""
        refused = getattr(typer, "refused", False) is True
        if not refused and getattr(typer, "unfinished", False) is not True:
            return False
        if refused:
            self._notify_refused()
        else:
            from voiceio import feedback
            feedback.notify("VoiceIO: the focus moved while typing",
                            "Only part of your text was typed; `voiceio paste-last` types all of it.",
                            urgent=True)
        return True

    def _revive_mic(self, rid: int) -> None:
        """The mic stream died mid-recording (real audio, then exact zeros):
        reopen it and keep recording. Once it fails to come back, say so —
        recording a dead stream to the end lost a 104 s dictation after a
        suspend/resume."""
        seen = self.recorder.seen       # before the look at the state
        with self._hotkey_lock:
            if self._state != _State.RECORDING or self._recording != rid:
                return
        log.warning("Mic stream went silent mid-recording (exact zeros) — reopening")
        try:
            # Not under the state lock: a stop never waits for the open.
            self.recorder.revive_stream(seen)
        except Exception:
            log.exception("Mic reopen failed")
        time.sleep(1.5)
        with self._hotkey_lock:
            if self._state != _State.RECORDING or self._recording != rid:
                return
            dead = self.recorder.silent_signal_secs >= 1.0
        if dead:
            log.warning("Mic still silent after reopening")
            from voiceio import feedback
            self._alert_mic_gone(feedback.MIC_HINT)
        else:
            log.info("Mic stream recovered mid-recording")

    _last_mic_alert = float("-inf")

    def _alert_mic_gone(self, hint: str) -> bool:
        """False: said a short while ago, so not again."""
        now = time.monotonic()
        if now - self._last_mic_alert < _MIC_ALERT_EVERY_SECS:
            return False
        self._last_mic_alert = now
        from voiceio import feedback
        feedback.mic_alert("VoiceIO: microphone stopped sending audio",
                           "Your words so far are kept.", hint=hint)
        return True

    def _watch_mic(self, rid: int) -> None:
        """While `rid` is recorded: a mic that sends nothing at all any more (a
        headset gone, the sound server restarted) is opened again until it
        answers, and the user hears it at once. (_revive_mic is for one that
        sends zeros.) And nobody dictates into a session that was locked or
        left: the recording ends. A stop that already waits out its tail may be
        withdrawn, so this goes on until the recording is over."""
        from voiceio import feedback

        def left() -> bool:
            if not (self._away() and self._request_stop(rid)):
                return False
            log.info("Ending the recording: the session was locked or left")
            return True
        if left():      # at once: the press may have gone by an old answer
            return
        gone_at: float | None = None
        steady_at: float | None = None      # since when a mic that was gone sends again
        told = False
        tried_at, asked_at = float("-inf"), time.monotonic()
        while not self._shutdown.wait(_MIC_CHECK_SECS):
            now = time.monotonic()
            if now - asked_at >= _SESSION_CHECK_SECS:
                asked_at = now
                if left():
                    return
            seen = self.recorder.seen       # before the look at whose stream it is
            sm = self._get_sm()             # after the question, which may take a while
            if sm.state is not DaemonState.RECORDING or sm.recording_id != rid:
                return
            ok, reason = self.recorder.stream_health(
                _MIC_QUIET_SECS if gone_at is None else _MIC_CHECK_SECS)
            if not ok:
                steady_at = None
                if gone_at is None:
                    gone_at = now
                    log.warning("Mic gone mid-recording (%s), opening it again", reason)
                    told = self._alert_mic_gone("VoiceIO is trying to get it back.")
            elif gone_at is not None and self.recorder.has_received_callback:
                steady_at = steady_at or now
                if now - steady_at >= _MIC_STEADY_SECS:
                    log.info("Mic is back after %.0fs", now - gone_at)
                    gone_at = steady_at = None
                    if told:
                        feedback.notify("VoiceIO: the microphone is back", "The recording goes on.")
            if gone_at is not None and now - gone_at >= _MIC_GONE_SECS:
                if self._request_stop(rid):
                    log.warning("Mic still gone after %.0fs, recording ended", now - gone_at)
                continue
            if ok:
                if self._nobody_dictates() and self._request_stop(rid):
                    log.info("Auto-stopped: no words so far")
                    feedback.notify("VoiceIO stopped recording", "Nobody said anything.")
                continue
            if now - tried_at < _MIC_RETRY_SECS:
                continue
            try:
                # Not under the state lock: a stop never waits for the open.
                self.recorder.reopen_stream(seen)
            except Exception as e:  # noqa: BLE001 — still gone
                log.debug("Mic reopen failed (%s)", type(e).__name__)
            tried_at = time.monotonic()

    def _nobody_dictates(self) -> bool:
        """A hotkey left on in a room with some noise. Neither the voice
        detector alone (it misses quiet speakers) nor the decoder alone may
        say so; without drafts (batch) nothing does."""
        limit, session = self.cfg.audio.auto_stop_no_speech_secs, self._session
        return (limit > 0 and session is not None
                and session.wordless_secs >= max(_NO_WORDS_SECS, limit)
                and not self.recorder.speech_spans().heard)

    def _tell_missing(self) -> None:
        """After a stop: all or part of the recording never arrived. (Words from
        just before the shortcut may still become text.)"""
        from voiceio import feedback
        secs = self.recorder.missing_secs
        if self.recorder.stream_was_stalled and not self.recorder.heard_signal:
            log.warning("Recording captured no audio callbacks — mic stream stalled")
            feedback.mic_alert(
                "VoiceIO: the microphone sent no audio",
                "Nothing you said after the shortcut was recorded. "
                "Try plugging the microphone in again, or restarting audio.",
                hint="",
            )
        elif secs:
            log.warning("The mic delivered %.1fs less audio than the recording took", secs)
            feedback.notify(f"VoiceIO: about {secs:.0f} s of your dictation are missing",
                            "The microphone sent no audio for that long. The rest is kept.",
                            urgent=True)

    def _auto_stop_for(self, rid: int):
        """The recorder's auto-stop callback for recording `rid` only."""
        return functools.partial(self._on_auto_stop, rid=rid)

    def _on_auto_stop(self, reason: str = "silence", rid: int | None = None) -> None:
        """Called from the audio thread when the recorder auto-stops.

        reason="silence": spoke, then went quiet — a normal end of dictation.
        reason="no_speech": nothing was heard the whole time — a muted mic or a
        hotkey pressed by accident. Surface it so it isn't a silent failure
        (today's Discord-mute confusion: recording ran, nothing was captured,
        and there was no sign why).
        """
        if reason == "no_speech":
            from voiceio import feedback
            self._told_silent = rid
            if not self.recorder.has_signal():
                feedback.mic_alert(
                    "VoiceIO: microphone is muted",
                    "Stopped — no audio is reaching voiceio.",
                )
            else:
                feedback.notify(
                    "VoiceIO: stopped — no speech detected",
                    "Recording auto-stopped after silence.",
                )
        stop = self._stop_at_limit if reason == "max_duration" else self._request_stop
        threading.Thread(target=stop, args=(rid,), daemon=True).start()

    _told_silent: int | None = None     # the last recording whose user knows it was silent

    def _stop_at_limit(self, rid: int | None) -> None:
        """The hotkey was likely left on: say why the recording ended, and that
        nothing was lost."""
        if self._request_stop(rid, at_limit=True):
            from voiceio import feedback
            feedback.notify(
                f"VoiceIO: recording reached {_limit_label(self.cfg.audio.max_recording_secs)}",
                "Stopped and transcribed.",
            )

    def _warn_if_nothing_captured(self, final_text: str, silent: bool) -> None:
        """Warn when all a finished recording captured was silence.

        This is the moment the user actually notices — they look for their text
        and nothing appeared. The pre-flight warning is a 3s toast they talk
        straight through, and the 20s no-speech auto-stop never fires on a
        shorter take stopped by hand, which is exactly how a muted mic slips
        by silently. `silent` is what the recorder said at the stop: by now it
        may be on the next dictation.
        """
        if final_text.strip() or not silent:
            return
        from voiceio import feedback
        log.warning("Recording captured no audio at all — mic muted?")
        feedback.mic_alert(
            "VoiceIO: microphone is muted — nothing recorded",
            "No audio reached voiceio for that entire recording.",
        )

    def _request_stop(self, rid: int | None = None, *, at_limit: bool = False) -> bool:
        """Stop recording `rid` (default: the current one) if active; whether it
        did. Unlike on_hotkey, never starts. A stop already waiting out its tail is left
        to finish it, except `at_limit`: that one could still be withdrawn, and
        the recorder takes no more. Not debounced: no key was pressed, and a dropped
        auto-stop is not re-armed (the recorder's callback is single-shot).
        A late auto-stop of an earlier recording stops nothing."""
        with self._hotkey_lock:
            if (not at_limit and self._stop_pending_for() is not None or self._state != _State.RECORDING
                    or rid is not None and rid != self._recording):
                return False
            # A key press right after must not start the next recording.
            self._last_hotkey = time.monotonic()
            self._do_stop()
            return True

    # ── State machine ───────────────────────────────────────────────────

    def _toggle(self) -> None:
        """Central state transition: IDLE/FINALIZING/ERROR → RECORDING, RECORDING → stop
        (or, during the stop tail, back to recording)."""
        sm = self._get_sm()
        action = sm.decide_toggle(has_pending_stop=self._stop_pending_for() is not None)
        if action is ToggleAction.RESUME:
            self._resume()
        elif action is ToggleAction.STOP:
            self._stop_by_hand()
        elif action is ToggleAction.RECOVER_AND_START:
            # Attempt recovery: try to restart worker, then start recording
            log.info("Attempting recovery from error state")
            try:
                self.decoder.recover()
                self._leave_error()
                self._do_start()
            except Exception:
                log.exception("Recovery failed")
                self._start_failed("The speech model does not start. `voiceio doctor` shows why.")
        elif action is ToggleAction.START:
            # Allow starting a new recording even while old one finalizes:
            # each types its own text, in order (_in_turn).
            self._do_start()

    def _on_decoder_failed(self) -> None:
        """Watchdog: the worker could not be recovered."""
        with self._hotkey_lock:
            sm = self._get_sm()
            if sm.on_decoder_failed():
                self._publish_state(sm.state)
                tray.set_error(True)

    def _leave_error(self) -> None:
        sm = self._get_sm()
        sm.on_recovered()
        self._publish_state(sm.state)
        tray.set_error(False)

    def _on_decoder_ok(self) -> None:
        """Watchdog, every time it looks: the worker runs. What had to wait for
        that, or for the user to be back, is done now."""
        with self._hotkey_lock:
            if self._get_sm().state is DaemonState.ERROR:
                self._leave_error()
        if not self._is_idle():
            return
        if self._withheld and not self._away():
            part, self._withheld, self._withheld_part = self._withheld_part, False, False
            from voiceio import feedback
            feedback.notify("VoiceIO: a dictation was not typed",
                            "The screen was locked, or in use by someone else. "
                            + _paste_last(part), urgent=True)
        self._retry_failed()

    def _context_titles_map(self) -> dict[int, str | None]:
        titles = self.__dict__.get("_context_titles")
        if titles is None:
            titles = {}
            self.__dict__["_context_titles"] = titles
        return titles

    def _begin_recording(self) -> int:
        sm = self._get_sm()
        rid = sm.begin_recording()
        self._publish_state(sm.state)
        return rid

    def _do_start(self) -> None:
        """Transition to RECORDING."""
        if self._shut_out():
            return
        # Streams closed while idle (keep_warm): mic first, so the ring starts
        # catching words while the cue stream opens. A cold ring is no
        # pre-buffer, so the zombie / silent-mic checks below can't judge it.
        cold = self._idle_audio.ensure_open()
        # Pre-flight: ensure audio stream is healthy before recording
        ok, reason = self.recorder.stream_health()
        if not ok:
            log.warning("Audio stream unhealthy before recording: %s — reopening", reason)
            try:
                self.recorder.reopen_stream()
            except Exception:
                log.exception("Cannot reopen audio stream, aborting recording")
                self._start_failed(_NO_MIC)
                return

        if cold:
            log.debug("Cold start: audio opened %.0f ms ago, no pre-buffer",
                      (time.monotonic() - self._last_hotkey) * 1000)
        elif self.recorder.is_zombie():
            # Full pre-buffer of digital zeros with a "healthy" stream is the
            # post-suspend zombie signature (callbacks fire, capture node
            # gone). Reopening fixes it; a failed reopen means no audio is
            # possible, so abort rather than record silence.
            log.warning("Zombie audio stream (all-zero pre-buffer) — reopening")
            try:
                self.recorder.reopen_stream()
                time.sleep(0.4)  # let the new stream fill some pre-buffer
            except Exception:
                log.exception("Audio stream reopen failed, aborting recording")
                self._start_failed(_NO_MIC)
                return
            if not self.recorder.has_signal() and not self.recorder.goes_silent:
                log.warning("Mic still silent after reopen — muted or wrong device?")
                from voiceio import feedback
                feedback.mic_alert(
                    "VoiceIO: microphone appears silent",
                    "No sound is coming from the input device.",
                )
        elif self.recorder.preflight_stalled():
            log.warning("Mic stream has delivered zero callbacks since open — stalled")
            from voiceio import feedback
            feedback.mic_alert(
                "VoiceIO: microphone stream stalled",
                "No audio callbacks are arriving from the mic — replug it or switch input device.",
                hint="",
            )
        elif not self.recorder.has_signal():
            log.warning("Mic appears silent or muted (pre-buffer is all zeros)")

        # Only now: a stream reopened above holds nothing said before, and the
        # chime tells the user to speak. The checks take no time otherwise.
        cue_at = time.monotonic()
        self._play_record_cue(start=True)
        log.debug("Start cue %.0f ms after the hotkey", (cue_at - self._last_hotkey) * 1000)
        rid = self._begin_recording()
        try:
            self._start_recording(rid, cue_at)
        except Exception:
            log.exception("Could not start recording; back to idle")
            self._abort_start(rid)
            self._start_failed("Press the shortcut to try again. `voiceio doctor` shows what is wrong.")
            return
        log.info("Recording... press [%s] again to stop", self.cfg.hotkey.key)

    # Why nobody can dictate into this session, as logind last said, and when it
    # was asked. "" until it says something else.
    _away_why: tuple[str, float] = ("", 0.0)
    _withheld = False   # a text was not typed for that, and the user not told yet
    _withheld_part = False      # its start was typed

    def _away(self, wait: float | None = None) -> str:
        """"locked" or "inactive" (someone else has the screen) when nothing may
        be typed or recorded in this session now, else "". When the system does
        not answer, or not within `wait`, what it said last still holds."""
        if sys.platform not in ("linux", "darwin"):
            return ""
        probe = presence.MacSessionProbe if sys.platform == "darwin" else presence.SessionProbe
        asked_at = time.monotonic()

        def ask() -> None:
            why = probe().shut_out()
            if why is not None and asked_at >= self._away_why[1]:
                self._away_why = why, asked_at
        asking = threading.Thread(target=ask, daemon=True, name="ask-session")
        try:
            asking.start()
        except RuntimeError:    # out of threads: no answer
            log.warning("No thread to ask whether the session is locked")
        else:
            asking.join(_SESSION_ANSWER_SECS if wait is None else wait)
        return self._away_why[0]

    def _shut_out(self) -> bool:
        """True when a press can't be meant for this session (see _away). A slow
        answer must not eat the press: _watch_mic asks again."""
        why = self._away(_SESSION_WAIT_SECS)
        if not why:
            self._told_shut_out = False
            return False
        log.info("Shortcut ignored: this session is %s", why)
        if not self._told_shut_out:     # once: the keys may be another user's
            self._told_shut_out = True
            from voiceio import feedback
            feedback.notify("VoiceIO ignored the shortcut",
                            "The screen was locked." if why == "locked"
                            else "The screen was in use by someone else.")
        return True

    def _start_failed(self, body: str) -> None:
        """A press that starts no recording: say so before the user speaks."""
        from voiceio import feedback
        feedback.mic_alert("VoiceIO is not recording", body, hint="")

    def _abort_start(self, rid: int) -> None:
        """Undo a start that failed halfway: the state machine, the recorder,
        the session, the spool file and the input-source claim."""
        session, self._session = self._session, None
        if session is not None:
            try:
                session.cancel()
            except Exception:  # noqa: BLE001
                log.debug("Aborted start: session cancel failed", exc_info=True)
        for step in (
            lambda: self.recorder.set_on_auto_stop(None),
            lambda: self.recorder.set_on_dead_stream(None),
            lambda: self.recorder.set_on_speech_pause(None),
            lambda: self.recorder.is_recording and self.recorder.stop(),
            lambda: self._quiet.stop(),
            lambda: tray.set_recording(False),
        ):
            try:
                step()
            except Exception:  # noqa: BLE001 — undo the rest regardless
                log.debug("Aborted start: cleanup step failed", exc_info=True)
        sm = self._get_sm()
        if sm.state is DaemonState.RECORDING and sm.recording_id == rid:
            sm.cancel_recording()
            self._publish_state(sm.state)
        self._context_titles_map().pop(rid, None)
        self._end_recording(rid)

    def _start_recording(self, rid: int, cue_at: float) -> None:
        """The part of a start after the state says RECORDING (see _do_start)."""
        self._typers.begin(rid)
        # Vocabulary and corrections are mtime-cached, so edits made with
        # `voiceio vocab`/`corrections` apply from the next recording. A file
        # that fails to load costs the biasing, never the dictation.
        try:
            bias = self.engine.bias()
        except Exception:
            log.exception("Vocabulary/corrections could not be loaded; recording without them")
            bias = Bias()
        self._recording_bias = bias
        # Its own to the end: a later recording may give the engine another one.
        self._recording_pipeline = self.engine.pipeline
        self._consents[rid] = self.cfg.data, self.cfg.history
        self._context_title = None
        if self.cfg.data.capture_context or self.cfg.model.screen_vocabulary:
            # Snapshot the dictation target now — focus may change by finalize.
            # Off this thread: the chime and the mic never wait on it.
            self._context_titles_map()[rid] = None
            threading.Thread(target=self._capture_context, args=(rid,),
                             daemon=True, name="screen-context").start()
        self._record_start = time.monotonic()
        if self._mic_gain.has_ceiling:
            threading.Thread(target=self._restore_gain, daemon=True,
                             name="mic-gain-restore").start()
        self._spool.begin(rid, self.recorder.sample_rate)
        self.recorder.start(tap=lambda chunk, r=rid: self._spool.write(r, chunk))
        self.recorder.set_on_auto_stop(self._auto_stop_for(rid))
        self.recorder.set_on_dead_stream(lambda: self._revive_mic(rid))
        threading.Thread(target=self._watch_mic, args=(rid,), daemon=True,
                         name="mic-watch").start()
        # Ducking lowers the whole output, voiceio's chimes included: it waits
        # for the start chime to play out, and _do_stop restores the volume
        # before the stop chime plays.
        since_cue = time.monotonic() - cue_at
        self._quiet.start(duck_after=max(0.0, self._start_cue_secs() - since_cue))
        log.debug("Recording %.0f ms after the start cue", since_cue * 1000)
        tray.set_recording(True)
        tray.set_polish(self.cfg.polish.level)
        if self._streaming:
            self._session = self.engine.session(
                self.recorder, self._typers.typer, bias=bias,
                generation=self._generation,
                on_typer_broken=self._typers.on_broken,
                on_interim=self._on_interim_text,
            )
            # The previous dictation may still be typing its final text, or be
            # taken back: this one shows nothing until that is done.
            prior = () if self._last_output is None else (self._last_output.done,)
            self._session.set_after(*prior, *self._undoing)
            self._session.start()
        if self._typers.typer.name == "ibus":
            threading.Thread(target=self._check_field, args=(rid, self._typers.typer),
                             daemon=True, name="text-field").start()
        if self.cfg.style.enabled:
            # Beside the recording: until it is known, and if it never is, the
            # text gets the general form.
            self._app_lookups[rid] = _AppLookup()
            threading.Thread(target=self._apply_style, args=(rid,), daemon=True, name="style").start()

    def _check_field(self, rid: int, typer) -> None:
        """Cancel a dictation into a password or PIN field: nothing decoded
        is kept, and nothing reaches a model."""
        typer.prepare()
        if not typer.into_password_field(wait=0.5):
            return
        with self._hotkey_lock:
            self._password_rids.add(rid)
            sm = self._get_sm()
            if sm.state is not DaemonState.RECORDING or sm.recording_id != rid:
                return   # over already: _finish drops it
            cancelled = self._cancel_recording()
        self._undo(*cancelled)
        self._notify_password()

    def _apply_style(self, rid: int) -> None:
        from voiceio import focus, style
        lookup = self._app_lookups.get(rid) or _AppLookup()
        try:
            window = focus.focused_app()
            profile = style.profile_for(window, self.cfg.style)
            lookup.level = profile.level if window is not None else None
        finally:
            lookup.done.set()
        if profile.style == "neutral" and not profile.level:
            return
        pipeline = self.engine.pipeline_for(profile)
        with self._hotkey_lock:
            sm = self._get_sm()
            if sm.recording_id != rid or sm.state is not DaemonState.RECORDING:
                return
            self._recording_pipeline = pipeline
            if self._session is not None:
                self._session.set_pipeline(pipeline)
        # Neither the app nor its title: they say what the user is doing.
        log.debug("Style: %s%s", profile.style, f", {profile.level}" if profile.level else "")

    def _may_use_model(self, rid: int) -> bool:
        """Asked when a finished dictation is about to be given to a model.
        Not into a password field, wherever focus was before; and where some app
        is set to "raw", only once it is known not to be this one."""
        if self._may_be_raw(rid, _APP_LOOKUP_SECS):
            log.info("Set to raw for some app, and this may be it: no model gets this dictation")
            return False
        typer = self._typers.typer      # last: the wait above is long enough to change the field
        if rid in self._password_rids or typer.name == "ibus" and typer.into_password_field():
            log.info("Password field: no model gets this dictation")
            return False
        return True

    def _may_be_raw(self, rid: int, wait: float = 0.0) -> bool:
        """Some app is set to "raw", and this dictation goes to it or to one
        that is not known."""
        from voiceio import style
        lookup = self._app_lookups.get(rid)
        if lookup is None or not style.keeps_raw(self.cfg.style):
            return False
        lookup.done.wait(wait)
        return lookup.level in (None, "raw")

    def _do_stop(self) -> None:
        """Transition from RECORDING to FINALIZING (or IDLE for batch)."""
        elapsed = time.monotonic() - self._record_start
        self._take_pending_stop()   # e.g. an auto-stop during the tail
        sm = self._get_sm()
        rid = sm.recording_id
        was_announced = sm.stop_announced == rid

        # Stop audio capture immediately; the stop chime follows the volume
        # restore (see _do_start), off this thread. A stop with a tail played
        # it already, at the press.
        audio = speech = None
        try:
            if not was_announced:
                self._stop_cue()
            self.recorder.set_on_auto_stop(None)
            self.recorder.set_on_dead_stream(None)
            self.recorder.set_on_speech_pause(None)
            audio = self.recorder.stop()
            # Where the VAD heard speech and the stop press began the tail, read
            # now: the recorder may be on the next dictation by the time the
            # finalizer runs. A stop without a tail marked no press: no trimming.
            speech = speech_of(self.recorder)
        except Exception:
            log.exception("Stopping the recorder failed")
        if self._session is not None:
            # No interim pass may read the recorder from here on: the next
            # dictation can start before the finalizer thread does.
            self._session.detach()
        titles = self._context_titles_map()
        context_title = titles.get(rid)
        if context_title is None:
            context_title = self._context_title
        titles[rid] = context_title
        for name, step in (
            ("tray", lambda: tray.set_recording(False)),
            ("idle audio", self._idle_audio.touch),
            ("missing audio", self._tell_missing),
            ("input level", lambda: self._check_input_level(time.monotonic() - self._record_start)),
        ):
            try:
                step()
            except Exception:
                log.exception("Stop: %s step failed (continuing)", name)

        # Commit the state transition only after pre-stop I/O succeeds so an
        # exception above can never strand the daemon in FINALIZING with no
        # finalizer thread to exit it.
        has_streaming_session = self._streaming and self._session is not None
        gen, rid, _ = sm.stop_recording(streaming=has_streaming_session)
        if not self._streaming and audio is not None:
            sm.begin_batch(gen)   # before the publish: the bubble shows the decode
        self._publish_state(sm.state)

        if has_streaming_session:
            tray.set_processing(True)
            session = self._session
            self._session = None
            self._finalizing = session
            # Finalize in background. Pass audio snapshot — session no longer
            # touches the recorder.
            silent = (rid != self._told_silent and not self.recorder.heard_signal
                      and not self.recorder.stream_was_stalled)
            self._output_thread(self._in_turn, *self._next_output(audio, gen, rid), audio, gen, rid,
                                elapsed, speech, session, None, None, silent)
        elif not self._streaming:
            log.info("Stopped recording (%.1fs)", elapsed)
            if audio is not None:
                # _finish owns deactivation (its finally block).
                self._output_thread(self._in_turn, *self._next_output(audio, gen, rid), audio, gen, rid,
                                    len(audio) / self.recorder.sample_rate, speech, None,
                                    self._recording_bias, self._recording_pipeline)
            else:
                # No processing thread will run — release the source here.
                self._context_titles_map().pop(rid, None)
                self._end_recording(rid)
        else:
            # Streaming mode but session already gone (race) — nothing to do
            log.debug("Stop: streaming session already finalized")
            # No finalizer will run to release the input source, so do it here.
            self._context_titles_map().pop(rid, None)
            self._end_recording(rid)

    def _capture_context(self, rid: int) -> None:
        from voiceio import retention
        if not self.cfg.model.screen_vocabulary:
            title = retention.active_window_title()
            with self._hotkey_lock:
                sm = self._get_sm()
                if sm.recording_id == rid and sm.state is DaemonState.RECORDING:
                    self._context_title = title
                    self._context_titles_map()[rid] = title
            return
        from voiceio import context_terms
        t0 = time.monotonic()
        screen = context_terms.capture()
        terms = self.engine.screen_terms(screen.texts())
        bias = self.engine.bias(screen_terms=terms) if terms else None
        with self._hotkey_lock:
            sm = self._get_sm()
            if sm.recording_id != rid or sm.state is not DaemonState.RECORDING:
                return
            if self.cfg.data.capture_context:
                self._context_title = screen.title or None
                self._context_titles_map()[rid] = self._context_title
            if bias is not None:
                self._recording_bias = bias
                if self._session is not None:
                    self._session.set_bias(bias)
        if not terms:
            return
        # A count only: these are words from the user's screen.
        log.debug("Screen vocabulary: %d term(s) from %s, ready %.0f ms after start",
                  len(terms), "+".join(screen.sources()), (time.monotonic() - t0) * 1000)

    def _retention_extra(self, audio: np.ndarray | None, context: str | None) -> dict:
        """Save the utterance audio (before transcription, so it survives
        worker timeouts) and collect context for the history entry."""
        from voiceio import retention
        audio_name = None
        if audio is not None:
            audio_name = retention.save_audio(audio, time.time(), self.cfg.data)
        return {
            "audio": audio_name,
            "context": context,
            "model": self.cfg.model.name,
        }

    _CLIP_RATIO_WARN = 0.005   # >0.5% of samples in flat-top runs
    _CLIP_WARN_INTERVAL = 300  # seconds between warnings

    def _check_input_level(self, secs: float) -> None:
        """After a recording: fix the input gain when auto_gain can, else
        warn (rate-limited) about clipping. Off this thread: the volume tools
        are subprocesses."""
        meter = self.recorder.get_meter()
        if self._mic_gain.active:
            threading.Thread(target=self._adjust_gain, args=(meter, secs),
                             daemon=True, name="mic-gain").start()
            return
        if meter["clip_ratio"] < self._CLIP_RATIO_WARN:
            return
        now = time.monotonic()
        if now - self._last_clip_warn < self._CLIP_WARN_INTERVAL:
            return
        self._last_clip_warn = now
        log.warning(
            "Microphone is clipping (%.1f%% of samples saturated, peak %.2f) — "
            "transcription quality suffers. Lower the input gain, e.g.: "
            "wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 10%%-",
            meter["clip_ratio"] * 100, meter["peak"],
        )
        from voiceio import feedback
        feedback.notify(
            "VoiceIO: microphone too loud",
            "Input is clipping — lower your mic gain in system sound settings.",
        )

    def _restore_gain(self) -> None:
        change = self._mic_gain.before_recording()
        if change is None or getattr(self, "_notified_gain_restore", False):
            return
        self._notified_gain_restore = True
        from voiceio import feedback
        feedback.notify(
            "VoiceIO restored your mic volume",
            f"Another app raised it to {change.old:.0%} — set back to {change.new:.0%}.",
        )

    def _adjust_gain(self, meter: dict[str, float], secs: float) -> None:
        change = self._mic_gain.after_recording(meter["peak"], meter["clip_ratio"], secs)
        if change is None or change.reason != "clipping":
            return
        now = time.monotonic()
        if now - self._last_clip_warn < self._CLIP_WARN_INTERVAL:
            return
        self._last_clip_warn = now
        from voiceio import feedback
        feedback.notify(
            "VoiceIO lowered your mic volume",
            f"It was clipping: {change.old:.0%} → {change.new:.0%}. "
            "Turn it off with: voiceio config set audio.auto_gain false",
        )

    # ── Background work ─────────────────────────────────────────────────

    def _next_output(self, audio: np.ndarray | None, gen: int, rid: int
                     ) -> tuple[_Output | None, _Output]:
        """The output this stop has to wait for, and its own. Under _hotkey_lock."""
        prior = self._last_output
        if prior is not None and prior.done.is_set():
            prior = None
        secs = len(audio) / self.recorder.sample_rate if audio is not None else 0.0
        start = max(time.monotonic(), prior.until if prior is not None else 0.0)
        self._last_output = _Output(start + transcribe_timeout(secs) + _OUTPUT_EXTRA_SECS, rid,
                                    before=self._undoing)
        self._get_sm().waiting.add(gen)
        return prior, self._last_output

    def _in_turn(self, prior: _Output | None, output: _Output,
                 audio: np.ndarray | None, gen: int, *args) -> None:
        """Finish a dictation after the one stopped before it, so that both are
        typed, in order. Their final decodes share one decoder: waiting for the
        whole of the first costs the second next to nothing."""
        try:
            if prior is not None and not prior.done.wait(max(0.0, prior.until - time.monotonic())):
                if gen in self._get_sm().cancelled:
                    prior.done.wait()   # it still needs the input source
                else:   # the first one to be typed wins (may_type)
                    log.warning("Previous dictation still not typed; finishing this one")
            for undone in output.before:
                undone.wait()
            self._finish(audio, gen, *args)
        finally:
            output.done.set()

    def _finish(
        self, audio: np.ndarray | None, gen: int, rid: int, secs: float,
        speech: SpeechSpans | None = None, session: StreamingSession | None = None,
        bias: Bias | None = None, pipeline: Pipeline | None = None, silent: bool = False,
    ) -> None:
        """The end of a dictation, in its own thread: decode, type, keep. A
        streaming session types its own text as it decodes; without one (batch
        mode) it is typed here."""
        t_final = time.monotonic()
        extra: dict = {}
        classified = False
        lost = True   # until all of it is decoded: words missing from the text
        claimed = delivered = False     # may be typed; was, all of it
        part = False  # some of it was typed, or may have been
        away = ""     # why it was not typed, if the session was locked or left
        delivery = _Delivery(self._typing, self._typers)
        # The settings may have been read again since. Something is kept only if
        # they allowed it when this was said, and still do.
        data, history = self._consents.get(rid, (self.cfg.data, self.cfg.history))
        # What no model may see, now or as context of a later dictation.
        private = getattr(session or pipeline or self.engine.pipeline, "raw", False) is True

        def may_use_model() -> bool:
            nonlocal private
            cancelled = self._get_sm().cancelled
            # Again after the answer, which can take a second.
            allowed = gen not in cancelled and self._may_use_model(rid) and (
                gen not in cancelled and rid not in self._password_rids)
            private = private or not allowed
            return allowed

        def may_type() -> bool:
            """Asked with _typing held, right before the text is typed."""
            nonlocal claimed, away
            sm = self._get_sm()
            if sm.may_type(gen) and rid not in self._password_rids:
                self._away()
                with self._hotkey_lock:
                    away = self._away_why[0]    # a press may have had a newer answer
                    claimed = not away and rid not in self._password_rids and sm.claim(gen)
                    if claimed:
                        sm.end_batch(gen)   # from here on a cancel is too late
                        delivery.begin()
            return claimed

        try:
            with self._hotkey_lock:
                context_title = self._context_titles_map().pop(
                    rid, getattr(self, "_context_title", None),
                )
                if gen in self._get_sm().cancelled:
                    lost = False
                    return   # before its audio is saved; consumed below
            if not (data.capture_context and self.cfg.data.capture_context):
                context_title = None
            # Snappy clipboard: make the best-so-far text pasteable the moment
            # the user stops, instead of after the (possibly long) final decode.
            if (session is not None and self.cfg.output.copy_to_clipboard == "live"
                    and not self._typers.pastes_from_clipboard and session.interim_text):
                from voiceio import clipboard_read
                clipboard_read.copy_text(session.interim_text)
            extra = self._retention_extra(audio if data.retain_audio else None, context_title)
            if speech is not None and speech.press is not None:
                extra["stop_press_sample"] = speech.press
            if session is not None:
                from voiceio.core.engine import Transcript
                # This recording's context for its post-processing, set when its
                # final pipeline runs, never one a newer stop set meanwhile.
                session.set_final_context(lambda: self.engine.final_pass(context_title, may_use_model))
                session.set_is_current(may_type, delivery)
                text = session.stop(audio, speech)
                part = session.typed_some
                lost = session.final_latency.get("decode_failed") is True
                result = Transcript(text, session.raw_final_text, session.final_segments,
                                    session.final_latency)
            else:
                # Trailing silence makes decoders hallucinate (see SpeechSpans).
                voiced = audio[:speech.voiced_end(0, len(audio))] if speech else audio
                if not len(voiced):
                    lost = False
                    log.info("No speech heard: nothing typed")
                    return
                with self.engine.final_pass(context_title, may_use_model):
                    result = self.engine.transcribe(
                        voiced, bias=bias, **({"pipeline": pipeline} if pipeline else {}))
                text = "" if result.abort else result.text   # a voice command dropped it
            with delivery:
                with self._hotkey_lock:
                    if self._finalizing is session:
                        self._finalizing = None
                    sm = self._get_sm()
                    disposition = sm.classify_final_output(gen)
                    classified = True
                    if claimed and disposition is OutputDisposition.SUPERSEDED:
                        disposition = OutputDisposition.CURRENT     # but typed before that
                    if session is not None or not text:
                        # A cancel is too late (it would leave a cancelled
                        # entry nobody consumes). Else once it may be typed.
                        sm.end_batch(gen)
                    is_last = not any(g > gen for g in sm.waiting)
                if session is not None:
                    delivered = not away and not session.delivery_failed
                elif text and disposition is OutputDisposition.CURRENT:
                    if may_type():
                        delivered = self._type_batch(text)
                    else:
                        with self._hotkey_lock:     # cancelled while the session was asked
                            sm.end_batch(gen)
                            disposition = sm.classify_final_output(gen)
            if session is None:
                lost = False    # not before: until here, only the recording has the words
            if disposition is OutputDisposition.CANCELLED:
                lost = False
                self._discard_cancelled_audio(extra)
                log.info("Cancelled dictation discarded")
                return
            if rid in self._password_rids:
                lost = False
                if session is not None:
                    session.cancel()
                self._discard_cancelled_audio(extra)
                self._notify_password()
                return
            if lost:
                extra["partial"] = True
            if disposition is OutputDisposition.SUPERSEDED:
                # This one hung, and a later one was typed meanwhile: typed now,
                # the words would land in the wrong place.
                log.info("Dictation overtaken (gen %d, current %d): %s not typed",
                         gen, self._generation, describe_transcript(text))
                if text:
                    extra["superseded"] = True
                    # If not all was decoded: until the recovery has all of it.
                    self._keep_untyped((math.inf, rid), text)
                    self._notify_overtaken(part)
                    self.engine.commit(text, raw=result.raw, duration=secs, extra=extra, private=private or self._may_be_raw(rid),
                                       persist=history.enabled,
                                       segments=() if session is not None else result.segments)
                return
            if text:
                typed = delivered or session is not None and not away
                self._refused = ""
                if not delivered:
                    extra["delivery_failed"] = True
                    self._keep_untyped((math.inf, rid), text)   # as above
                    if away:    # told once the user is back
                        self._withheld, self._withheld_part = True, self._withheld_part or part
                    else:
                        self._notify_delivery_failed(part)
                elif self._not_all_typed(delivery):
                    if delivery.refused:
                        # Maybe a password: in memory only.
                        self._refused, lost = text, False
                        self._discard_cancelled_audio(extra)
                        log.info("Dictation refused by a password field: not kept")
                        return
                    self._keep_untyped((math.inf, rid), text)
                else:
                    if delivery.in_clipboard:
                        self._notify_in_clipboard()
                    with self._hotkey_lock:
                        if not self._withheld and time.monotonic() - self._untyped_at > _UNTYPED_SECS:
                            self._untyped.clear()
                if typed:
                    if is_last:   # else the next text is about to be pasted
                        self._copy_result_async(text)
                    if not lost:
                        self._play_feedback(text)
                extra["latency"] = latency = dict(result.latency)
                if session is not None:
                    # stop-to-commit: what the user actually waits for
                    latency["finalize_total"] = round(time.monotonic() - t_final, 3)
                self.engine.commit(text, raw=result.raw, segments=result.segments,
                                   duration=secs, extra=extra, private=private or self._may_be_raw(rid),
                                   persist=history.enabled)
                if session is not None and data.capture_intermediates:
                    self._save_trace(session, extra, secs)
            log.info("Dictation done (%.1fs): %s", secs, describe_transcript(text))
            if session is not None and not lost:
                self._warn_if_nothing_captured(text, silent)
        except Exception:
            log.exception("Finishing the dictation failed")
        finally:
            # Whatever happened: consume a cancelled entry and its saved audio,
            # release IBus and the spool, and leave FINALIZING, so an exception
            # can never strand the daemon or leak cancelled data.
            with self._hotkey_lock:
                sm = self._get_sm()
                if self._finalizing is session:
                    self._finalizing = None
                cancelled = not classified and (
                    sm.classify_final_output(gen) is OutputDisposition.CANCELLED)
                sm.end_batch(gen)
                if session is None:
                    self._show_bubble()   # streaming: with its state, below
            try:
                if cancelled or lost and self._at_password(rid, delivery.refused):
                    self._discard_cancelled_audio(extra)
                    with self._hotkey_lock:
                        self._untyped.pop((math.inf, rid), None)
                elif lost and audio is not None:
                    self._keep_failed(rid, part)
            except Exception:
                log.exception("Keeping the recording failed")
            self._end_recording(rid)
            with self._hotkey_lock:
                if sm.finish_finalizing(gen):
                    self._publish_state(sm.state)
                    tray.set_processing(False)

    def _at_password(self, rid: int, refused: bool) -> bool:
        """A dictation that could not be decoded was for a password field, as far
        as anyone can tell (the one of a locked screen doesn't count): nothing of
        it may be kept."""
        typer = self._typers.typer
        if not (rid in self._password_rids or refused
                or typer.name == "ibus" and not self._away() and typer.into_password_field()):
            return False
        self._notify_password()
        return True

    def _keep_failed(self, rid: int, typed: bool) -> None:
        """Not all of a dictation could be decoded: keep its recording for
        _retry_failed, and say so. `typed`: its last draft was typed."""
        path = self._spool.keep(rid, typed)
        if path is None:
            body = "The recording could not be kept. Please say it again."
        elif self._closing:
            body = "The recording is kept. VoiceIO tries again when it next starts."
        else:
            body = "The recording is kept. VoiceIO tries again in a moment."
            with self._hotkey_lock:
                self._kept.append(path)
        from voiceio import feedback
        feedback.mic_alert("VoiceIO: not all of your words became text", body, hint="")
        self._trim_spool()

    def _trim_spool(self) -> None:
        old = self._spool.over_cap()
        if not old:
            return
        log.warning("spool: deleting %d old recording(s) that could not be decoded", len(old))
        from voiceio import feedback
        feedback.notify("VoiceIO: too many recordings are waiting",
                        "They could not be turned into text so far. "
                        f"The oldest ({len(old)}) will be deleted.", urgent=True)
        for path in old:
            with self._hotkey_lock:
                if path in self._kept:
                    self._kept.remove(path)
            path.unlink(missing_ok=True)

    def _retry_failed(self) -> None:
        """While idle and the decoder works: decode what _keep_failed kept, once.
        What fails again waits for the next start."""
        with self._hotkey_lock:
            kept, self._kept = self._kept, []

        def run() -> None:
            self._recover([(path, np.fromfile(path, dtype=np.float32)) for path in kept], retry=True)
        if kept:
            threading.Thread(target=run, daemon=True, name="spool-retry").start()

    def _type_batch(self, text: str) -> bool:
        try:
            self._typers.type_with_fallback(text)
            return True
        except Exception as e:
            log.error("Typing the dictation failed (%s); kept in history", type(e).__name__)
            self._copy_untyped(text)
            return False

    def _copy_untyped(self, text: str) -> bool:
        """No typer worked: leave the text where Ctrl+V finds it, unless the
        user keeps dictations off the clipboard (history has it either way)."""
        if self.cfg.output.copy_to_clipboard == "off":
            return False
        from voiceio import clipboard_read
        if not clipboard_read.copy_text(text):
            return False
        log.info("Copied the text that could not be typed to the clipboard")
        return True

    def _save_trace(self, session: StreamingSession, extra: dict, secs: float) -> None:
        from voiceio import retention
        entry = {
            "ts": time.time(), "audio": extra.get("audio"), "duration": round(secs, 2),
            "latency": extra["latency"],
            # Snapshot: a timed-out worker join means the thread may still be
            # appending while we serialize.
            "passes": list(session.trace),
        }
        if "stop_press_sample" in extra:
            entry["stop_press_sample"] = extra["stop_press_sample"]
        retention.save_trace(self.cfg.data, entry)

    # ── Text-to-speech ─────────────────────────────────────────────

    def on_tts_hotkey(self) -> None:
        """Toggle TTS: if speaking (or still making the speech), cancel.
        Otherwise read clipboard and speak."""
        if self._tts_player is None or self._tts_engine is None:
            return
        reading, self._reading = self._reading, None
        if reading is not None or self._tts_player.is_playing():
            if reading is not None:
                reading.set()
            self._tts_player.cancel()
            tray.set_processing(False)
            log.info("TTS: cancelled")
            return
        if self._shut_out():    # the key and the clipboard may be of two users
            return
        from voiceio import clipboard_read
        text = clipboard_read.read_text()
        if not text:
            log.info("TTS: no text selected")
            return
        if self._state == _State.RECORDING:
            log.warning("TTS: speaking while recording — mic will pick up audio")
        tray.set_processing(True)
        self._reading = threading.Event()
        threading.Thread(target=self._speak, args=(text, self._reading), daemon=True).start()

    def _speak(self, text: str, stop: threading.Event) -> None:
        """Synthesize and play text (runs in background thread)."""
        from voiceio.tts.base import SynthesisStopped
        try:
            audio, sample_rate = self._tts_engine.synthesize(
                text, self.cfg.tts.voice, self.cfg.tts.speed, stop=stop,
            )
            if not stop.is_set() and not self._away():
                self._tts_player.play(audio, sample_rate, stop)
        except SynthesisStopped:
            pass
        except Exception:
            log.exception("TTS synthesis/playback failed")
        finally:
            if self._reading is stop:
                self._reading = None
                tray.set_processing(False)

    def _notify_delivery_failed(self, part: bool = False) -> None:
        try:
            from voiceio import feedback
            feedback.notify("VoiceIO: could not type your dictation",
                            "It is saved. " + _paste_last(part), urgent=True)
        except Exception:  # noqa: BLE001
            log.debug("delivery-failed notification failed", exc_info=True)

    def _notify_in_clipboard(self) -> None:
        from voiceio import feedback
        feedback.notify("VoiceIO: paste your dictation",
                        "It is in the clipboard: Ctrl+V, in a terminal Ctrl+Shift+V.")

    def _notify_overtaken(self, part: bool) -> None:
        from voiceio import feedback
        feedback.notify("VoiceIO: a dictation was not typed",
                        "It took too long, and the next one was typed first. "
                        + _paste_last(part), urgent=True)

    def _notify_password(self) -> None:
        from voiceio import feedback
        feedback.notify("VoiceIO: that is a password field", "Nothing was recorded.", urgent=True)

    def _notify_refused(self) -> None:
        from voiceio import feedback
        feedback.notify("VoiceIO: not typed into the password field",
                        "Your words are kept until your next dictation; "
                        "`voiceio paste-last` types them where you want.", urgent=True)

    def _end_recording(self, rid: int) -> None:
        """A dictation is over: delivered, saved to history, or cancelled.
        Exactly one call per recording."""
        self._spool.finish(rid)
        self._app_lookups.pop(rid, None)
        self._consents.pop(rid, None)
        self._password_rids.discard(rid)
        prior = self._last_output
        if prior is None or prior.rid >= rid or prior.done.is_set():
            self._typers.end(rid)
        else:   # the one before it is not typed yet, and needs the input source
            threading.Thread(target=lambda: (prior.done.wait(), self._typers.end(rid)),
                             daemon=True, name="release-source").start()

    def _recover_orphans(self) -> None:
        """Decode recordings a killed daemon left in the spool into history."""
        from voiceio import spool
        self._trim_spool()
        found = []
        for path, audio, rate in spool.orphans():
            if rate != self.recorder.sample_rate:
                log.warning("spool: %s is at %d Hz, not %d; left as is", path.name, rate,
                            self.recorder.sample_rate)
                continue
            found.append((path, audio))
        self._recover(found)

    def _recover(self, recordings: list[tuple[Path, np.ndarray]], *, retry: bool = False) -> None:
        """Decode spooled recordings into history and delete them. No model gets
        one: what app or field it was for is not known any more. ``retry``: the
        first decode failed in this daemon, and the user was told so."""
        from voiceio import feedback, history, spool
        rate = self.recorder.sample_rate
        texts, done, typed = [], [], False
        secs = failed = empty = 0.0
        for path, audio in recordings:
            took = len(audio) / rate
            try:
                with self.engine.final_pass(None, lambda: False):
                    result = self.engine.transcribe(audio, bias=self.engine.bias())
            except Exception:
                log.exception("spool: could not decode %s (%.0fs); left for the next start",
                              path.name, took)
                failed += took
                continue
            done.append(path)
            if text := (result.text or "").strip():
                history.append(text, raw=result.raw, duration=took,
                               extra={"recovered": True}, cfg=self.cfg.history)
                texts.append(text)
                spoken = spool.spoken(path)
                self._keep_untyped(spoken, text)
                typed = typed or spool.was_typed(path) or spoken in self._pasted
                secs += took
            else:
                empty += took
        if texts:
            what = "a dictation" if len(texts) == 1 else f"{len(texts)} dictations"
            why = "failed at first" if retry else "cut off when voiceio stopped"
            feedback.notify(f"VoiceIO recovered {what}",
                            f"{secs:.0f}s {why}, {feedback.words(' '.join(texts))}. "
                            + ("" if not typed
                               else "The first part was typed already. " if retry and len(texts) == 1
                               else "Part of it may have been typed already. ")
                            + "`voiceio paste-last` types all of it.", urgent=True)
            log.info("spool: recovered %.0fs into history", secs)
        if retry and failed and not self._closing:
            feedback.notify("VoiceIO: the second try failed too",
                            f"The recording ({failed:.0f}s) is kept. "
                            "VoiceIO tries again when it next starts.", urgent=True)
        if retry and empty:
            feedback.notify("VoiceIO: the second try found no words",
                            f"The recording ({empty:.0f}s) holds no speech.")
        for path in done:   # not before the user knows
            path.unlink(missing_ok=True)

    # ── Announcements (`voiceio say`) ───────────────────────────────────

    def on_say(self, payload: str) -> None:
        """An agent or script asks to be heard: queue it, never talk over it."""
        from voiceio import announce
        msg = announce.parse(payload)
        if msg is None:
            log.warning("say: ignored a malformed request")
            return
        if self._announcer is None:
            self._announcer = announce.Announcer(
                speak=self._speak_now, busy=lambda: self._state in (
                    _State.RECORDING, _State.FINALIZING))
        self._announcer.submit(msg)

    def _speak_now(self, text: str) -> None:
        """Speak to the end (on the announcer's own thread); nothing if no TTS."""
        if self._tts_player is None or self._tts_engine is None:
            return
        while self._tts_player.is_playing():   # the user's own read-aloud goes first
            time.sleep(0.2)
        audio, sample_rate = self._tts_engine.synthesize(
            text, self.cfg.tts.voice, self.cfg.tts.speed)
        if not self._away():
            self._tts_player.play(audio, sample_rate)   # synchronous

    # ── Feedback ────────────────────────────────────────────────────────

    def _play_record_cue(self, start: bool) -> None:
        if not self.cfg.feedback.sound_enabled:
            return
        if start:
            from voiceio.feedback import play_record_start
            play_record_start()
        else:
            from voiceio.feedback import play_record_stop
            play_record_stop()

    def _start_cue_secs(self) -> float:
        if not self.cfg.feedback.sound_enabled:
            return 0.0
        from voiceio.feedback import cue_secs
        return cue_secs("start")

    def _on_interim_text(self, text: str) -> None:
        """Streaming update: show the best-so-far text in the bubble, and
        mirror it to the clipboard.

        Runs on the streaming worker thread (a copy is a few ms). The copy is
        skipped for the clipboard typer, which pastes FROM the clipboard —
        overwriting it here could race a pending Ctrl+V and paste the full
        text twice.
        """
        bubble.set_text(text)
        if self.cfg.output.copy_to_clipboard != "live":
            return
        if self._typers.pastes_from_clipboard:
            return
        from voiceio import clipboard_read
        clipboard_read.copy_text(text)

    def _copy_result_async(self, text: str) -> None:
        """Mirror the final text to the clipboard, off the commit hot path."""
        if self.cfg.output.copy_to_clipboard not in ("final", "live"):
            return

        def _copy() -> None:
            # Give a just-sent paste keystroke time to consume the clipboard
            # before we overwrite it with the full text.
            if self._typers.pastes_from_clipboard:
                time.sleep(0.3)
            from voiceio import clipboard_read
            clipboard_read.copy_text(text)

        threading.Thread(target=_copy, daemon=True).start()

    def _play_feedback(self, text: str) -> None:
        if self.cfg.feedback.sound_enabled:
            from voiceio.feedback import play_commit_sound
            play_commit_sound()
        if self.cfg.feedback.notify_clipboard:
            from voiceio.feedback import notify_clipboard
            notify_clipboard(text)

    # ── Main loop ───────────────────────────────────────────────────────

    def _start_hotkeys(self) -> None:
        """The key itself (with releases, unless toggling) and the control
        socket that `voiceio toggle` and DE shortcuts talk to."""
        control = self._socket if self._socket is not None else self._hotkey
        if self._socket is not None:
            self._start_key(self._hotkey)
        control.start(self.cfg.hotkey.key, self.on_hotkey)
        control.handle("press", self.on_hotkey_press)
        control.handle("release", self.on_hotkey_release)
        control.handle("cancel", self.cancel)
        control.handle("paste-last", self.paste_last)
        if self._tts_engine is not None:
            control.handle("speak", self.on_tts_hotkey)
        if hasattr(control, "handle_payload"):
            control.handle_payload("say", self.on_say)
        if self._cancel_hotkey is not None:
            self._cancel_hotkey.start(self.cfg.hotkey.cancel_key, self.cancel)

    def _start_key(self, backend: HotkeyBackend) -> None:
        if self._hotkey_mode == "toggle":
            backend.start(self.cfg.hotkey.key, self.on_hotkey)
        else:
            backend.start(self.cfg.hotkey.key, self.on_hotkey_press, self.on_hotkey_release)

    def _find_keyboard(self) -> None:
        """Watchdog: no input device was readable at the start (a keyboard away,
        permission given since), so only the socket is listened to. Listen to
        the key itself as soon as that works."""
        if (self._hotkey.name != "socket" or self.cfg.hotkey.backend not in ("", "auto")
                or sys.platform != "linux" or self._no_evdev):
            return
        from voiceio.hotkeys.evdev import EvdevHotkey
        key = EvdevHotkey()
        if not key.can_read():
            return
        try:
            self._start_key(key)
            self._socket, self._hotkey = self._hotkey, key
            log.info("Input devices are readable now: listening for [%s]", self.cfg.hotkey.key)
            if self._tts_engine is not None and self._tts_hotkey is None:
                self._tts_hotkey = EvdevHotkey()
                self._tts_hotkey.start(self.cfg.tts.hotkey, self.on_tts_hotkey)
            if self.cfg.hotkey.cancel_key and self._cancel_hotkey is None:
                self._cancel_hotkey = EvdevHotkey()
                self._cancel_hotkey.start(self.cfg.hotkey.cancel_key, self.cancel)
        except Exception:
            self._no_evdev = True   # a key it doesn't know: no use trying again
            log.warning("Could not listen for the keys", exc_info=True)

    def run(self) -> None:
        from voiceio.config import LOG_DIR, private_dir

        self._typers.redetect_at_start()

        private_dir(LOG_DIR)
        if not self._lock_pid_file():
            log.error("Another voiceio instance is already running")
            print("voiceio is already running. Stop it first: voiceio service stop")
            return
        self._pid_fd.truncate(0)
        self._pid_fd.write(str(os.getpid()))
        self._pid_fd.flush()
        from voiceio import audio_devices
        # A wedged audio stack ends the process (audio_devices.restart_daemon):
        # first the same cleanup the shutdown always runs.
        audio_devices.set_before_restart(self._before_restart)
        # `kill -USR1 <pid>` appends every thread's Python stack to
        # stacks.log: where a hung daemon is stuck, without stopping it.
        if hasattr(signal, "SIGUSR1"):
            faulthandler.register(signal.SIGUSR1, file=open(LOG_DIR / "stacks.log", "a"),
                                  all_threads=True)
        self._publishes_state = True
        self._publish_state(self._get_sm().state)

        self._typers.prepare()

        # Mic + cue streams, unless the idle policy wants them closed now.
        restarts = _recent_restarts()
        if restarts == 1:
            from voiceio import feedback
            feedback.notify("VoiceIO restarted", "The microphone did not answer. If you were "
                            "dictating, please check the text.", urgent=True)
        # Opening it hung right after a restart, too: every try would cost one
        # of the starts systemd allows. A dictation still opens it.
        self._idle_audio.start(hold_secs=_MIC_HOLD_SECS[min(restarts, 4)])

        if self.cfg.tray.enabled:
            tray.start(self.request_shutdown, self.on_tray_click, self.cfg.polish.level,
                       lambda level: config.set_value("polish", "level", level, self.cfg.path))
        if self.cfg.bubble.enabled:
            bubble.start(show_text=self.cfg.bubble.show_text)

        self._start_hotkeys()

        if self._tts_hotkey:
            self._tts_hotkey.start(self.cfg.tts.hotkey, self.on_tts_hotkey)

        self._watchdog.start()

        from voiceio import __version__
        log.info(
            "voiceio v%s ready. Press [%s] to toggle recording (hotkey=%s, typer=%s)",
            __version__, self.cfg.hotkey.key, self._hotkey.name, self._typers.typer.name,
        )
        print(
            f"voiceio v{__version__} ready. Press [{self.cfg.hotkey.key}] to record "
            f"(model={self.cfg.model.name}, typer={self._typers.typer.name})",
        )
        threading.Thread(target=self._recover_orphans, daemon=True,
                         name="spool-recover").start()
        from voiceio import telemetry
        telemetry.start(self.cfg.model.name, self._shutdown)

        # Ctrl-C and `systemctl stop voiceio` must run the SAME cleanup path
        # (restore input source, engine shutdown) — the finally block below.
        signal.signal(signal.SIGINT, lambda *_: self._shutdown.set())
        signal.signal(signal.SIGTERM, lambda *_: self._shutdown.set())
        try:
            self._shutdown.wait()
        except KeyboardInterrupt:
            pass
        finally:
            from voiceio import audio_devices, feedback
            # A stop stuck during shutdown must not end the process before the
            # `always` steps: restart_daemon raises instead, and the step fails.
            audio_devices.shutting_down()
            # From here a daemon that starts waits for this one to exit.
            self._publishes_state = False
            _write_state_file(config.STATE_STOPPING)
            self._close_dictation()

            _run_bounded([
                ("hotkey", self._hotkey.stop),
                ("control socket", self._socket and self._socket.stop),
                ("TTS hotkey", self._tts_hotkey and self._tts_hotkey.stop),
                ("cancel hotkey", self._cancel_hotkey and self._cancel_hotkey.stop),
                ("TTS player", self._tts_player and self._tts_player.cancel),
                ("TTS engine", self._tts_engine and self._tts_engine.shutdown),
                ("idle audio", self._idle_audio.shutdown),
                ("mic", self.recorder.close_stream),
                # Lets a cue still playing finish: PortAudio torn down at exit
                # under a write corrupts the heap (ABRT on stop after a dictation).
                ("cue stream", feedback.close_cue_stream),
                ("quiet audio", self._quiet.close),
                ("decoder", self.decoder.close),
                ("tray", tray.stop),
                ("bubble", bubble.stop),
            ], _SHUTDOWN_TIMEOUT_SECS, always=[
                # Run even when a step above hangs: a missed IBus restore
                # leaves the input source on the voiceio engine.
                ("IBus", self._ibus.shutdown),
                ("pid file", self._release_pid_file),
            ])
            if audio_devices.stuck():
                # sounddevice's atexit Pa_Terminate would wait on the stuck stream.
                log.info("voiceio stopped (an abandoned audio stream stop is still stuck)")
                os._exit(0)
        log.info("voiceio stopped")

    def _close_dictation(self) -> None:
        """Shutdown: take no new hotkeys, drop a pending stop timer (it would
        start a finalize mid-teardown), then let output in flight (a final
        pass or batch decode typing its text) finish, bounded, before the
        decoder and the typers go. A recording still running is left to the
        spool: the next start recovers it into history."""
        self._closing = True
        # Bounded: a wedged audio call may hold the lock, and teardown must go on.
        if self._hotkey_lock.acquire(timeout=2.0):
            try:
                self._take_pending_stop()
            finally:
                self._hotkey_lock.release()
        deadline = time.monotonic() + _SHUTDOWN_DRAIN_SECS
        while time.monotonic() < deadline:
            self._run_unstarted()
            with self._outputs_lock:
                if not self._outputs:
                    return
            time.sleep(0.05)
        log.warning("Shutdown: output still in flight after %.0fs", _SHUTDOWN_DRAIN_SECS)

    def _release_pid_file(self) -> None:
        """Remove the PID file, once: run again, it would delete the file of
        a daemon started since."""
        from voiceio.config import PID_PATH
        with self._pid_release_lock:
            if self._pid_fd.closed:
                return
            # Unlinked while still locked: a daemon starting meanwhile locks
            # a new file, never this one, which is about to go.
            PID_PATH.unlink(missing_ok=True)
            self._pid_fd.close()
        if _read_state_file() == config.STATE_STOPPING:
            config.STATE_PATH.unlink(missing_ok=True)

    def _before_restart(self) -> None:
        """What the shutdown's `always` steps do, before restart_daemon ends
        the process: the PID file (instant), then the IBus input source."""
        self._release_pid_file()
        _note_restart()
        self._ibus.shutdown()

    def _lock_pid_file(self) -> bool:
        """Take the PID lock into self._pid_fd. A daemon that is stopping holds
        it until it exits: wait for that one (up to _PID_LOCK_WAIT_SECS), not
        quit and leave no daemon at all (12-03, `service restart`). Any other
        holder is a running daemon: False at once."""
        from voiceio.config import PID_PATH
        from voiceio.pidlock import is_current_file, lock_pid_file
        deadline = time.monotonic() + _PID_LOCK_WAIT_SECS
        waiting = False
        while True:
            # Opened anew each try: a stopping daemon unlinks its file.
            fd = open(PID_PATH, "a")   # not "w": the running daemon's PID stays
            try:
                lock_pid_file(fd)
            except (BlockingIOError, OSError):
                fd.close()
            else:
                if is_current_file(fd, PID_PATH):
                    self._pid_fd = fd
                    return True
                # Locked a file a stopping daemon unlinked meanwhile: that
                # lock guards nothing. Try the file at the path again.
                fd.close()
                continue
            if _read_state_file() != config.STATE_STOPPING:
                return False
            if time.monotonic() > deadline:
                log.error("The previous voiceio instance is still stopping after %.0fs",
                          _PID_LOCK_WAIT_SECS)
                return False
            if not waiting:
                log.info("Waiting for the previous voiceio instance to stop")
                waiting = True
            time.sleep(0.2)
