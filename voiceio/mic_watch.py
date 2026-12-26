"""The microphone around a recording: is it ready, does it still send, was it
loud enough. Says so when not, and gets it back when it can.

It looks at the recorder, and asks the daemon only what it was given to ask:
whether a recording still runs, to stop one, and whether the user is away.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from voiceio import feedback
from voiceio.mic_gain import CLIP_RATIO, MicGain

if TYPE_CHECKING:
    from voiceio.config import AudioConfig
    from voiceio.recorder import AudioRecorder

log = logging.getLogger(__name__)

# While recording: how often the mic is checked, how long it may send nothing
# at all, how often a mic that is gone is tried again, and how long it must send
# steadily to count as back. After GONE_SECS the recording ends: the user
# may have left with the headset.
CHECK_SECS = 0.5
QUIET_SECS = 2.0
RETRY_SECS = 3.0
STEADY_SECS = 2.0
GONE_SECS = 120.0
ALERT_EVERY_SECS = 60.0
# A recording without one word for this long was started by accident.
NO_WORDS_SECS = 120.0
# How often a recording asks whether the session is still in use.
SESSION_CHECK_SECS = 2.0
CLIP_ALERT_EVERY_SECS = 300.0


class MicWatch:
    def __init__(self, recorder: AudioRecorder, gain: MicGain, cfg: AudioConfig, *,
                 recording: Callable[[int], bool], stop: Callable[[int], bool],
                 away: Callable[[], str], wordless: Callable[[], float | None],
                 closing: threading.Event) -> None:
        """`wordless`: how long the recording has brought no word; None when
        there are no drafts to tell."""
        self.recorder, self._gain, self._cfg = recorder, gain, cfg
        self._recording, self._stop, self._away = recording, stop, away
        self._wordless, self._closing = wordless, closing
        self._last_mic_alert = self._last_clip_warn = float("-inf")
        self._told_restored = False

    def ready(self, cold: bool) -> bool:
        """Before a recording: False when no microphone answers. `cold`: it was
        opened just now, and there is nothing yet to judge it by."""
        ok, reason = self.recorder.stream_health()
        if not ok:
            log.warning("Audio stream unhealthy before recording: %s — reopening", reason)
            try:
                self.recorder.reopen_stream()
            except Exception:
                log.exception("Cannot reopen audio stream, aborting recording")
                return False

        if cold:
            return True
        if self.recorder.is_zombie():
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
                return False
            if not self.recorder.has_signal() and not self.recorder.goes_silent:
                log.warning("Mic still silent after reopen — muted or wrong device?")
                feedback.mic_alert(
                    "VoiceIO: microphone appears silent",
                    "No sound is coming from the input device.",
                )
        elif self.recorder.preflight_stalled():
            log.warning("Mic stream has delivered zero callbacks since open — stalled")
            feedback.mic_alert(
                "VoiceIO: microphone stream stalled",
                "No audio callbacks are arriving from the mic — replug it or switch input device.",
                hint="",
            )
        elif not self.recorder.has_signal():
            log.warning("Mic appears silent or muted (pre-buffer is all zeros)")
        return True

    def revive(self, rid: int) -> None:
        """The mic stream died mid-recording (real audio, then exact zeros):
        reopen it and keep recording. Once it fails to come back, say so —
        recording a dead stream to the end lost a 104 s dictation after a
        suspend/resume."""
        seen = self.recorder.seen       # before the look at the state
        if not self._recording(rid):
            return
        log.warning("Mic stream went silent mid-recording (exact zeros) — reopening")
        try:
            # Not under the state lock: a stop never waits for the open.
            self.recorder.revive_stream(seen)
        except Exception:
            log.exception("Mic reopen failed")
        time.sleep(1.5)
        if not self._recording(rid):
            return
        dead = self.recorder.silent_signal_secs >= 1.0
        if dead:
            log.warning("Mic still silent after reopening")
            self._alert_gone(feedback.MIC_HINT)
        else:
            log.info("Mic stream recovered mid-recording")

    def _alert_gone(self, hint: str) -> bool:
        """False: said a short while ago, so not again."""
        now = time.monotonic()
        if now - self._last_mic_alert < ALERT_EVERY_SECS:
            return False
        self._last_mic_alert = now
        feedback.mic_alert("VoiceIO: microphone stopped sending audio",
                           "Your words so far are kept.", hint=hint)
        return True

    def watch(self, rid: int) -> None:
        """While `rid` is recorded: a mic that sends nothing at all any more (a
        headset gone, the sound server restarted) is opened again until it
        answers, and the user hears it at once. (`revive` is for one that
        sends zeros.) And nobody dictates into a session that was locked or
        left: the recording ends. A stop that already waits out its tail may be
        withdrawn, so this goes on until the recording is over."""

        def left() -> bool:
            if not (self._away() and self._stop(rid)):
                return False
            log.info("Ending the recording: the session was locked or left")
            return True
        if left():      # at once: the press may have gone by an old answer
            return
        gone_at: float | None = None
        steady_at: float | None = None      # since when a mic that was gone sends again
        told = False
        tried_at, asked_at = float("-inf"), time.monotonic()
        while not self._closing.wait(CHECK_SECS):
            now = time.monotonic()
            if now - asked_at >= SESSION_CHECK_SECS:
                asked_at = now
                if left():
                    return
            seen = self.recorder.seen       # before the look at whose stream it is
            if not self._recording(rid):    # after the question, which may take a while
                return
            ok, reason = self.recorder.stream_health(
                QUIET_SECS if gone_at is None else CHECK_SECS)
            if not ok:
                steady_at = None
                if gone_at is None:
                    gone_at = now
                    log.warning("Mic gone mid-recording (%s), opening it again", reason)
                    told = self._alert_gone("VoiceIO is trying to get it back.")
            elif gone_at is not None and self.recorder.has_received_callback:
                steady_at = steady_at or now
                if now - steady_at >= STEADY_SECS:
                    log.info("Mic is back after %.0fs", now - gone_at)
                    gone_at = steady_at = None
                    if told:
                        feedback.notify("VoiceIO: the microphone is back", "The recording goes on.")
            if gone_at is not None and now - gone_at >= GONE_SECS:
                if self._stop(rid):
                    log.warning("Mic still gone after %.0fs, recording ended", now - gone_at)
                continue
            if ok:
                if self._nobody_dictates() and self._stop(rid):
                    log.info("Auto-stopped: no words so far")
                    feedback.notify("VoiceIO stopped recording", "Nobody said anything.")
                continue
            if now - tried_at < RETRY_SECS:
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
        limit, wordless = self._cfg.auto_stop_no_speech_secs, self._wordless()
        return (limit > 0 and wordless is not None and wordless >= max(NO_WORDS_SECS, limit)
                and not self.recorder.speech_spans().heard)

    def tell_missing(self) -> None:
        """After a stop: all or part of the recording never arrived. (Words from
        just before the shortcut may still become text.)"""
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

    def tell_nothing_captured(self, final_text: str, silent: bool) -> None:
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
        log.warning("Recording captured no audio at all — mic muted?")
        feedback.mic_alert(
            "VoiceIO: microphone is muted — nothing recorded",
            "No audio reached voiceio for that entire recording.",
        )

    def check_level(self, secs: float) -> None:
        """After a recording: fix the input gain when auto_gain can, else
        warn (rate-limited) about clipping. Off this thread: the volume tools
        are subprocesses."""
        meter = self.recorder.get_meter()
        if self._gain.active:
            threading.Thread(target=self._adjust_gain, args=(meter, secs),
                             daemon=True, name="mic-gain").start()
            return
        if meter["clip_ratio"] < CLIP_RATIO:
            return
        now = time.monotonic()
        if now - self._last_clip_warn < CLIP_ALERT_EVERY_SECS:
            return
        self._last_clip_warn = now
        log.warning(
            "Microphone is clipping (%.1f%% of samples saturated, peak %.2f) — "
            "transcription quality suffers. Lower the input gain, e.g.: "
            "wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 10%%-",
            meter["clip_ratio"] * 100, meter["peak"],
        )
        feedback.notify(
            "VoiceIO: microphone too loud",
            "Input is clipping — lower your mic gain in system sound settings.",
        )

    def restore_gain(self) -> None:
        change = self._gain.before_recording()
        if change is None or self._told_restored:
            return
        self._told_restored = True
        feedback.notify(
            "VoiceIO restored your mic volume",
            f"Another app raised it to {change.old:.0%} — set back to {change.new:.0%}.",
        )

    def _adjust_gain(self, meter: dict[str, float], secs: float) -> None:
        change = self._gain.after_recording(meter["peak"], meter["clip_ratio"], secs)
        if change is None or change.reason != "clipping":
            return
        now = time.monotonic()
        if now - self._last_clip_warn < CLIP_ALERT_EVERY_SECS:
            return
        self._last_clip_warn = now
        feedback.notify(
            "VoiceIO lowered your mic volume",
            f"It was clipping: {change.old:.0%} → {change.new:.0%}. "
            "Turn it off with: voiceio config set audio.auto_gain false",
        )
