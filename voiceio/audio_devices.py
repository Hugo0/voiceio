"""Re-initialising PortAudio, so a reopened mic sees today's devices.

PortAudio enumerates devices and resolves the default input once, at
``Pa_Initialize`` (the ``import sounddevice``). A daemon up for days never sees
a mic plugged in later, nor a new default source: reopening a dead stream
lands on the same stale device. ``refresh()`` terminates and re-initialises
PortAudio so the next open resolves the default, or a configured device name,
against the current list.

``Pa_Terminate`` frees EVERY open PortAudio stream in the process; a Python
stream object left pointing at one would crash on its next call. So every
sounddevice stream in the daemon goes through here:

- the mic (recorder.py): ``refresh(close=...)`` closes it, and its
  ``open_stream`` runs inside ``stream_in_use()``;
- the persistent cue stream (feedback.py): closed by ``refresh()`` and
  reopened after it, its open runs inside ``stream_in_use()``;
- TTS playback (tts/player.py): the whole play, open to close, runs inside
  ``stream_in_use()``, and a refresh asked for meanwhile is skipped.

A PortAudio call can also never return. On 12-02 the mic's idle close hung in
Pa_StopStream for 12 hours: CoreAudio's AudioOutputUnitStop waited for the
device's IO context, whose IO thread waited for the audio unit's lock to run
PortAudio's IsRunning listener. The close held the daemon's state lock, so
every hotkey press blocked behind it. The mic and cue streams therefore open
(``open_bounded``) and close (``stop_and_close``) on a helper thread, and the
caller waits a bounded time. A stop or close past its bound is abandoned to
its thread (``stuck()``); the next stream opens fresh. A stop can also just be
slow (a USB or Bluetooth device that vanished), so the stack counts as wedged
(``wedged()``) only once a stop has been stuck for WEDGED_AFTER_SECS. Then, or
when an open hangs, ``restart_daemon`` ends the process so that the service
manager starts a new one.
``portaudio_mac.detach()`` now removes that listener from each stream, which
removes this deadlock (PortAudio #1174); the bounds stay for other PortAudio
builds and other hangs.

Imports sounddevice lazily (the base install is headless).
"""
from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import NoReturn, TypeVar

log = logging.getLogger(__name__)

# At most one re-init per this many seconds: a mic still dead right after one
# reopens on the device list it already has instead of re-enumerating in a loop.
REFRESH_MIN_INTERVAL_SECS = 30.0

# A stop or close takes milliseconds (a Bluetooth device's about a second).
CLOSE_TIMEOUT_SECS = 3.0
# An open can wait for a Bluetooth headset to switch its profile.
OPEN_TIMEOUT_SECS = 10.0
# A stop stuck this long is not a slow device: the audio stack is wedged.
WEDGED_AFTER_SECS = 30.0
# restart_daemon's cleanup (IBus input source, pid file) gets at most this.
BEFORE_RESTART_TIMEOUT_SECS = 2.0
# restart_daemon's exit status where it does not abort: EX_SOFTWARE. Nonzero,
# so systemd's Restart=on-failure starts a new daemon, without a core dump.
RESTART_EXIT_CODE = 70

_cond = threading.Condition()
_refreshing = False
_users = 0
_last_refresh = float("-inf")
# When each abandoned stop/close that has not returned yet began (under _cond).
_stuck: list[float] = []
_clock: Callable[[], float] = time.monotonic
# Cleanup restart_daemon runs first (set_before_restart).
_before_restart: Callable[[], object] | None = None
# The daemon is shutting down: restart_daemon raises instead (shutting_down).
_shutting_down = False
# PortAudio calls in progress that are not stops (a cue write), by token:
# when each began (under _cond). One past CLOSE_TIMEOUT_SECS counts as stuck.
_in_flight: dict[int, float] = {}
_next_token = 0

# Each ERROR/CRITICAL this module logs starts with one of these fixed phrases
# and a colon. errorlog.last_error() reports the phrase (never the rest of the
# message) so that "logged by voiceio.audio_devices" says which failure it was.
# Fixed text only: no device names (they can name a person: "Hugo's AirPods").
CATEGORY_CLOSE_TIMEOUT = "stream close timed out"
CATEGORY_BUSY_TIMEOUT = "stream busy, close timed out"
CATEGORY_WEDGED = "audio stack wedged, restarting"
CATEGORY_WEDGED_SHUTDOWN = "audio stack wedged during shutdown"
CATEGORY_CLEANUP_FAILED = "cleanup before restart failed"
CATEGORY_CLEANUP_TIMEOUT = "cleanup before restart timed out"
REPORT_CATEGORIES = (
    CATEGORY_CLOSE_TIMEOUT, CATEGORY_BUSY_TIMEOUT, CATEGORY_WEDGED,
    CATEGORY_WEDGED_SHUTDOWN, CATEGORY_CLEANUP_FAILED, CATEGORY_CLEANUP_TIMEOUT,
)


class AudioStackWedged(RuntimeError):
    """restart_daemon() during shutdown: the shutdown finishes, then exits."""

T = TypeVar("T")


def _stuck_since() -> list[float]:
    """When each stuck call began: abandoned stops, and other calls in
    flight for longer than CLOSE_TIMEOUT_SECS (under _cond)."""
    now = _clock()
    return [*_stuck, *(t for t in _in_flight.values() if now - t >= CLOSE_TIMEOUT_SECS)]


def stuck() -> bool:
    """A stream stop or close was abandoned and has not returned (or another
    PortAudio call, in_flight(), is overdue): the audio stack may be wedged,
    and a PortAudio re-init would free the stream that call still uses."""
    with _cond:
        return bool(_stuck_since())


def wedged() -> bool:
    """A stop has been stuck for WEDGED_AFTER_SECS or more: not a slow device
    but a wedged audio stack, which only a new process recovers from."""
    with _cond:
        since = _stuck_since()
        return bool(since) and _clock() - min(since) >= WEDGED_AFTER_SECS


@contextmanager
def in_flight(what: str) -> Iterator[None]:
    """Hold around a blocking PortAudio call other than a stop (a cue
    stream's write): one that has not returned after CLOSE_TIMEOUT_SECS
    counts as stuck() (no re-init frees its stream), after WEDGED_AFTER_SECS
    as wedged()."""
    global _next_token
    with _cond:
        _next_token += 1
        token = _next_token
        _in_flight[token] = _clock()
    try:
        yield
    finally:
        with _cond:
            _in_flight.pop(token, None)


def acquire_bounded(lock: threading.Lock, what: str) -> bool:
    """Take a stream's lock, waiting at most CLOSE_TIMEOUT_SECS: its holder
    can be inside a PortAudio call that never returns (a cue write). False,
    logged, when it could not: the caller leaves that stream alone."""
    if lock.acquire(timeout=CLOSE_TIMEOUT_SECS):
        return True
    log.error("%s: the %s stream is still busy after %.0fs (audio stack "
              "deadlock?): left open", CATEGORY_BUSY_TIMEOUT, what, CLOSE_TIMEOUT_SECS)
    return False


def set_before_restart(fn: Callable[[], object] | None) -> None:
    """Run ``fn`` before restart_daemon() ends the process: best-effort, at
    most BEFORE_RESTART_TIMEOUT_SECS, its errors logged."""
    global _before_restart
    _before_restart = fn


def shutting_down() -> None:
    """From now on restart_daemon() raises AudioStackWedged: the shutdown
    already ends the process, and must still run its last steps."""
    global _shutting_down
    _shutting_down = True


def stop_and_close(stream, what: str) -> bool:
    """Stop and close a sounddevice stream, waiting at most CLOSE_TIMEOUT_SECS.

    True when done; raises what stop() or close() raised. False when PortAudio
    is still inside the call: the stream is abandoned to the helper thread. A
    second abandoned stream while an earlier one is wedged(): restart_daemon()."""
    done = threading.Event()
    abandoned = False
    errors: list[Exception] = []
    began = _clock()

    def run() -> None:
        try:
            stream.stop()
            stream.close()
        except Exception as e:
            errors.append(e)
        with _cond:
            done.set()
            if abandoned:
                _stuck.remove(began)
                log.warning("The abandoned %s stream stop returned after all", what)

    threading.Thread(target=run, daemon=True, name=f"{what}-close").start()
    if not done.wait(CLOSE_TIMEOUT_SECS):
        with _cond:
            abandoned = not done.is_set()
            if abandoned:
                _stuck.append(began)
            count = len(_stuck)
        if abandoned:
            log.error("%s: the %s stream stop has not returned after %.0fs (audio "
                      "stack deadlock?): stream abandoned", CATEGORY_CLOSE_TIMEOUT, what,
                      CLOSE_TIMEOUT_SECS)
            if count > 1 and wedged():
                restart_daemon(f"{count} stream stops never returned")
            return False
    if errors:
        raise errors[0]
    return True


def open_bounded(open_stream: Callable[[], T], what: str) -> T:
    """Run ``open_stream`` (open and start a stream) on a helper thread and
    return what it returns, or raise what it raises. If it has not returned
    after OPEN_TIMEOUT_SECS, this process cannot recover: restart_daemon()."""
    done = threading.Event()
    result: list[T] = []
    errors: list[Exception] = []

    def run() -> None:
        try:
            result.append(open_stream())
        except Exception as e:
            errors.append(e)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True, name=f"{what}-open").start()
    if not done.wait(OPEN_TIMEOUT_SECS):
        restart_daemon(f"opening the {what} stream has not returned after "
                       f"{OPEN_TIMEOUT_SECS:.0f}s")
    if errors:
        raise errors[0]
    return result[0]


def restart_daemon(why: str) -> NoReturn:
    """End the process so that the service manager starts a fresh daemon with
    a fresh audio stack, after the set_before_restart() cleanup. A recording
    in progress stays in the crash spool.

    Linux: os._exit(RESTART_EXIT_CODE), which systemd's Restart=on-failure
    restarts. macOS: os.abort(), because launchd's KeepAlive {Crashed: true}
    restarts only after a signal. Neither runs sounddevice's atexit
    Pa_Terminate, which would wait on the stuck stream.

    During shutdown (shutting_down()) it raises AudioStackWedged instead: the
    shutdown exits anyway and still runs its last steps."""
    if _shutting_down:
        log.error("%s: %s", CATEGORY_WEDGED_SHUTDOWN, why)
        raise AudioStackWedged(why)
    log.critical("%s: %s; exiting so that the service restarts voiceio",
                 CATEGORY_WEDGED, why)
    try:
        faulthandler.dump_traceback(all_threads=True)   # to stderr: the service log
    except Exception:   # noqa: BLE001 — no stderr file (pythonw): exit anyway
        pass
    _run_before_restart()
    if sys.platform == "darwin":
        os.abort()
    os._exit(RESTART_EXIT_CODE)


def _run_before_restart() -> None:
    """The before-restart hook on a helper thread, waited for at most
    BEFORE_RESTART_TIMEOUT_SECS; never raises."""
    fn = _before_restart
    if fn is None:
        return

    def run() -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001 — exiting anyway
            log.exception("%s: an exception", CATEGORY_CLEANUP_FAILED)

    try:
        t = threading.Thread(target=run, daemon=True, name="before-restart")
        t.start()
        t.join(BEFORE_RESTART_TIMEOUT_SECS)
        if t.is_alive():
            log.error("%s: no return after %.0fs", CATEGORY_CLEANUP_TIMEOUT,
                      BEFORE_RESTART_TIMEOUT_SECS)
    except Exception:  # noqa: BLE001 — exiting anyway
        pass


@contextmanager
def stream_in_use() -> Iterator[None]:
    """Hold while opening or using a sounddevice stream that refresh() does
    not close itself. Waits for a refresh in progress; a refresh asked for
    while any is held is skipped."""
    global _users
    with _cond:
        while _refreshing:
            _cond.wait()
        _users += 1
    try:
        yield
    finally:
        with _cond:
            _users -= 1
            _cond.notify_all()


def refresh(close: Callable[[], None] | None = None, *, force: bool = False,
            clock: Callable[[], float] = time.monotonic) -> bool:
    """Close ``close``'s stream and the cue stream, then terminate and
    re-initialise PortAudio. True when it re-initialised. Raises only what
    ``close`` raises (then nothing is re-initialised).

    Skipped (False, after still calling ``close``) when the last one was less
    than REFRESH_MIN_INTERVAL_SECS ago (unless ``force``: the mic could not be
    opened, so it may be one plugged in since), another runs, a stream is in
    use, or an abandoned stop is still stuck.
    """
    global _refreshing, _last_refresh
    with _cond:
        now = clock()
        stuck_now = bool(_stuck_since())
        if (_refreshing or _users or stuck_now
                or not force and now - _last_refresh < REFRESH_MIN_INTERVAL_SECS):
            skip = ("in use" if _users else "running" if _refreshing
                    else "a stream stop is stuck" if stuck_now else "backoff")
        else:
            skip = ""
            _refreshing = True
            _last_refresh = now
    if skip:
        log.debug("PortAudio re-init skipped (%s)", skip)
        if close is not None:
            close()
        return False

    reopen_cue = False
    try:
        if close is not None:
            close()   # raises to the caller, as a plain close would
        from voiceio import feedback
        reopen_cue = feedback.close_cue_stream()
        if stuck():    # one of those closes was just abandoned
            log.warning("PortAudio re-init skipped: a stream stop is stuck")
            ok = False
        else:
            try:
                _reinitialize_bounded()
                ok = True
            except AudioStackWedged:
                raise
            except Exception:
                log.warning("PortAudio re-init failed", exc_info=True)
                ok = False
    finally:
        with _cond:
            _refreshing = False
            _cond.notify_all()
    if reopen_cue:
        from voiceio import feedback
        feedback.open_cue_stream()
    return ok


def _reinitialize_bounded() -> None:
    """_reinitialize() on a helper thread, waited for at most
    OPEN_TIMEOUT_SECS: a Pa_Terminate or Pa_Initialize that never returns
    would leave every stream user waiting on the refresh. Past it the
    process cannot recover: restart_daemon()."""
    done = threading.Event()
    errors: list[Exception] = []

    def run() -> None:
        try:
            _reinitialize()
        except Exception as e:
            errors.append(e)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True, name="portaudio-reinit").start()
    if not done.wait(OPEN_TIMEOUT_SECS):
        restart_daemon(f"the PortAudio re-init has not returned after "
                       f"{OPEN_TIMEOUT_SECS:.0f}s")
    if errors:
        raise errors[0]


def _reinitialize() -> None:
    from voiceio.portaudio_mac import load_sounddevice
    sounddevice = load_sounddevice()
    # Pa_Initialize is reference-counted: the device list is only rebuilt
    # once the count reaches zero.
    n = sounddevice._initialized
    for _ in range(n):
        sounddevice._terminate()
    for _ in range(max(n, 1)):
        sounddevice._initialize()
    try:
        info = sounddevice.query_devices(kind="input")
        log.info("PortAudio re-initialised: default input is %r (index %s)",
                 info["name"], info["index"])
    except Exception:
        log.info("PortAudio re-initialised: no default input device")
