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
its thread (``stuck()``); the next stream opens fresh. If the audio stack
stays stuck (an open hangs, fails, or a second stop hangs), ``restart_daemon``
aborts the process so that the service manager starts a new one.
``portaudio_mac.detach()`` now removes that listener from each stream, which
removes this deadlock (PortAudio #1174); the bounds stay for other PortAudio
builds and other hangs.

Imports sounddevice lazily (the base install is headless).
"""
from __future__ import annotations

import faulthandler
import logging
import os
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

_cond = threading.Condition()
_refreshing = False
_users = 0
_last_refresh = float("-inf")
# Abandoned stops/closes that have not returned yet (under _cond).
_stuck = 0

T = TypeVar("T")


def stuck() -> bool:
    """A stream stop or close was abandoned and has not returned: the audio
    stack may be wedged, and a PortAudio re-init would free the stream that
    call still uses."""
    return _stuck > 0


def stop_and_close(stream, what: str) -> bool:
    """Stop and close a sounddevice stream, waiting at most CLOSE_TIMEOUT_SECS.

    True when done; raises what stop() or close() raised. False when PortAudio
    is still inside the call: the stream is abandoned to the helper thread. A
    second abandoned stream while the first is still stuck means the audio
    stack stays wedged: restart_daemon()."""
    global _stuck
    done = threading.Event()
    abandoned = False
    errors: list[Exception] = []

    def run() -> None:
        global _stuck
        try:
            stream.stop()
            stream.close()
        except Exception as e:
            errors.append(e)
        with _cond:
            done.set()
            if abandoned:
                _stuck -= 1
                log.warning("The abandoned %s stream stop returned after all", what)

    threading.Thread(target=run, daemon=True, name=f"{what}-close").start()
    if not done.wait(CLOSE_TIMEOUT_SECS):
        with _cond:
            abandoned = not done.is_set()
            if abandoned:
                _stuck += 1
            count = _stuck
        if abandoned:
            log.error("The %s stream stop has not returned after %.0fs (audio stack "
                      "deadlock?): stream abandoned", what, CLOSE_TIMEOUT_SECS)
            if count > 1:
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
    """Abort (SIGABRT), so the service manager starts a fresh daemon with a
    fresh audio stack. launchd's KeepAlive {Crashed: true} restarts only after
    a signal; systemd's Restart=on-failure after a signal or an exit code. A
    normal exit would also run sounddevice's atexit Pa_Terminate, which waits
    on the stuck stream. A recording in progress stays in the crash spool."""
    log.critical("Audio stack stuck (%s): aborting so that the service restarts voiceio",
                 why)
    try:
        faulthandler.dump_traceback(all_threads=True)   # to stderr: the service log
    except Exception:   # noqa: BLE001 — no stderr file (pythonw): abort anyway
        pass
    os.abort()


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


def refresh(close: Callable[[], None] | None = None, *,
            clock: Callable[[], float] = time.monotonic) -> bool:
    """Close ``close``'s stream and the cue stream, then terminate and
    re-initialise PortAudio. True when it re-initialised. Raises only what
    ``close`` raises (then nothing is re-initialised).

    Skipped (False, after still calling ``close``) when the last one was less
    than REFRESH_MIN_INTERVAL_SECS ago, another runs, a stream is in use, or
    an abandoned stop is still stuck.
    """
    global _refreshing, _last_refresh
    with _cond:
        now = clock()
        if (_refreshing or _users or _stuck
                or now - _last_refresh < REFRESH_MIN_INTERVAL_SECS):
            skip = ("in use" if _users else "running" if _refreshing
                    else "a stream stop is stuck" if _stuck else "backoff")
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
                _reinitialize()
                ok = True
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


def _reinitialize() -> None:
    import sounddevice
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
