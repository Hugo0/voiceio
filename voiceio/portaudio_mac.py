"""Remove PortAudio's IsRunning listener, the cause of the macOS stop deadlock.

PortAudio 19.7 registers ``startStopCallback`` as every AUHAL's
``kAudioOutputUnitProperty_IsRunning`` listener, and that listener calls
``AudioUnitGetProperty`` on the unit. On macOS 26 and later,
``AudioOutputUnitStop`` holds the unit's lock while it asks the IO thread to
stop itself, and waits a short time for it. When the IO thread is late, the
stop calls ``AudioDeviceStop``, which waits for the IO context. If the IO
thread then stops itself, it holds the IO context while it runs the listener,
which waits for the unit's lock: neither thread can continue.
``Pa_StopStream``, ``Pa_AbortStream`` and ``Pa_CloseStream`` all stop this
way, so any stream stop can hang for good (12-03, built-in mic in a test
process: 9 of 645 stops and 5 of 500 aborts hung; with ``detach()``, 0 of
400). PortAudio issue #1174; fixed on PortAudio master by
#1175 (2026-10-23), but no release ships the fix and sounddevice 0.5.6 bundles
19.7.

``detach()`` removes the listener from a stream after it opens and before it
starts. Then a stop needs no lock that the IO thread holds. The listener only
calls a stream-finished callback, and voiceio never sets one: PortAudio's
FinishStoppingStream marks the stream stopped without the listener.

The listener's address and the stream's AudioUnit fields are private to one
build. ``detach()`` acts only when the listener's machine code is the code of
the build it was checked against (sounddevice 0.5.6, arm64), whose code also
reads the AudioUnit fields at the offsets used here. On any other build it does
nothing. sounddevice prefers a PortAudio it finds on the system, and
Homebrew's is another build of the same 19.7, so ``load_sounddevice()`` makes
it take the bundled one. Delete this module once that includes #1175.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import functools
import hashlib
import importlib.util
import logging
import platform
import sys
import threading
from pathlib import Path

log = logging.getLogger(__name__)

# sounddevice 0.5.6's libportaudio.dylib (arm64 UUID 55CCA076-E47E-384C-8F52-
# 4C38B10BF10B): startStopCallback's offset in the image and the SHA-256 of
# its 172 bytes of code. That code reads PaMacCoreStream.inputUnit at +0x1a0
# and .outputUnit at +0x1a8.
_LISTENER_OFFSET = 0xAF90
_LISTENER_SIZE = 0xAC
_LISTENER_SHA256 = "7479131df7bac6cc8397710ae3ff8277155b8904eadf4aa3b0769f34d3b2fe1f"
_UNIT_OFFSETS = (0x1A0, 0x1A8)
_IS_RUNNING = 2001   # kAudioOutputUnitProperty_IsRunning


_loading = threading.Lock()


def _bundled() -> bool:
    """Does sounddevice bring its own PortAudio? Its wheels for the Mac do."""
    spec = importlib.util.find_spec("_sounddevice_data")
    return any(Path(folder, "portaudio-binaries", "libportaudio.dylib").is_file()
               for folder in (spec and spec.submodule_search_locations) or ())


def load_sounddevice():
    """The sounddevice module; on Apple silicon with the PortAudio it bundles.
    Every import of it in voiceio goes through here: the first one decides."""
    with _loading:
        if ("sounddevice" in sys.modules or sys.platform != "darwin"
                or platform.machine() != "arm64" or not _bundled()):
            import sounddevice
            return sounddevice
        find = ctypes.util.find_library
        ctypes.util.find_library = lambda name: None if "portaudio" in name else find(name)
        try:
            import sounddevice
        finally:
            ctypes.util.find_library = find
        return sounddevice


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


@functools.cache
def _listener() -> int | None:
    """Address of the loaded PortAudio's startStopCallback, or None when this
    is not the build checked above."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    try:
        sounddevice = load_sounddevice()
        pa_initialize = ctypes.CDLL(sounddevice._libname).Pa_Initialize
        info = _DlInfo()
        if not ctypes.CDLL(None).dladdr(
                ctypes.c_void_p(ctypes.cast(pa_initialize, ctypes.c_void_p).value),
                ctypes.byref(info)):
            return None
        address = info.dli_fbase + _LISTENER_OFFSET
        code = ctypes.string_at(address, _LISTENER_SIZE)
    except Exception:   # noqa: BLE001 — no PortAudio to inspect: nothing to fix
        log.debug("PortAudio listener lookup failed", exc_info=True)
        return None
    if hashlib.sha256(code).hexdigest() != _LISTENER_SHA256:
        log.info("PortAudio build not recognised: stream stops keep the CoreAudio "
                 "deadlock risk (PortAudio #1174)")
        return None
    return address


@functools.cache
def _remove_listener():
    toolbox = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox")
    remove = toolbox.AudioUnitRemovePropertyListenerWithUserData
    remove.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    remove.restype = ctypes.c_int32
    return remove


def detach(stream: object) -> bool:
    """Remove PortAudio's IsRunning listener from an opened, not yet started
    sounddevice stream. True when removed from each of its audio units; False
    (and nothing changed) off macOS or on another PortAudio build."""
    listener = _listener()
    if listener is None:
        return False
    sounddevice = load_sounddevice()
    base = getattr(sounddevice, "_StreamBase", None)    # private: it may go
    if base is None or not isinstance(stream, base):
        return False
    pa_stream = int(sounddevice._ffi.cast("uintptr_t", stream._ptr))
    units = {ctypes.c_void_p.from_address(pa_stream + offset).value
             for offset in _UNIT_OFFSETS} - {None}
    ok = bool(units)
    for unit in units:
        status = _remove_listener()(unit, _IS_RUNNING, listener, pa_stream)
        if status:
            log.warning("Could not remove PortAudio's IsRunning listener (OSStatus %d)",
                        status)
            ok = False
    return ok
