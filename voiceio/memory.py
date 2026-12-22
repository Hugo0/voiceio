"""Keep freed memory from piling up in the daemon and the server.

glibc gives threads their own memory pools (arenas), up to eight per CPU core,
and keeps what is freed in them. Every dictation decodes on new threads, so a
16-core machine ended up holding 3 GB of freed memory next to a 1.3 GB model.
With two pools it levels off at 0.2 to 0.5 GB above its model, and decoding is
as fast (scripts/bench/daemon_memory.py).

glibc only: macOS, musl and Windows have neither call; both functions do
nothing there.
"""
from __future__ import annotations

import ctypes
import os

_M_ARENA_MAX = -8       # malloc.h
_POOLS = 2


def _libc_function(name: str):
    try:
        return getattr(ctypes.CDLL(None), name)
    except (OSError, AttributeError, TypeError):    # TypeError: Windows
        return None


def _user_set_a_limit() -> bool:
    return "MALLOC_ARENA_MAX" in os.environ or "arena_max" in os.environ.get("GLIBC_TUNABLES", "")


def limit_pools() -> bool:
    """Use at most two memory pools. Call it before anything starts threads:
    pools that exist stay. A limit set by the user stays too."""
    if _user_set_a_limit():
        return False
    mallopt = _libc_function("mallopt")
    return mallopt is not None and mallopt(_M_ARENA_MAX, _POOLS) == 1


def child_env() -> dict[str, str]:
    """The environment for a process of ours that decodes: the same limit, which
    a new program does not inherit from mallopt()."""
    if _user_set_a_limit():
        return dict(os.environ)
    return {**os.environ, "MALLOC_ARENA_MAX": str(_POOLS)}


def give_back() -> None:
    """Return freed memory to the system. Never while the mic is open: it locks
    each pool in turn, which held up the audio callback for 34 ms in a test."""
    malloc_trim = _libc_function("malloc_trim")
    if malloc_trim is not None:
        malloc_trim(0)
