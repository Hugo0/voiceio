"""The client side of the running daemon's control socket.

A desktop shortcut starts a new `voiceio toggle` process for every press, and
until its message arrives no audio is recorded, so this module imports almost
nothing: not even logging or pathlib. The listening side is
hotkeys/socket_backend.py.
"""
from __future__ import annotations

import os
import socket
import sys

from voiceio import runtime_dir

UDP_PORT = 19384   # Windows, on 127.0.0.1: it has no Unix datagram sockets
SOCKET_NAME = "voiceio.sock"

# Command lines that only pass a word on. cli.main() declares the same ones
# with their help; anything else (--help, a typo) is left to it.
ONE_WORD = {
    ("toggle",): "toggle",
    ("toggle", "--press"): "press",
    ("toggle", "--release"): "release",
    ("cancel",): "cancel",
    ("speak",): "speak",
}


def _address() -> str | tuple[str, int]:
    if sys.platform == "win32":
        return "127.0.0.1", UDP_PORT
    return os.path.join(runtime_dir.folder(), SOCKET_NAME)


def send(command: str, address: str | tuple[str, int] | None = None) -> None:
    """Send one message to the daemon. OSError when none listens."""
    address = address or _address()
    family = socket.AF_UNIX if isinstance(address, str) else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as s:
        s.sendto(command.encode(), address)


def send_command_line(argv: list[str]) -> bool:
    """Handle `voiceio <argv>` here if it is one of ONE_WORD and a daemon
    listens. False: the full CLI takes it, error message included."""
    command = ONE_WORD.get(tuple(argv))
    if command is None:
        return False
    try:
        send(command)
    except OSError:
        return False
    return True
