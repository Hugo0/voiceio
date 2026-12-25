import socket
import struct
import tempfile
from unittest.mock import MagicMock

import pytest

from voiceio.typers import fcitx_bridge
from voiceio.typers.base import TyperBackend, Undelivered


@pytest.fixture
def run_dir(monkeypatch):
    """Not tmp_path, which has the user's name in it: a Mac allows a socket's
    path about 104 bytes."""
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        monkeypatch.setenv("XDG_RUNTIME_DIR", folder)
        yield folder


@pytest.fixture
def bridge(run_dir):
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(str(fcitx_bridge.socket_path()))
    srv.settimeout(2)
    yield srv
    srv.close()


def test_probe_needs_the_addon_socket(run_dir):
    assert not fcitx_bridge.FcitxBridgeTyper().probe().ok


def test_commit_and_delete_wire_format(bridge):
    t = fcitx_bridge.FcitxBridgeTyper()
    assert isinstance(t, TyperBackend) and t.probe().ok
    t.type_text("héllo")
    assert bridge.recv(100) == b"\x01\x01" + "héllo".encode()
    t.delete_chars(3)
    assert bridge.recv(100) == b"\x01\x02" + struct.pack("<I", 3)


def test_long_text_is_split_on_utf8_boundaries(bridge, monkeypatch):
    monkeypatch.setattr(fcitx_bridge, "_MAX_PAYLOAD", 5)
    fcitx_bridge.FcitxBridgeTyper().type_text("aaaéé")  # é = 2 bytes
    parts = [bridge.recv(100)[2:] for _ in range(2)]
    assert b"".join(parts).decode() == "aaaéé"
    assert all(p.decode() for p in parts)  # each part is valid UTF-8


def test_stale_socket_file_does_not_probe_ok(run_dir):
    """A crashed fcitx5 leaves its socket file behind."""
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(str(fcitx_bridge.socket_path()))
    srv.close()  # file remains, nobody listening
    assert fcitx_bridge.socket_path().exists()
    assert not fcitx_bridge.FcitxBridgeTyper().probe().ok


@pytest.mark.parametrize("sent", [0, 1])
def test_a_text_sent_halfway_is_not_for_another_typer(monkeypatch, sent):
    monkeypatch.setattr(fcitx_bridge, "_MAX_PAYLOAD", 5)
    typer = fcitx_bridge.FcitxBridgeTyper()
    monkeypatch.setattr(typer, "_send", MagicMock(side_effect=[None] * sent + [OSError("gone")]))
    with pytest.raises(Undelivered if sent else OSError):
        typer.type_text("one two three")
