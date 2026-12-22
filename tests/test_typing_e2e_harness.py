"""The typing end-to-end harness's own judgement (the harness itself runs in
the typing-e2e CI job, not here: it needs a display server)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "packaging" / "ci" / "typing_e2e.py"
_spec = importlib.util.spec_from_file_location("typing_e2e", _PATH)
e2e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2e)


def test_xdotool_may_drop_only_non_ascii_characters():
    want = "a é, b 中文"
    assert e2e._known_drop("xdotool", want, "a , b 中")
    assert not e2e._known_drop("xdotool", want, "a é b 中文")      # lost ","
    assert not e2e._known_drop("xdotool", want, "a e, b 中文")     # replaced
    assert not e2e._known_drop("xdotool", want, want + "x")        # extra
    assert not e2e._known_drop("wtype", want, "a , b 中文")        # xdotool only


def test_test_string_needs_remapped_keys():
    assert any(not c.isascii() for c in e2e.TEXT)
    assert e2e.TEXT.startswith("-")   # would be an option without "--"
