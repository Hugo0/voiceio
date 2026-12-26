"""Text injection defects: ydotool command lines, transcripts in logs, the
IBus no-focus fallback, and runtime fallback away from a broken typer."""
from __future__ import annotations

import logging
import socket
import subprocess
import sys
import threading
import time
import traceback
from unittest.mock import MagicMock, patch

import pytest

from voiceio.config import Config
from voiceio.platform import Platform
from voiceio.typers import base, create_typer_backend, keymap, modifier_guard, typer_options
from voiceio.typers import chain as typer_chain
from voiceio.typers import ydotool as ydotool_mod
from voiceio.typers.base import HelperError, TyperBackend, Undelivered, describe_error
from voiceio.typers.manager import TyperManager

SECRET = "my bank PIN is 4321"
_REAL_LAYOUT = keymap.layout


@pytest.fixture(autouse=True)
def _no_guard(monkeypatch):
    monkeypatch.setattr(modifier_guard, "wait_for_release", lambda: None)


# ── ydotool version and command lines (F6) ──────────────────────────────

def _fake_ydotool(monkeypatch, version_rc=1, help_text="Use environment variable "
                  "YDOTOOL_SOCKET to specify daemon socket.\n"):
    ydotool_mod._get_ydotool_version.cache_clear()

    def run(cmd, **kwargs):
        if cmd == ["ydotool", "--version"]:
            # upstream 1.0.4: "ydotool: Unknown command: --version", exit 1
            return MagicMock(returncode=version_rc, stdout="", stderr="Unknown command")
        if cmd == ["ydotool", "help"]:
            return MagicMock(returncode=0, stdout=help_text, stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(ydotool_mod.subprocess, "run", run)


@pytest.fixture
def clear_version_cache():
    ydotool_mod._get_ydotool_version.cache_clear()
    yield
    ydotool_mod._get_ydotool_version.cache_clear()


def test_ydotool_1_0_4_is_detected_as_1x(monkeypatch, clear_version_cache):
    """1.0.4 has no --version: it was read as 0.x, so deletes went out as
    `key Backspace` (key 0 to 1.x: nothing deleted) and the probe never
    checked for ydotoold."""
    _fake_ydotool(monkeypatch)
    assert ydotool_mod._get_ydotool_version() == (1,)
    assert ydotool_mod._needs_daemon()


def test_ydotool_0x_stays_0x(monkeypatch, clear_version_cache):
    _fake_ydotool(monkeypatch, help_text="Usage: ydotool <cmd> <args>\nAvailable commands:\n")
    assert ydotool_mod._get_ydotool_version() == (0,)


def _ydotool_typer(monkeypatch, v1=True):
    monkeypatch.setattr(ydotool_mod, "_get_ydotool_version", lambda: (1,) if v1 else (0,))
    return ydotool_mod.YdotoolTyper()


def test_ydotool_1x_types_from_stdin_without_delay_or_escapes(monkeypatch):
    """`type --delay 10 ... -- abc` typed "10abc" on 1.0.4 (--delay is not
    one of its options, its value became text); argv escapes turned a
    literal backslash-n into Return."""
    typer = _ydotool_typer(monkeypatch)
    with patch.object(ydotool_mod.subprocess, "run") as run:
        typer.type_text("a\\nb -n")
    cmd = run.call_args.args[0]
    assert cmd == ["ydotool", "type", "--key-delay", "2", "--escape", "0", "--file", "-"]
    assert "--delay" not in cmd
    assert run.call_args.kwargs["input"] == b"a\\nb -n"


def test_ydotool_1x_deletes_with_keycodes(monkeypatch):
    typer = _ydotool_typer(monkeypatch)
    with patch.object(ydotool_mod.subprocess, "run") as run:
        typer.delete_chars(2)
    assert run.call_args.args[0] == ["ydotool", "key", "14:1", "14:0", "14:1", "14:0"]


def test_ydotool_0x_pastes_instead_of_typing_from_argv(monkeypatch):
    """0.x reads the text only from its arguments, which /proc shows every
    user: it pastes everything (tests/test_typer_argv.py checks the argv)."""
    typer = _ydotool_typer(monkeypatch, v1=False)
    clip = MagicMock()
    clip.probe.return_value = MagicMock(ok=True)
    typer._clipboard = clip
    with patch.object(ydotool_mod.subprocess, "run") as run:
        typer.type_text("abc")
    run.assert_not_called()
    clip._type.assert_called_once_with("abc")


@pytest.mark.parametrize("text,layout,typed", [
    ("hello, world!\n", None, True),
    ("hello", "us", True),
    ("café", "us", False),        # not in ydotool's ASCII table
    ("中文", None, False),
    ("yes", "de", False),         # QWERTZ: the US "y" position is "z"
    ("yes", "us+dvorak", False),
    ("it's", "us+intl", False),   # dead keys compose
])
def test_ydotool_pastes_what_it_cannot_type(monkeypatch, text, layout, typed):
    monkeypatch.setattr(keymap, "layout", lambda: layout)
    typer = _ydotool_typer(monkeypatch)
    clip = MagicMock()
    clip.probe.return_value = MagicMock(ok=True)
    typer._clipboard = clip
    with patch.object(ydotool_mod.subprocess, "run") as run:
        typer.type_text(text)
    if typed:
        run.assert_called_once()
        clip._type.assert_not_called()
    else:
        run.assert_not_called()
        clip._type.assert_called_once_with(text)


def test_ydotool_paste_route_uses_ydotool_and_the_paste_options(monkeypatch, linux_wayland_gnome):
    from voiceio.typers import create_typer_backend
    monkeypatch.setattr(ydotool_mod, "_get_ydotool_version", lambda: (1,))
    typer = create_typer_backend("ydotool", linux_wayland_gnome, paste_keys="shift+insert",
                                 terminal_paste_keys="", restore_clipboard=False)
    with patch("voiceio.typers.clipboard.ClipboardTyper.probe",
               return_value=MagicMock(ok=True)), \
         patch("voiceio.typers.clipboard.ClipboardTyper._type") as paste_type:
        typer.type_text("café")
    paste_type.assert_called_once_with("café")
    assert typer._clipboard._only_tool == "ydotool"
    assert typer._clipboard._keys.mods == ["shift"]


def test_keymap_layout_sources(monkeypatch, tmp_path):
    read = _REAL_LAYOUT.__wrapped__   # uncached; conftest stubs keymap.layout
    monkeypatch.setenv("XKB_DEFAULT_LAYOUT", "fr")
    monkeypatch.setenv("XKB_DEFAULT_VARIANT", "")
    assert read() == "fr"
    monkeypatch.delenv("XKB_DEFAULT_LAYOUT")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "kxkbrc").write_text("[Layout]\nLayoutList=de,us\nVariantList=nodeadkeys,\n")
    assert read() == "de+nodeadkeys"
    sources = MagicMock(stdout="[('xkb', 'us'), ('ibus', 'voiceio')]\n")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
    with patch.object(keymap.shutil, "which", return_value="/usr/bin/gsettings"), \
         patch.object(keymap.subprocess, "run", return_value=sources):
        assert read() == "us"


# ── No transcript in exceptions or logs (F8) ────────────────────────────

def _failing_run(cmd, **kwargs):
    if kwargs.get("check"):
        raise subprocess.CalledProcessError(1, cmd, output=b"", stderr=b"")
    return MagicMock(returncode=0)


@pytest.mark.parametrize("module,factory", [
    ("xdotool", lambda: __import__("voiceio.typers.xdotool", fromlist=["x"]).XdotoolTyper()),
    ("wtype", lambda: __import__("voiceio.typers.wtype", fromlist=["x"]).WtypeTyper()),
    ("ydotool", lambda: ydotool_mod.YdotoolTyper()),
])
def test_failed_helper_never_carries_the_text(monkeypatch, module, factory):
    monkeypatch.setattr(ydotool_mod, "_get_ydotool_version", lambda: (1,))
    typer = factory()
    with patch("subprocess.run", side_effect=_failing_run) as run:
        with pytest.raises(subprocess.CalledProcessError) as info:
            typer.type_text(SECRET)
    # text goes over stdin, not argv (argv is world-readable in /proc)
    assert SECRET not in " ".join(run.call_args.args[0])
    rendered = "".join(traceback.format_exception(info.value))
    assert SECRET not in rendered
    assert SECRET not in str(info.value) and SECRET not in repr(info.value.cmd)
    assert isinstance(info.value, HelperError)


def test_ydotool_0x_failure_does_not_leak_its_argv(monkeypatch):
    typer = _ydotool_typer(monkeypatch, v1=False)
    with patch("subprocess.run", side_effect=_failing_run), \
         pytest.raises(HelperError) as info:
        typer.type_text(SECRET)
    assert SECRET not in "".join(traceback.format_exception(info.value))


def test_timeout_is_sanitized_too():
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 3)
    with patch("subprocess.run", side_effect=run), pytest.raises(HelperError) as info:
        base.run_helper(["xdotool", "type", SECRET], "type")
    assert SECRET not in "".join(traceback.format_exception(info.value))
    assert "timed out" in str(info.value)


def test_a_helper_that_hangs_is_given_up(monkeypatch):
    """It held up every press of the shortcut, for as long as it hung."""
    monkeypatch.setattr(base, "HELPER_SECS", 0.05)
    monkeypatch.setattr(base, "HELPER_CHAR_SECS", 0.0)
    began = time.monotonic()
    with pytest.raises(HelperError, match="timed out"):
        base.run_helper([sys.executable, "-c", "import time; time.sleep(3)"], "type", input=b"x")
    assert time.monotonic() - began < 2


@pytest.mark.skipif(sys.platform != "linux", reason="IBus and fcitx5")
def test_an_input_method_that_hangs_is_given_up(monkeypatch, tmp_path):
    from voiceio.typers import fcitx_bridge, ibus
    path = tmp_path / "s"
    engine = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    engine.bind(str(path))      # and never reads: its queue fills up
    monkeypatch.setattr(ibus, "SOCKET_PATH", path)
    monkeypatch.setattr(fcitx_bridge, "socket_path", lambda: path)
    monkeypatch.setattr(socket.socket, "settimeout",
                        lambda self, secs, real=socket.socket.settimeout: real(self, secs / 20))
    done = []

    def fill():
        typer = ibus.IBusTyper()
        while typer._send("x"):
            pass
        typer = fcitx_bridge.FcitxBridgeTyper()
        with pytest.raises(OSError):
            while True:
                typer.type_text("x")
        done.append(1)
    thread = threading.Thread(target=fill, daemon=True)
    thread.start()
    thread.join(5)
    engine.close()
    assert done


@pytest.mark.parametrize("error", [
    subprocess.CalledProcessError(1, ["xdotool", "type", SECRET]),
    subprocess.TimeoutExpired(["xdotool", "type", SECRET], 3),
    RuntimeError(SECRET),
    FileNotFoundError(2, "No such file", "xdotool"),
])
def test_describe_error_drops_argv_and_messages(error):
    assert SECRET not in describe_error(error)


def test_fallback_warning_does_not_log_the_text(caplog):
    old = MagicMock(spec=TyperBackend)
    old.name = "xdotool"
    old.type_text.side_effect = subprocess.CalledProcessError(1, ["xdotool", "type", SECRET])
    old.probe.return_value = MagicMock(ok=True)
    new = MagicMock(spec=TyperBackend)
    new.name = "clipboard"
    mgr = _mgr(old)
    caplog.set_level(logging.DEBUG)
    with patch("voiceio.typers.manager.typer_chain.select", return_value=new):
        mgr.type_with_fallback(SECRET)
    assert SECRET not in caplog.text
    assert "xdotool failed" in caplog.text


# ── IBus fallback: once, and never from a failed copy (F4) ──────────────

def _ibus(monkeypatch, focused, copied=True, send_ok=True):
    from voiceio.typers import ibus as ibus_mod
    typer = ibus_mod.IBusTyper()
    events = []
    monkeypatch.setattr(typer, "_copy_to_clipboard",
                        lambda text: events.append("copy") or copied)
    monkeypatch.setattr(typer, "_field", lambda secs: events.append("focus?") or (
        "focused" if focused else "unfocused"))
    monkeypatch.setattr(typer, "_send",
                        lambda msg: events.append(msg.split(":")[0]) or send_ok)
    monkeypatch.setattr(typer, "_simulate_paste", lambda: events.append("paste"))
    monkeypatch.setattr(ibus_mod.time, "sleep", lambda s: None)
    return typer, events


def test_ibus_focused_commits_only(monkeypatch):
    typer, events = _ibus(monkeypatch, focused=True)
    typer.commit_text("hello")
    assert events == ["focus?", "copy", "focus?", "commit"]


def test_ibus_unfocused_pastes_without_committing(monkeypatch):
    """Committing first and asking focus after could deliver twice: the
    commit lands in window A, focus moves to B, B gets a paste as well."""
    typer, events = _ibus(monkeypatch, focused=False)
    typer.commit_text("hello")
    assert "commit" not in events
    assert events[-1] == "paste"
    assert events.index("focus?") < events.index("paste")


def test_ibus_failed_copy_never_pastes(monkeypatch):
    """The chord would paste whatever was on the clipboard before."""
    typer, events = _ibus(monkeypatch, focused=False, copied=False)
    typer.commit_text("hello")
    assert "paste" not in events
    assert "commit" in events   # best effort: cannot double up without a paste


def test_ibus_unsent_commit_falls_back_to_paste(monkeypatch):
    typer, events = _ibus(monkeypatch, focused=True, send_ok=False)
    typer.commit_text("hello")
    assert events[-1] == "paste"


def test_ibus_send_reports_failure(monkeypatch, tmp_path):
    from voiceio.typers import ibus as ibus_mod
    monkeypatch.setattr(ibus_mod, "SOCKET_PATH", tmp_path / "nobody-listens.sock")
    assert ibus_mod.IBusTyper()._send("clear") is False


# ── Runtime fallback replaces a broken typer (F9) ───────────────────────

def _mgr(typer, idle=True, method="auto"):
    return TyperManager(Platform(os="linux", display_server="wayland", desktop="gnome"),
                        typer, ibus=MagicMock(), method=method,
                        auto_fallback=True, lock=threading.Lock(),
                        is_idle=lambda: idle, state=lambda: "IDLE" if idle else "FINALIZING",
                        shutdown=threading.Event())


def _backend(name, ok=True):
    b = MagicMock(spec=TyperBackend)
    b.name = name
    b.probe.return_value = MagicMock(ok=ok, reason="" if ok else "broken")
    return b


def _resolve_from(backends):
    """chain.resolve stand-in honouring exclude, in chain order."""
    from voiceio.typers import chain

    def resolve(platform, override=None, *, exclude=(), **kwargs):
        return [(b.name, b, b.probe()) for b in backends if b.name not in exclude]
    return patch.object(chain, "resolve", side_effect=resolve)


def test_broken_top_ranked_backend_is_replaced_by_health_upkeep():
    """try_upgrade() stops at "already the best backend", so a failing IBus
    typer used to stay selected forever."""
    ibus = _backend("ibus", ok=False)
    ydotool = _backend("ydotool")
    mgr = _mgr(ibus)
    with _resolve_from([ibus, ydotool, _backend("clipboard")]), \
         patch("voiceio.platform.import_graphical_env"), \
         patch("voiceio.platform.redetect", return_value=mgr.platform):
        mgr.health_upkeep()
    assert mgr.typer is ydotool


def test_broken_backend_can_be_replaced_by_a_lower_ranked_one():
    ydotool = _backend("ydotool", ok=False)
    clipboard = _backend("clipboard")
    mgr = _mgr(ydotool)
    with _resolve_from([_backend("ibus", ok=False), ydotool, clipboard]):
        assert mgr.reselect("test")
    assert mgr.typer is clipboard


def test_runtime_failure_never_reselects_the_failed_backend():
    """Its probe still passes (installed tool, dead daemon): select() used to
    hand the same backend straight back."""
    wtype = _backend("wtype")
    wtype.type_text.side_effect = HelperError("wtype", "type", 1)
    clipboard = _backend("clipboard")
    mgr = _mgr(wtype)
    with _resolve_from([wtype, clipboard]):
        mgr.type_with_fallback("hello")
    clipboard.type_text.assert_called_once_with("hello")
    assert mgr.typer is clipboard
    # and upkeep does not upgrade straight back to it while demoted
    with _resolve_from([wtype, clipboard]), \
         patch("voiceio.typers.manager.typer_chain._get_chain",
               return_value=["wtype", "clipboard"]):
        assert mgr.try_upgrade("health-check") is False
    assert mgr.typer is clipboard


def test_failure_while_busy_schedules_the_replacement():
    wtype = _backend("wtype")
    wtype.type_text.side_effect = HelperError("wtype", "type", 1)
    clipboard = _backend("clipboard")
    mgr = _mgr(wtype, idle=False)
    mgr.on_broken = MagicMock()
    with _resolve_from([wtype, clipboard]):
        mgr.type_with_fallback("hello")
    assert mgr.typer is wtype          # never swapped mid-output
    mgr.on_broken.assert_called_once()
    assert "wtype" in mgr._excluded()


def test_demotion_expires(monkeypatch):
    from voiceio.typers import manager as manager_mod
    mgr = _mgr(_backend("wtype"))
    now = [1000.0]
    monkeypatch.setattr(manager_mod.time, "monotonic", lambda: now[0])
    mgr._demote("wtype")
    assert "wtype" in mgr._excluded()
    now[0] += manager_mod.DEMOTE_SECS + 1
    assert "wtype" not in mgr._excluded()


def test_pinned_method_is_not_replaced():
    xdotool = _backend("xdotool", ok=False)
    mgr = _mgr(xdotool, method="xdotool")
    from voiceio.typers import chain

    def resolve(platform, override=None, *, exclude=(), **kwargs):
        return [(override, xdotool, xdotool.probe())]
    with patch.object(chain, "resolve", side_effect=resolve):
        assert mgr.reselect("test") is False
    assert mgr.typer is xdotool


def test_chain_select_honours_exclude(linux_wayland_gnome):
    from voiceio.typers import chain
    ok = MagicMock(ok=True)
    made = []

    def create(name, platform, **kwargs):
        made.append(name)
        b = MagicMock()
        b.probe.return_value = ok
        b.name = name
        return b
    with patch("voiceio.typers.create_typer_backend", side_effect=create):
        assert chain.select(linux_wayland_gnome, exclude={"ibus"}).name != "ibus"
    assert "ibus" not in made


# ── every typer, built as the real chain does ───────────────────────────

@pytest.mark.parametrize("continue_sentence", [False, True])
@pytest.mark.parametrize("name", sorted({n for names in typer_chain._CHAINS.values() for n in names}))
def test_every_typer_takes_the_options_of_a_config(monkeypatch, name, continue_sentence):
    """`method = "clipboard"` crashed on an option meant for IBus."""
    cfg = Config()
    cfg.output.continue_sentence = continue_sentence
    platform = Platform(os="linux", display_server="wayland", desktop="gnome")
    options = typer_options(cfg)
    backend = create_typer_backend(name, platform, **options)
    assert backend.name == name
    if name == "ydotool":       # builds a clipboard typer when it needs one
        assert backend._clipboard_typer().name == "clipboard"
    if name == "ibus":
        assert backend._continue == ("en" if continue_sentence else "")


def test_paste_last_gets_its_clipboard_typer():
    mgr = TyperManager(Platform(os="linux", display_server="wayland", desktop="gnome"),
                       MagicMock(), ibus=MagicMock(), method="auto", auto_fallback=True, lock=threading.Lock(),
                       is_idle=lambda: True, state=lambda: "IDLE", shutdown=threading.Event(),
                       options=typer_options(Config()))
    assert mgr.clipboard_fallback().name == "clipboard"


@pytest.mark.parametrize("error,again", [
    (HelperError("wtype", "type", None), False),        # may have typed some of it
    (subprocess.TimeoutExpired("ydotool", 3), False),
    (Undelivered("the start only"), False),
    (HelperError("wl-copy", "copy", None), True),       # nothing pasted yet
])
def test_a_text_that_may_be_typed_in_part_is_not_typed_again(error, again):
    wtype, clipboard = _backend("wtype"), _backend("clipboard")
    wtype.type_text.side_effect = error
    mgr = _mgr(wtype)
    mgr.on_broken = MagicMock()
    with _resolve_from([wtype, clipboard]):
        if again:
            mgr.type_with_fallback("hello")
        else:
            with pytest.raises(type(error)):
                mgr.type_with_fallback("hello")
    assert clipboard.type_text.called is again


def test_an_ibus_text_that_goes_nowhere_is_not_delivered(monkeypatch):
    typer, _ = _ibus(monkeypatch, focused=True, copied=False, send_ok=False)
    with pytest.raises(Undelivered):
        typer.commit_text("hello")


def test_without_a_paste_tool_the_text_waits_in_the_clipboard(monkeypatch):
    typer, _ = _ibus(monkeypatch, focused=False, copied=True)
    monkeypatch.setattr(typer, "_simulate_paste", type(typer)._simulate_paste.__get__(typer))
    monkeypatch.setattr(typer, "_paste_tool", lambda: None)
    typer.commit_text("hello")
    assert typer.in_clipboard
    typer.prepare()     # the next recording: the end of this one may still ask
    assert typer.in_clipboard
    monkeypatch.setattr(typer, "_simulate_paste", lambda: None)
    typer.commit_text("again")
    assert not typer.in_clipboard
