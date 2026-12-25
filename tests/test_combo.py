"""How shortcuts are spelled (voiceio/hotkeys/combo.py), and what setup takes."""
from __future__ import annotations

import pytest

from test_setup import _LINUX_CHECKS, _patch_noninteractive, cfg_paths  # noqa: F401
from voiceio import config, health
from voiceio.hotkeys import combo
from voiceio.setup import noninteractive, steps


@pytest.mark.parametrize("typed, stored", [
    ("cmd+shift+d", "super+shift+d"), ("Command + D", "super+d"), ("option+space", "alt+space"),
    ("control+opt+v", "ctrl+alt+v"), ("ctrl+shift+return", "ctrl+shift+enter"),
    ("right  option", "alt_r"), (1, "1"), ("esc", "escape"), ("ctrl+alt+v", "ctrl+alt+v"),
])
def test_mac_words_become_the_configs(typed, stored):
    assert combo.normalize(typed) == stored
    if stored != "super+d":
        assert combo.problem(stored, mac=True) == ""


@pytest.mark.parametrize("typed", ["ctrl+banana", "hyper+v", "ctrl+", "", "v+ctrl+x"])
@pytest.mark.parametrize("mac", [True, False])
def test_unknown_keys_are_refused(typed, mac):
    assert combo.problem(combo.normalize(typed), mac=mac)


def test_command_v_is_paste_on_a_mac_only():
    assert "Paste" in combo.problem("super+v", mac=True)
    assert combo.problem("super+v", mac=False) == ""
    assert combo.problem("pause", mac=True) and not combo.problem("pause", mac=False)


def test_labels_are_what_the_keyboard_says():
    assert combo.label("ctrl+alt+v", mac=True) == "Control+Option+V"
    assert combo.label("alt_r", mac=True) == "Right Option"
    assert combo.label("super+page_up", mac=True) == "Command+Page Up"
    assert combo.label("ctrl+alt+v", mac=False) == "ctrl+alt+v"


def test_a_mac_is_told_to_copy_the_text_first(monkeypatch):
    monkeypatch.setattr(combo, "is_mac", lambda: True)
    assert combo.read_aloud("ctrl+alt+s") == \
        "Copy text (Command+C), then press Control+Option+S to hear it spoken."
    monkeypatch.setattr(combo, "is_mac", lambda: False)
    assert combo.read_aloud("ctrl+alt+s").startswith("Select text and press ctrl+alt+s")


# ── setup ────────────────────────────────────────────────────────────────

def test_every_offered_shortcut_works_on_its_system():
    for options, mac in ((steps._MAC_HOTKEY_OPTIONS, True), (steps._HOTKEY_OPTIONS, False)):
        for key, *_ in options[:-1]:
            assert combo.normalize(key) == key and combo.problem(key, mac=mac) == ""
    assert "Super" not in str(steps._MAC_HOTKEY_OPTIONS) and "Alt" not in str(steps._MAC_HOTKEY_OPTIONS)


def test_a_custom_shortcut_is_asked_again_until_it_can_work(monkeypatch, capsys):
    typed = iter(["ctrl+banana", "command+v", "Cmd+Shift+D"])
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: len(options) - 1)
    monkeypatch.setattr(steps, "_ask", lambda prompt, default="": next(typed))
    assert steps._choose_hotkey(steps._MAC_HOTKEY_OPTIONS, 0, "control+option+r") == "super+shift+d"
    out = capsys.readouterr().out
    assert "no key called 'banana'" in out and "Command+V is Paste" in out


@pytest.mark.parametrize("mac, first", [(True, "Control + Option"), (False, "Ctrl + Alt")])
def test_setup_offers_the_keys_this_keyboard_has(monkeypatch, mac, first):
    offered = []
    monkeypatch.setattr(steps, "_ask_choice", lambda options, default=0: offered.append(options) or default)
    monkeypatch.setattr(steps, "_select_output_backend", lambda state: None)
    state = steps.SetupState(checks=dict(_LINUX_CHECKS, is_mac=mac))
    steps._step_hotkey(state)
    assert state.hotkey == "ctrl+alt+v" and offered[0][0][1].startswith(first)


@pytest.mark.parametrize("answer, code, stored", [
    ("control+option+d", 0, "ctrl+alt+d"), ("ctrl+banana", 2, None)])
def test_setup_answers_are_checked_too(cfg_paths, monkeypatch, capsys, answer, code, stored):  # noqa: F811
    _patch_noninteractive(monkeypatch)
    assert noninteractive.run_setup_noninteractive({"hotkey": answer}) == code
    if stored:
        assert config.load(cfg_paths).hotkey.key == stored
    else:
        assert "no key called 'banana'" in capsys.readouterr().out


@pytest.mark.parametrize("key, warned", [("super+v", True), ("cmd+hyper+v", True), ("ctrl+alt+v", False)])
def test_doctor_names_a_shortcut_that_cannot_work(cfg_paths, key, warned):  # noqa: F811
    config.secure_write(cfg_paths, f'[hotkey]\nkey = "{key}"\n')
    assert (key in health._shortcut_problem()) is warned


@pytest.mark.parametrize("key", ["return", "esc", "page_up", ",", "f13"])
def test_evdev_knows_every_key_setup_takes(key):
    """Linux: setup accepted a key and the service then died of it."""
    ecodes = pytest.importorskip("evdev").ecodes
    from voiceio.hotkeys import evdev
    for name in {*combo._KEYS, *combo._NOT_ON_A_MAC} - {*combo.MODIFIERS, *combo._SIDES}:
        code = evdev._NAMED_KEYS.get(name, name.upper())
        assert not combo.problem(f"ctrl+{name}", mac=False) and hasattr(ecodes, f"KEY_{code}")
    assert combo.normalize(key) in {*evdev._NAMED_KEYS, "f13"}


def test_evdev_refuses_a_modifier_it_does_not_know():
    """"hyper+x" fired on every plain x."""
    pytest.importorskip("evdev")
    from voiceio.hotkeys.evdev import EvdevHotkey
    with pytest.raises(ValueError, match="hyper"):
        EvdevHotkey().start("hyper+x", lambda: None)
    assert combo.problem("alt_r", mac=False) and not combo.problem("alt_r", mac=True)
