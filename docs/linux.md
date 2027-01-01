# Linux support & troubleshooting

## Desktop matrix

| Desktop | Text injection | Live preview | Hotkey |
|---|---|---|---|
| GNOME (Wayland/X11) | IBus, ydotool/xdotool fallback | Yes (IBus preedit) | evdev, GNOME shortcut, pynput (X11) |
| KDE Plasma (Wayland) | IBus (enable in Virtual Keyboard), ydotool | Yes with IBus | evdev |
| Hyprland / sway | IBus, else wtype → ydotool | Yes with IBus | evdev, or compositor `voiceio toggle [--press\|--release]` |
| i3 / other X11 | IBus, xdotool | Yes with IBus | pynput, evdev |
| NixOS | As above | As above | Flake udev rule (`github:Hugo0/voiceio`) |

- **Input methods:** IBus is required for Wayland underlined preedit; fcitx5 is left untouched (falls back to wtype/ydotool). Where IBus reaches no text field, as in many terminals, the text is pasted. With fcitx5, its clipboard bridge is used if you have it.
- **Password fields:** where the text field says it is one (IBus: GTK apps, Chrome on Wayland; not Firefox), a dictation started there is cancelled, and one that reaches it later is not typed there. Neither is kept ([Your data](data.md)).
- **Mid-sentence:** `voiceio config set output.continue_sentence true`, then `voiceio service restart`, adds the missing space and drops the capital of a small word ("I think that" + "The plan works"). It reads the text around the cursor from the app, in memory only.
- **Recording bubble (Wayland, off by default):** a small pill at the bottom of the screen that says voiceio is listening and can show your words as you speak. It never takes the focus, and clicks go through it. It works on KDE, sway, Hyprland and other desktops with layer-shell, not on GNOME or X11. Turn it on with `voiceio config set bubble.enabled true`, then `voiceio service restart`; `bubble.show_text true` adds the words. It needs gtk4-layer-shell and pycairo (Debian 13, Ubuntu 25.04 or newer: `libgtk4-layer-shell0 gir1.2-gtk4layershell-1.0 gir1.2-gtk-4.0 python3-gi-cairo`; Fedora: `gtk4-layer-shell python3-cairo gobject-introspection`; Arch: `gtk4-layer-shell python-cairo`). `voiceio doctor` says what is missing.
- **Live words without IBus:** on KDE, IBus can leave you typing Latin letters after a dictation when your other layout is Cyrillic or Greek. To see your words without it, turn on the bubble with `show_text`, and set `output.method clipboard` and `output.type_live false`: the text is then typed once, at the end.
- **Typing while you dictate:** with wtype, ydotool or xdotool, voiceio corrects words it has typed by pressing BackSpace. Press an editing key yourself (on X11 also: click) and it stops deleting for that dictation and only adds new words. On Wayland this needs the evdev hotkey and can't see clicks. voiceio keeps the times of the last few key presses and clicks, and how far a click was from the edge of the screen, in memory only.
- **Style per app** (`voiceio style on`) needs to know which app has focus: Hyprland, sway, niri and X11 say so, KDE through a KWin script. GNOME on Wayland only shows GTK and X11 apps (X11 ones with `xdotool` installed) and most terminals; anything else there is typed as usual. `gsettings set org.gnome.desktop.interface toolkit-accessibility true` adds Firefox, not Chrome. GNOME and KDE on Wayland need the IBus typer for it.
- **evdev / ydotool permissions:** `voiceio doctor --fix` installs `60-voiceio-uaccess.rules` (keyboards, for the shortcut) and, for ydotool 0.x, `70-voiceio-uinput.rules` in `/etc/udev/rules.d/`. They work at once, without a new login. ydotool 1.x needs its daemon: `doctor --fix` turns on the service its package brings. Fallback: `sudo usermod -aG input $USER`.
- **Tap vs hold:** `[hotkey] mode = "auto"` taps to toggle and holds (`>= hold_ms`, 1s) for push-to-talk. Holding needs evdev or pynput: a shortcut of GNOME or KDE only says that it was pressed, so press it again to stop. In Hyprland and sway, bind `voiceio toggle --press` and `--release`. For Bluetooth/KVM latency, set `audio.input_latency_ms` (up to 5000).

## Typers tested in CI

The `typing-e2e` CI job types a mixed string (ASCII punctuation, a leading `-`, shell characters, `é ñ ü`, an em dash, `中文`) into a real window and requires the exact text, then a streaming-style correction (BackSpace, retype). On Wayland it also presses keys on a virtual keyboard and checks that corrections stop after them. Run it locally with `packaging/ci/typing-e2e.sh x11|wayland`.

The `bubble-e2e` job shows the real recording bubble on headless sway and checks that it can be seen, leaves the focus alone and lets a click through (`packaging/ci/typing-e2e.sh bubble`).

| Backend | Tested in CI | How |
|---|---|---|
| xdotool | Yes, ASCII exact | Xvfb, Tk text field; also the automatic X11 choice. Characters not on the keyboard layout (`é`, `中`) are typed by remapping a spare key, and about 1 in 400 is lost when the app reads the key after xdotool unmaps it; the test tolerates exactly that |
| clipboard (X11: xclip + xdotool Ctrl+V) | Yes | Xvfb, Tk text field |
| wtype | Yes | headless sway, foot terminal; also the automatic sway choice |
| clipboard (Wayland: wl-copy + wtype) | Yes | headless sway, foot; the terminal is detected and pasted with Ctrl+Shift+V |
| ydotool | No | needs `/dev/uinput` and ydotoold |
| IBus, fcitx5 bridge | No | needs a running IM daemon and a GNOME/KDE session |
| Hyprland, niri, KDE, GNOME focus detection | No | only sway's is exercised |

## Distro packages & NixOS

`.deb` and `.rpm` are attached to every [GitHub release](https://github.com/Hugo0/voiceio/releases/latest) (bundle Python in `/usr/lib/voiceio`; run `voiceio setup` as your user, never `sudo`). NixOS exposes `nixosModules.default` (`programs.voiceio.enable = true`) and `homeManagerModules.default` (`services.voiceio.enable = true`).

## Troubleshooting

| Problem | Fix |
|---|---|
| Nothing types | `voiceio doctor --fix`. On KDE also pick "IBus Wayland" yourself: System Settings → Virtual Keyboard, then log out and in |
| Hotkey does nothing on Wayland | `voiceio doctor --fix` (udev rule), then `voiceio service restart`; or bind `voiceio toggle` yourself (KDE: System Settings, search for Shortcuts, Add New → Command or Script…) |
| `sounddevice` missing | Reinstall with `[desktop]` extra |
| "Install paths that will break" | Installed via `uvx`; reinstall with `uv tool` or `pipx`, then `voiceio setup` |
| `^V` or no paste in terminal | Set `output.paste_keys ctrl+shift+v` (auto-detected on Hyprland/sway/niri/X11) |
| No underline in GTK 4 apps (GNOME) | Theme missing preedit CSS; add `preedit.whole { text-decoration: underline; }` to `~/.config/gtk-4.0/gtk.css` |
| Change the settings, or repair | `voiceio setup` again |
| Start over | `voiceio uninstall`, then the install line again |
| Nothing after login (Hyprland, i3 or sway started by hand) | Add `voiceio service start` to its startup commands |

Logs: `journalctl --user -u voiceio` or `~/.local/state/voiceio/voiceio.log`.
