# Linux support & troubleshooting

## Desktop matrix

| Desktop | Text injection | Live preview | Hotkey |
|---|---|---|---|
| GNOME (Wayland/X11) | IBus, ydotool/xdotool fallback | Yes (IBus preedit) | evdev, GNOME shortcut, pynput (X11) |
| KDE Plasma (Wayland) | IBus (enable in Virtual Keyboard), ydotool | Yes with IBus | evdev |
| Hyprland / sway | IBus, else wtype → ydotool | Yes with IBus | evdev, or compositor `voiceio toggle [--press\|--release]` |
| i3 / other X11 | IBus, xdotool | Yes with IBus | pynput, evdev |
| NixOS | As above | As above | Flake udev rule (`github:Hugo0/voiceio`) |

- **Input methods:** IBus is required for Wayland underlined preedit; fcitx5 is left untouched (falls back to wtype/ydotool). Terminals fall back to clipboard.
- **evdev / ydotool permissions:** `voiceio doctor --fix` installs `/etc/udev/rules.d/60-voiceio-uaccess.rules` (works immediately without re-login). Fallback: `sudo usermod -aG input $USER`.
- **Tap vs hold:** `[hotkey] mode = "auto"` taps to toggle and holds (`>= hold_ms`, 1s) for push-to-talk. For Bluetooth/KVM latency, set `audio.input_latency_ms` (up to 5000).

## Distro packages & NixOS

`.deb` and `.rpm` are attached to every [GitHub release](https://github.com/Hugo0/voiceio/releases/latest) (bundle Python in `/usr/lib/voiceio`; run `voiceio setup` as your user, never `sudo`). NixOS exposes `nixosModules.default` (`programs.voiceio.enable = true`) and `homeManagerModules.default` (`services.voiceio.enable = true`).

## Troubleshooting

| Problem | Fix |
|---|---|
| Nothing types | `voiceio doctor --fix` (IBus component / GNOME source / KDE Virtual Keyboard) |
| Hotkey does nothing on Wayland | `voiceio doctor --fix` (udev rule) or bind `voiceio toggle` |
| `sounddevice` missing | Reinstall with `[desktop]` extra |
| "Install paths that will break" | Installed via `uvx`; reinstall with `uv tool` or `pipx`, then `voiceio setup` |
| `^V` or no paste in terminal | Set `output.paste_keys ctrl+shift+v` (auto-detected on Hyprland/sway/niri/X11) |
| No underline in GTK 4 apps (GNOME) | Theme missing preedit CSS; add `preedit.whole { text-decoration: underline; }` to `~/.config/gtk-4.0/gtk.css` |
| Start over | `voiceio uninstall && voiceio setup` |

Logs: `journalctl --user -u voiceio` or `~/.local/state/voiceio/voiceio.log`.
