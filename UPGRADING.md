# Upgrading to voiceio 1.0+

1.0 is a breaking release from 0.x:

- **Install:** desktop deps moved to an extra: `pipx install --force 'python-voiceio[desktop]'` (`[server]` for headless).
- **Commands:** `voiceio` → `voiceio run`; `voiceio correct` → `voiceio corrections add/list/remove/flagged`; `voiceio correct --vocab` → `voiceio vocab show`; `voiceio test` → `voiceio doctor --live`; `voiceio logs` → `voiceio service logs`; `voiceio eval` → `voiceio models bench` / `voiceio learn eval`. Run `voiceio service install` to update the systemd unit.
- **Cloud mining removed:** `voiceio-correct.timer` and its state files are auto-removed on `voiceio run`. Use `voiceio vocab suggest` and `voiceio learn`.
- **Recordings opt-in:** 1.0 does not keep WAVs/traces by default. Re-enable with `voiceio config set data.retain_audio true`.
- **Defaults:** 2 decode lanes (`model.decode_lanes = 2`), 8s freeze chunks, 3s `[postcorrect]` timeout, no transcript text in logs.
- **Config renames:** `[autocorrect]` → `[cloud]`; `autocorrect.protect_languages` → `model.protect_languages` (old keys still read). `output.min_recording_secs`, `output.cancel_window_secs`, `autocorrect.mine_corrections` removed.
- **Pre-1.0 test pollution:** `voiceio learn clean --apply` removes old test-suite "Hello world" history rows if `voiceio doctor` flags them.
