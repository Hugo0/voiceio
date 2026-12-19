# Commands

> **Note:** the CLI is being restructured for v1.0. This list is the target layout. Check it against `voiceio --help` before release.

| Command | What it does |
|---|---|
| `voiceio run` | Start the dictation daemon in the foreground (the systemd unit runs this) |
| `voiceio toggle [--press\|--release]` | Start/stop recording on the running daemon. Bind it to a key if you don't use evdev; bind `--press` and `--release` (Hyprland `bindr`, sway `--release`) for push-to-talk |
| `voiceio cancel` | Abandon the dictation in progress: nothing is typed, saved to history or kept as audio. Bind it to a key, or set `[hotkey] cancel_key`
| `voiceio setup` | Guided setup (`--defaults` / `--answers '{json}'` for scripts) |
| `voiceio doctor [--fix]` | Check every backend; `--fix` repairs what it can, asking before anything that needs sudo |
| `voiceio doctor --selftest [--report]` | No mic or desktop needed: loads the speech model (downloading it, size shown), transcribes a bundled spoken clip (`heard: "…"`) and lists which typers are available ("not verified here": nothing headless can see text arrive). One `✓`/`✗` line per stage with the fix; exit 0 only if model and transcription pass. On a failure in a terminal it offers (default No) a report naming the stage; `--report` goes straight to it (shown and confirmed first) |
| `voiceio doctor --report [--comment "..."] [--yes]` | Post a short anonymous install report (versions, desktop, chosen backends, failed checks; no names, paths or transcripts) to the [public feedback board](https://voiceio.dev/#feedback). Shows the exact text and asks first; `--yes` skips the question (agents: ask the user before using it). Without a terminal or `--yes` it only prints the report. After posting it prints a link to your report, where the maintainer answers |
| `voiceio replies` | Read the answers to the reports this computer posted (last 60 days), newest first; `[new]` marks replies since you last looked. Fetches only those threads. `voiceio doctor` says when the maintainer has answered |
| `voiceio service install\|uninstall\|start\|stop\|restart\|status\|logs` | systemd user unit: start on login, restart on crash; `logs -f` follows |
| `voiceio models list\|bench\|use` | See, compare and pick speech models ([Choosing a model](models.md)) |
| `voiceio vocab` | Manage the vocabulary that steers the decoder |
| `voiceio corrections` | Manage find/replace rules for words it still gets wrong |
| `voiceio learn …` | Personalize: label → review → augment → build → eval → train → promote |
| `voiceio history` | Search what you have dictated |
| `voiceio paste-last` | Type the last dictation again into the focused app (through the running daemon's typer) |
| `voiceio copy-last` | Copy the last dictation to the clipboard |
| `voiceio config` | Show or set config values |
| `voiceio uninstall` | Remove the service, IBus component, shortcuts and symlinks (asks before deleting your data) |
