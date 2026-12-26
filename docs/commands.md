# Commands

| Command | Description |
|---|---|
| `voiceio run` | Run the dictation daemon in the foreground |
| `voiceio toggle [--press\|--release]` | Toggle or push-to-talk via socket |
| `voiceio cancel` | Abandon the dictation: nothing more is typed, and nothing is kept. Words already typed are deleted where that is safe |
| `voiceio setup [--defaults\|--answers JSON]` | Guided or non-interactive setup |
| `voiceio doctor [--fix\|--selftest\|--live\|--report]` | Check backends, auto-fix, headless selftest, or post a short public report (it shows you the text first: read it) |
| `voiceio replies` | Read the replies to the reports you posted from this computer |
| `voiceio service install\|uninstall\|start\|stop\|restart\|status\|logs` | Manage systemd / launchd daemon |
| `voiceio polish [raw\|tidy\|clean\|polish\|up\|down\|next]` | Show or set how much dictated text is edited, from the next dictation on |
| `voiceio style [on\|off] [--in SECONDS]` | Text written the way the focused app wants it; without `on` or `off` (or with `--in`) it shows the app it sees, its style and why |
| `voiceio models list\|bench\|use\|sherpa` | Manage speech models ([docs/models.md](models.md)) |
| `voiceio vocab` / `voiceio corrections` | Manage hotword vocabulary and replacement rules |
| `voiceio learn …` | Personalize: label, review, augment, build, eval, train, promote, schedule |
| `voiceio history` / `paste-last` / `copy-last` | What you dictated; type the last one again, or all that could not be typed; copy the last one |
| `voiceio config` / `voiceio uninstall` | Read/write config or remove service & symlinks |
