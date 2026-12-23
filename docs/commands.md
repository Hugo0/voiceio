# Commands

| Command | Description |
|---|---|
| `voiceio run` | Run the dictation daemon in the foreground |
| `voiceio toggle [--press\|--release]` | Toggle or push-to-talk via socket |
| `voiceio cancel` | Abort active dictation without typing or saving |
| `voiceio setup [--defaults\|--answers JSON]` | Guided or non-interactive setup |
| `voiceio doctor [--fix\|--selftest\|--live\|--report]` | Check backends, auto-fix, headless selftest, or post anonymous install report |
| `voiceio replies` | Read maintainer replies to posted install reports |
| `voiceio service install\|uninstall\|start\|stop\|restart\|status\|logs` | Manage systemd / launchd daemon |
| `voiceio polish [raw\|tidy\|clean\|polish\|up\|down\|next]` | Show or set how much dictated text is edited, from the next dictation on |
| `voiceio style [on\|off] [--in SECONDS]` | Text written the way the focused app wants it; shows the app it sees, its style and why |
| `voiceio models list\|bench\|use\|sherpa` | Manage speech models ([docs/models.md](models.md)) |
| `voiceio vocab` / `voiceio corrections` | Manage hotword vocabulary and replacement rules |
| `voiceio learn …` | Personalize: label, review, augment, build, eval, train, promote, schedule |
| `voiceio history` / `paste-last` / `copy-last` | Inspect or reuse recent dictations |
| `voiceio config` / `voiceio uninstall` | Read/write config or remove service & symlinks |
