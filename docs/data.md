# Your data

All files are local, under standard XDG paths, in folders only you can open (`0700`). Recordings, traces, and window titles are **opt-in**; logs and notifications never contain transcripts (an error whose message could quote one is logged with its type and location only).

| Path | Contents |
|---|---|
| `~/.config/voiceio/` | `config.toml`, `vocabulary.txt`, `vocab_stats.json`, `corrections.json`, `flagged.txt`, `consent.json`, `hints.json` |
| `~/.local/state/voiceio/` | `history.jsonl` (`[history]`), `recordings/*.wav` (`[data] retain_audio`), `streaming_trace.jsonl` / `postcorrect_pairs.jsonl` (`capture_intermediates`), `voiceio.log`, `stacks.log` (`kill -USR1`), `ping.json`, `log-scrub.json` |
| `~/.local/share/voiceio/learn/` | `labels.jsonl`, `augment/`, `datasets/`, `exports/`, `models/`, `runs/` |

- **Style per app and text fields:** with `[style]` on, the focused app's name and window title pick a style, and are then forgotten: not stored, not logged, not sent to a model. The same goes for the text around the cursor that `[output] continue_sentence` reads.
- **Apps set to `raw`:** what you dictate there reaches no model, not even as context for a later dictation. While some app is set to `raw` and voiceio cannot tell which app has focus, that dictation gets no model either.
- **Password fields (IBus typer, where the app marks them):** nothing is typed, pasted or given to a model, and neither the text nor its audio is stored. A dictation started in one is cancelled. If you move into one later, the words stay in memory until your next dictation, for `voiceio paste-last` to type them somewhere else.
- **Recording length:** `[audio] max_recording_secs` (default `1800`, 30 min; `0` = no limit). A recording that long stops, is transcribed like any other, and a notification says why. The audio is in memory and the crash spool until then (about 230 MB an hour).
- **While running:** sockets, locks and the crash spool live in `$XDG_RUNTIME_DIR` (RAM, yours alone), or in `~/.local/state/voiceio/` where there is none (macOS). Never in `/tmp`.
- **Old logs:** versions up to 1.25.4 could write dictated text into voiceio's logs (the command line of a failed `xdotool`/`wtype`/`ydotool type`; before 1.0, debug lines too). Up to 1.26.0, `crash.log` also kept the text of a crashed `voiceio say`. The daemon removes those lines and arguments once at start (`voiceio doctor --fix` too) and records only how many in `log-scrub.json`; `voiceio doctor` shows the count. The systemd journal is not rewritten.
- **Mic keep-warm:** `[audio] keep_warm` (`"auto"` = mains or within `warm_minutes` on battery; `"always"`; `"never"`). 1s in-memory pre-buffer is discarded unless dictation starts.
- **Opt-in weekly ping (`[telemetry] ping = true`):** off by default. Sends at most once per 7 days to `https://ping.voiceio.dev/ping` with 5 fields (`v`, `distro`, `desktop`, `session`, `decoder`) — no ID, IP, or text. Totals are public at `/ping/stats`.
