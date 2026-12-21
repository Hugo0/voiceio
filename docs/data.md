# Your data

All files are local (`0600` files, `0700` dirs) under standard XDG paths. Recordings, traces, and window titles are **opt-in**; logs never record transcripts.

| Path | Contents |
|---|---|
| `~/.config/voiceio/` | `config.toml`, `vocabulary.txt`, `vocab_stats.json`, `corrections.json`, `flagged.txt`, `consent.json`, `hints.json` |
| `~/.local/state/voiceio/` | `history.jsonl` (`[history]`), `recordings/*.wav` (`[data] retain_audio`), `streaming_trace.jsonl` / `postcorrect_pairs.jsonl` (`capture_intermediates`), `voiceio.log`, `stacks.log` (`kill -USR1`), `ping.json` |
| `~/.local/share/voiceio/learn/` | `labels.jsonl`, `augment/`, `datasets/`, `exports/`, `models/`, `runs/` |

- **Mic keep-warm:** `[audio] keep_warm` (`"auto"` = mains or within `warm_minutes` on battery; `"always"`; `"never"`). 1s in-memory pre-buffer is discarded unless dictation starts.
- **Opt-in weekly ping (`[telemetry] ping = true`):** off by default. Sends at most once per 7 days to `https://ping.voiceio.dev/ping` with 5 fields (`v`, `distro`, `desktop`, `session`, `decoder`) — no ID, IP, or text. Totals are public at `/ping/stats`.
