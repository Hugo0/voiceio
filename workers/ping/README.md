# voiceio-ping

Cloudflare Worker + D1 backing voiceio's opt-in weekly install count (`voiceio/telemetry.py`).

- `POST https://ping.voiceio.dev/ping` with `{"v", "distro", "desktop", "session", "decoder"}` (short lowercase labels, <=1 KB) increments the ISO-week counter → `204`. No IP, headers, install ID, or logs (`[observability] enabled = false`).
- `GET https://ping.voiceio.dev/ping/stats` returns public totals for the last 12 ISO weeks.

## Deploy & test

Always pass `--config wrangler.toml` so Wrangler does not pick up the repo-root `wrangler.jsonc` (the site Worker):

```bash
wrangler d1 execute voiceio-ping --remote --file=schema.sql --config wrangler.toml
wrangler deploy --config wrangler.toml
node --check src/index.js && node --test
```
