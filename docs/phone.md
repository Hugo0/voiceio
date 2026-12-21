# Phone dictation (`voiceio.server`)

`python -m voiceio.server` (`[server]` extra) exposes `POST /transcribe` and `WS /ws/transcribe` on `127.0.0.1` by default. Behind a VPN/reverse proxy, set `VOICE_TOKEN` and `VOICE_ALLOWED_ORIGINS` (`VOICE_MODEL`, `VOICE_LANES`, `VOICE_HOST`, `VOICE_PORT` override config).

Sync personalization and recordings with your desktop:

```bash
scripts/sync_personalization.sh myserver [--model]   # push vocab, corrections, fine-tune
scripts/pull_phone_dictation.sh myserver             # pull retained WAVs -> voiceio learn import
```
