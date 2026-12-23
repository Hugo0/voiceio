# Phone dictation (`voiceio.server`)

`python -m voiceio.server` (`[server]` extra) exposes `POST /transcribe`, `WS /ws/transcribe`, `WS /ws/conversation` and `POST /tts` on `127.0.0.1` by default. Behind a VPN/reverse proxy, set `VOICE_TOKEN` and `VOICE_ALLOWED_ORIGINS` (`VOICE_MODEL`, `VOICE_LANES`, `VOICE_HOST`, `VOICE_PORT` override config).

Sync personalization and recordings with your desktop:

```bash
scripts/sync_personalization.sh myserver [--model]   # push vocab, corrections, fine-tune
scripts/pull_phone_dictation.sh myserver             # pull retained WAVs -> voiceio learn import
```

## Hands-free conversation (`WS /ws/conversation`)

One socket, many turns, no button: the server hears where a turn ends. Send audio as binary frames, 16 kHz mono signed 16-bit little-endian, any frame size up to 1 MB. Sending nothing between turns is fine, for hours; then start again about half a second before the first word.

You may send, at any time:

```json
{"type":"config","end_of_turn":{"finished":0.5,"unclear":0.7,"trailing":2.0},"language":"en"}
{"type":"end_turn"}
{"type":"discard"}
```

- `config` counts from the next turn. `end_of_turn` is how many seconds of silence end a turn whose text sounds `finished` ("Lights off."), `unclear` ("lights off") or `trailing` ("Check the tests and"). `finished` and `unclear` take 0.4 to 2, `trailing` 0.4 to 5; one you leave out gets the value above.
- `language` (default: the server's) picks the word list for that judgement and nothing else: the model's language is the server's. There are lists for `en` and `es`; any other language is always `unclear`.
- `end_turn` ends the current turn now. `discard` drops it, without an `end_of_turn` or a `final`; right after `end_of_turn` it drops that turn's `final`, unless it is already on its way. Without a turn, `end_turn` is answered by `dropped` (nothing was heard) and `discard` does nothing.

You get:

```json
{"type":"ready","sample_rate":16000,"format":"pcm_s16le","channels":1,"max_audio_secs":120.0}
{"type":"speech_start","turn":1,"at":12.34}
{"type":"partial","turn":1,"text":"Check the tests"}
{"type":"maybe_end","turn":1,"text":"Check the tests and","kind":"trailing","ends_in":1.45}
{"type":"resumed","turn":1}
{"type":"maybe_end","turn":1,"text":"Check the tests and the docs.","kind":"finished","ends_in":0.0}
{"type":"end_of_turn","turn":1}
{"type":"final","turn":1,"text":"Check the tests and the docs.","ms":4,"cut_short":false}
```

- `at` is seconds of audio received since the socket opened.
- `maybe_end`: the speaker paused, and the turn ends in `ends_in` seconds unless more is said. Prepare an answer, but don't give it yet; on `resumed`, throw it away. There may be several, or none.
- `end_of_turn` is binding: what is said later is a new turn. `final` follows, with `text` `""` if it was no speech. `ms` is the time between the two. A turn as long as `max_audio_secs` ends there, with `"cut_short":true` and a `"why"`.
- `{"type":"dropped","turn":1}`: this turn gets no `final`. Either no audio came for 10 s in the middle of it, or you sent `end_turn` and nothing had been heard (then there was no `speech_start`). The socket stays usable.
- `{"type":"error","code":"...","error":"..."}`: `busy` (another conversation is active; the socket closes), `failed` (the socket closes), `bad_config` (nothing was changed) or `bad_message`.

One conversation runs at a time; dictation and `/tts` go on beside it. The place of a client that stops answering pings is free again within about 10 s. Remove your own speaker's sound before you send, or your answers will start turns. The waits need a model that is fast enough: with a slow one a turn ends when its text is there.

## Speech (`POST /tts`)

`{"text":"...","voice":"...","speed":1.0}` answers with a WAV file. With `"stream":true` it answers with raw signed 16-bit little-endian mono samples as they are made, at the rate in the `X-TTS-Sample-Rate` header. They come a sentence at a time, with Pocket in smaller pieces. Close the request and synthesis stops. With `VOICE_TOKEN` or `VOICE_SHARED=1` set, `voice` can't name a file; `VOICE_TTS_VOICE` still can. If synthesis fails halfway, the connection breaks off instead of ending normally.

## One server for several people

- `VOICE_SHARED=1`: nothing one request said is kept or can reach another. Off are the prompt made of recent texts, the vocabulary usage counts, and the history and recordings of `[data] retain_audio`. Your vocabulary and corrections still apply to everyone. Logs never hold text, on any server.
- `VOICE_MAX_QUEUE=4`: how many `/transcribe` requests may wait while one is being decoded. One more gets 503 with `Retry-After`. Default: no limit.

`/health` reports both, as `shared` and `max_queue`.
