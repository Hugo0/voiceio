# Phone dictation (`voiceio.server`)

`python -m voiceio.server` (`[server]` extra) (with `ffmpeg` on the PATH) exposes `POST /transcribe`, `WS /ws/transcribe`, `WS /ws/conversation` and `POST /tts` on `127.0.0.1` by default. Behind a VPN/reverse proxy, set `VOICE_TOKEN` and `VOICE_ALLOWED_ORIGINS` (`VOICE_MODEL`, `VOICE_LANES`, `VOICE_HOST`, `VOICE_PORT` override config). It starts from the `config.toml` of the account it runs under: with `[data] retain_audio = true` there, what phones say is kept too.

Sync personalization and recordings with your desktop:

```bash
scripts/sync_personalization.sh myserver [--model]   # push vocab, corrections; the fine-tune needs a restart
scripts/pull_phone_dictation.sh myserver             # pull retained WAVs -> voiceio learn import
```

`/ws/transcribe` is one dictation: 16 kHz mono signed 16-bit little-endian audio, then `{"type":"stop"}`, answered by a `final`. `"failed":true` in it means that the decoder failed: `text` is what it had understood before, maybe `""`, and not silence.

## Hands-free conversation (`WS /ws/conversation`)

This is new and not yet tried with many phones. Measured so far:

- where turns end, on recorded calls in English and Spanish (table below);
- times, with a synthetic voice on servers with 4 CPUs, Parakeet and Whisper small: from the end of a finished sentence to `end_of_turn` 0.58 to 0.67 s, to `final` 0.77 to 0.94 s (medians).

Not measured: real phones and their microphones, noisy rooms, other languages.

One socket, many turns, no button: the server hears where a turn ends. Send audio as binary frames, 16 kHz mono signed 16-bit little-endian, any frame size up to 1 MB. Sending nothing between turns is fine, for hours; then start again about half a second before the first word.

You may send, at any time:

```json
{"type":"config","end_of_turn":{"finished":0.5,"unclear":0.7,"trailing":2.0},"language":"en"}
{"type":"end_turn"}
{"type":"discard"}
```

- `config` counts from the next turn. `end_of_turn` is how many seconds of silence end a turn that sounds `finished`, `unclear` or `trailing` ("Check the tests and"). `finished` and `unclear` take 0.4 to 2, `trailing` 0.4 to 5; one you leave out gets the value above.
- `language` (default: the server's) is for that judgement and nothing else: the model's language is the server's. It works for `en` and `es`; any other language is always `unclear`.
- `end_turn` ends the current turn now. `discard` drops it, without an `end_of_turn` or a `final`; right after `end_of_turn` it drops that turn's `final`, unless it is already on its way. Without a turn, and with no `final` on its way, `end_turn` is answered by `dropped` (nothing was heard) and `discard` does nothing.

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
- `maybe_end`: the speaker paused, and as things stand the turn ends in `ends_in` seconds. Prepare an answer, but don't give it yet; on `resumed`, throw it away. There may be several, or none.
- `end_of_turn` is binding: what is said later is a new turn. `final` follows, with `text` `""` if it was no speech. `ms` is the time between the two. A turn as long as `max_audio_secs` ends there, with `"cut_short":true` and a `"why"`. `"failed":true` is there only when the decoder failed: `text` is then what it had understood before, maybe `""`, and not silence. Ask the speaker to say it again.
- `{"type":"dropped","turn":1}`: this turn gets no `final`. Either no audio came for 10 s in the middle of it, or you sent `end_turn` and nothing had been heard (then there was no `speech_start`). The socket stays usable.
- If the connection breaks, its turns are over, and a new one brings no `final` of theirs. Keep the audio of a turn until its `final` is there, and send it again if it never comes. (With `[data] retain_audio = true` the server still writes a turn that had its `end_of_turn` to its own history.)
- `{"type":"error","code":"...","error":"..."}`: `busy` (another conversation is active; the socket closes), `failed` (the socket closes; also when you send much more than the decoder can take, which is about eight minutes of audio in frames of one second, and three in frames of 20 ms), `bad_config` (nothing was changed) or `bad_message`.

One conversation runs at a time; dictation and `/tts` go on beside it. The place of a client that stops answering pings is free again within about 10 s. Remove your own speaker's sound before you send, or your answers will start turns. 
How a turn sounds is judged by the voice, with [turn-1-mini](https://huggingface.co/p99lab/turn-1-mini) by p99lab (Apache-2.0, 7 MB, fetched by the first conversation; `/health` says `"turn_voice":true` once it is loaded). A last word such as "and", or a comma, holds the turn open as well. Without the model only the text decides, which cuts people off more often and needs a fast decoder. On recorded calls with people ([eot-bench](https://github.com/livekit/eot-bench)), with the default waits:

| | pauses in mid-turn that ended the turn | end of speech → `end_of_turn` (median, p90) |
|---|---|---|
| English | 7.4 % | 0.62 s, 1.51 s |
| English, other accents | 9.6 % | 0.59 s, 1.56 s |
| English, very short turns | 15.8 % | 0.50 s, 2.00 s |
| Spanish | 17.4 % | 0.49 s, 0.86 s |

Measure it with `scripts/bench/turn_end.py`. If your users pause a lot, raise `finished` and `unclear`.

## Speech (`POST /tts`)

`{"text":"...","voice":"...","speed":1.0}` answers with a WAV file (503 without a speech engine: install the `[tts]` extra or espeak-ng). With Piper, `VOICE_TTS_MODEL` picks the voice, not `voice`. With `"stream":true` it answers with raw signed 16-bit little-endian mono samples as they are made, at the rate in the `X-TTS-Sample-Rate` header. They come a sentence at a time, with Pocket in smaller pieces. Close the request and synthesis stops. With `VOICE_TOKEN` or `VOICE_SHARED=1` set, `voice` can't name a file; `VOICE_TTS_VOICE` still can. If synthesis fails halfway, the connection breaks off instead of ending normally.

## One server for several people

- `VOICE_SHARED=1`: nothing one request said is kept or can reach another. Off are the prompt made of recent texts, the vocabulary usage counts, and the history and recordings of `[data] retain_audio`. Your vocabulary and corrections still apply to everyone. Logs never hold text, on any server.
- `VOICE_MAX_QUEUE=4`: how many `/transcribe` requests may wait while one is being decoded. One more gets 503 with `Retry-After`. Default: no limit.

`/health` reports both, as `shared` and `max_queue`.
