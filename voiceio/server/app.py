"""HTTP + WebSocket surface over `ServerRuntime`.

Routes
    GET  /health          → model, device, uptime, TTS engine
    POST /transcribe      → buffered: audio bytes in, transcript JSON out
    WS   /ws/transcribe   → streaming: PCM in, interim transcripts + a final
    WS   /ws/conversation → hands-free: PCM in, one final per turn, no button
    POST /tts             → text in, WAV out (or raw PCM as it is made)

aiohttp rather than a heavier framework: it is one dependency, it speaks
WebSocket natively (so streaming needs nothing extra), and the transcription
path is I/O-trivial — the interesting resource is a single CPU-bound whisper
worker, which no amount of framework helps with.

Bind loopback and let whatever fronts this own authentication. Browsers are
refused unless their Origin is allowlisted, and `VOICE_TOKEN` adds a shared
bearer token (header, or `?token=` for WebSocket clients).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import subprocess
import threading
import time
import hmac
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for_all
from pathlib import Path

from aiohttp import WSMsgType, web

from voiceio.server.config import SAMPLE_RATE, ServerConfig
from voiceio.privacy import describe_transcript
from voiceio.server.conversation import PAUSE_BACKOFF_SECS, Conversation
from voiceio.server.runtime import (
    AudioTooLong,
    DecodeError,
    TTSUnavailable,
    ServerRuntime,
)
from voiceio.tts.base import SynthesisStopped, check

log = logging.getLogger("voiceio.server")

CONFIG = web.AppKey("config", ServerConfig)
RUNTIME = web.AppKey("runtime", ServerRuntime)
EXECUTOR = web.AppKey("executor", ThreadPoolExecutor)
TTS_EXECUTOR = web.AppKey("tts_executor", ThreadPoolExecutor)
LOCK = web.AppKey("lock", asyncio.Lock)
STREAM_SEM = web.AppKey("stream_sem", asyncio.Semaphore)
TURN_EXECUTOR = web.AppKey("turn_executor", ThreadPoolExecutor)
COMMIT_EXECUTOR = web.AppKey("commit_executor", ThreadPoolExecutor)
COMMITS = web.AppKey("commits", set)       # not done yet
CONVERSATION_SEM = web.AppKey("conversation_sem", asyncio.Semaphore)
QUEUE = web.AppKey("queue", dict)

GONE_CHECK_SECS = 0.05   # how soon a synthesis notices that its client has left
RETRY_AFTER_SECS = 2     # what a client is told when the /transcribe queue is full

# A conversation is pinged this often and has half as long to answer, so the
# place of a client that is gone is free again within about 10 s.
PING_SECS = 6.5
STREAM_PING_SECS = 30.0     # the same, for a dictation
MAX_CONVERSATION_MESSAGE = 1024 * 1024      # 32 s of audio in one message
MAX_COMMITS = 8                 # dictations waiting to be kept, before new ones wait too
MAX_UNREAD_MESSAGES = 1000      # messages a client may leave unread
MAX_UNHEARD_BYTES = 16 * 1024 * 1024        # sent ahead of a slow decoder
MESSAGE_BYTES = 1024            # what a message costs beside its data
FEED_BYTES = SAMPLE_RATE * 2    # judged in one go; the event loop runs in between

# Speech made but not yet taken by the client, for a "stream": true request:
# 16 MB, over 5 minutes. Past that the engine waits, and gives up on a client
# that takes nothing for TTS_STALL_SECS.
TTS_CHUNK_BYTES = 64 * 1024
TTS_CHUNKS_AHEAD = 256
TTS_STALL_SECS = 30.0

__all__ = ["build_app", "run"]


def _error(status: int, message: str, headers: dict | None = None) -> web.Response:
    return web.json_response({"ok": False, "error": message}, status=status, headers=headers)


# ── health ───────────────────────────────────────────────────────────────
async def handle_health(request: web.Request) -> web.Response:
    runtime: ServerRuntime = request.app[RUNTIME]
    # A decoder that is a server of its own is asked over HTTP.
    health = await asyncio.get_running_loop().run_in_executor(None, runtime.health)
    return web.json_response(health, status=200 if health["ok"] else 503)


# ── clients that leave ───────────────────────────────────────────────────
class _ClientGone(Exception):
    """The client closed the connection before its answer was ready."""


def _check_connected(request: web.Request) -> None:
    if request.transport is None or request.transport.is_closing():
        raise _ClientGone


async def _while_connected(request: web.Request, work: asyncio.Future):
    """What `work` returns; it is cancelled when the client leaves.

    aiohttp could cancel handlers on a disconnect, but only for every route at
    once, and a stream whose client is gone must still be finalized.
    """
    try:
        while not (await asyncio.wait({work}, timeout=GONE_CHECK_SECS))[0]:
            _check_connected(request)
        return work.result()
    finally:   # also when the server shuts down and cancels this handler
        work.cancel()


# ── buffered transcription ───────────────────────────────────────────────
async def handle_transcribe(request: web.Request) -> web.Response:
    runtime: ServerRuntime = request.app[RUNTIME]
    cfg: ServerConfig = request.app[CONFIG]
    t0 = time.monotonic()
    queue = request.app[QUEUE]

    def full() -> web.Response | None:
        if cfg.max_queue is None or queue["transcribe"] <= cfg.max_queue:
            return None
        return _error(503, "too many requests are waiting, try again soon",
                      {"Retry-After": str(RETRY_AFTER_SECS)})

    # Before the upload, which would be for nothing, and again after it: only
    # a request that is ready to be decoded takes a place.
    if refused := full():
        return refused
    try:
        data = await request.read()
    except web.HTTPRequestEntityTooLarge:
        raise
    except Exception as exc:  # noqa: BLE001 — client aborted mid-upload
        log.warning("body read failed: %s", exc)
        return _error(400, "could not read request body")

    if not data:
        return _error(400, "empty body: POST the audio bytes as the request body")
    if len(data) > cfg.max_bytes:
        return _error(413, f"audio too large ({len(data)} bytes, max {cfg.max_bytes})")
    if refused := full():
        return refused

    loop = asyncio.get_running_loop()
    queue["transcribe"] += 1    # the one being decoded and those waiting for it
    try:
        # One utterance at a time: the whisper worker is a single subprocess,
        # and queueing here keeps latency honest instead of thrashing the CPU.
        # A client that leaves gives its place to the next one.
        lock = request.app[LOCK]
        await _while_connected(request, asyncio.ensure_future(lock.acquire()))
        try:
            _check_connected(request)   # it may have left since the last look
            result = await loop.run_in_executor(
                request.app[EXECUTOR], runtime.transcribe, data,
            )
        finally:
            lock.release()
    except _ClientGone:
        log.info("transcribe: the client left the queue")
        return _error(499, "client closed the request")   # nobody reads it
    except AudioTooLong as exc:
        log.warning("rejected long audio: %s", exc)
        return _error(413, str(exc))
    except DecodeError as exc:
        log.warning("decode failed (%d bytes): %s", len(data), exc)
        return _error(415, f"could not decode audio: {exc}")
    except subprocess.TimeoutExpired:
        log.error("ffmpeg timed out on %d bytes", len(data))
        return _error(504, "audio decoding timed out")
    except Exception as exc:  # noqa: BLE001 — never crash the service
        log.exception("transcription failed")
        return _error(500, f"transcription failed: {type(exc).__name__}: {exc}")
    finally:
        queue["transcribe"] -= 1

    result["ms"] = round((time.monotonic() - t0) * 1000)
    log.info(
        "%.1fs audio → %dms: %s",
        result["audio_secs"], result["ms"], describe_transcript(result["text"]),
    )
    return web.json_response(result)


# ── streaming transcription ──────────────────────────────────────────────
async def handle_ws_transcribe(request: web.Request) -> web.WebSocketResponse:
    """Streaming transcription over a WebSocket.

    Client → server:
        binary frames  raw PCM: signed 16-bit little-endian, mono, 16000 Hz,
                       no header, any frame size. This is exactly what
                       `AudioContext` + a 16 kHz resample produces, and what
                       `ffmpeg -f s16le -ar 16000 -ac 1` emits.
        {"type":"stop"}   finish and return the final transcript
        {"type":"pause"}  optional hint that the speaker paused, which makes
                          the next interim happen sooner (never required)

    Server → client (all JSON text frames):
        {"type":"ready","sample_rate":16000,"format":"pcm_s16le","channels":1}
        {"type":"partial","text":...,"audio_secs":...}
        {"type":"final","text":...,"raw":...,"audio_secs":...,"ms":...,
         "cut_short":false}   ("failed":true too when a decode failed: "text"
                              is then what was understood before it)
        {"type":"error","error":...}

    The final frame is sent before the socket closes. A stream that sends
    neither audio nor stop for `stall_secs`, or passes `max_audio_secs`, still
    gets a final of the audio it sent, with "cut_short":true and a "why". A
    client that simply disconnects still gets its audio finalized server-side
    (for vocabulary statistics), it just is not around to read the result.
    """
    runtime: ServerRuntime = request.app[RUNTIME]
    cfg: ServerConfig = request.app[CONFIG]

    ws = web.WebSocketResponse(heartbeat=STREAM_PING_SECS, max_msg_size=cfg.max_bytes)
    await ws.prepare(request)

    # One streaming session at a time. There is a single whisper worker behind
    # this; a second concurrent session would not go faster, it would make both
    # sessions' interim text arrive late and unpredictably.
    sem: asyncio.Semaphore = request.app[STREAM_SEM]
    if sem.locked():
        await ws.send_json({"type": "error", "error": "another streaming session is active"})
        await ws.close()
        return ws

    async with sem:
        await _run_stream(ws, runtime, cfg, request.app)
    with contextlib.suppress(ConnectionError, RuntimeError):    # the place is free by now
        await ws.close()
    return ws


async def _hear_pongs(ws) -> None:
    """While the final decode runs: aiohttp sees a client's pong only when
    somebody receives, and hangs up on one it has not heard."""
    with contextlib.suppress(ConnectionError, RuntimeError):
        while not ws.closed:
            await ws.receive()


async def _run_stream(ws, runtime: ServerRuntime, cfg: ServerConfig, app) -> None:
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue = asyncio.Queue()
    t0 = time.monotonic()

    # StreamingSession's worker runs on its own thread, so interim text arrives
    # off-loop and has to be handed across explicitly.
    def on_interim(text: str) -> None:
        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(outbox.put_nowait, text)
        except RuntimeError:
            pass

    session, source, _typer = runtime.new_streaming_session(on_interim=on_interim)
    retain = runtime.retains    # as it was when this was said

    async def pump() -> None:
        """Forward interim text to the client as it appears."""
        last = None
        while True:
            text = await outbox.get()
            if text is None:
                return
            if text == last:
                continue  # nothing new to show; don't spend a frame on it
            last = text
            try:
                await ws.send_json({
                    "type": "partial",
                    "text": text,
                    "audio_secs": round(source.duration_secs, 2),
                })
            except (ConnectionError, RuntimeError):
                return

    pump_task = asyncio.create_task(pump())
    cut_short = ""   # why the stream ended without a stop, if it did
    room = round(cfg.max_audio_secs * SAMPLE_RATE) * 2    # bytes
    started = False
    try:
        session.start()
        started = True
        await ws.send_json({
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "format": "pcm_s16le",
            "channels": 1,
            "model": runtime.model_cfg.name,
        })
        heard_at = loop.time()
        while True:
            # Since the last audio: neither a pong nor a message without any
            # keeps the only place.
            due = heard_at + cfg.stall_secs if cfg.stall_secs else None
            try:
                if due is not None and loop.time() >= due:
                    raise TimeoutError
                async with asyncio.timeout_at(due):
                    msg = await ws.receive()
            except TimeoutError:
                cut_short = f"no audio or stop for {cfg.stall_secs:g} s"
                break
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                break
            if msg.type == WSMsgType.BINARY:
                if msg.data:
                    heard_at = loop.time()
                # Not a sample more: the session decodes what it has at once.
                source.feed(msg.data[:room])
                room -= len(msg.data)
                if room < 0:
                    cut_short = f"audio passed the {cfg.max_audio_secs:g} s limit"
                    break
            elif msg.type == WSMsgType.TEXT:
                try:
                    control = json.loads(msg.data)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(control, dict):
                    continue
                kind = control.get("type")
                if kind == "stop":
                    break
                if kind == "pause":
                    source.notify_speech_pause()
            elif msg.type == WSMsgType.ERROR:
                log.warning("websocket error: %s", ws.exception())
                break
    except (ConnectionError, RuntimeError):
        pass
    finally:
        source.close()
        audio = source.get_audio_so_far()
        secs = len(audio) / SAMPLE_RATE if audio is not None else 0.0

        text, failed = "", False
        listening = asyncio.create_task(_hear_pongs(ws))
        try:
            if started:
                # stop() joins the worker thread through a final beam-search decode:
                # seconds of CPU, and it must not block the event loop.
                try:
                    text = await loop.run_in_executor(
                        app[EXECUTOR], session.stop, audio,
                    )
                    failed = bool(session.final_latency.get("decode_failed"))
                except Exception as exc:  # noqa: BLE001
                    log.exception("streaming finalization failed")
                    text, failed = session.interim_text, True
                    if not ws.closed:
                        try:
                            await ws.send_json({
                                "type": "error",
                                "error": f"finalization failed: {type(exc).__name__}: {exc}",
                            })
                        except (ConnectionError, RuntimeError):
                            pass
        finally:
            outbox.put_nowait(None)
            await pump_task
            listening.cancel()
            await asyncio.gather(listening, return_exceptions=True)

        if not ws.closed:
            try:
                await ws.send_json({
                    "type": "final",
                    "text": text,
                    "raw": session.raw_final_text or "",
                    "audio_secs": round(secs, 2),
                    "ms": round((time.monotonic() - t0) * 1000),
                    "cut_short": bool(cut_short),
                    **({"why": cut_short} if cut_short else {}),
                    **({"failed": True} if failed else {}),
                })
            except (ConnectionError, RuntimeError):
                pass
        if text:   # after the reply: retention must not add to the user's wait
            kept = _keep(app, audio, text, session.raw_final_text or "", failed, retain)
            if len(app[COMMITS]) > MAX_COMMITS:     # a slow disk: the next dictation waits
                await asyncio.wait([asyncio.wrap_future(kept)])
        log.info("streaming %.1fs audio → %s%s%s", secs, describe_transcript(text),
                 f" (cut short: {cut_short})" if cut_short else "", " (decode failed)" if failed else "")


# ── hands-free conversation ──────────────────────────────────────────────
async def handle_ws_conversation(request: web.Request) -> web.WebSocketResponse:
    """Many turns over one WebSocket; the server hears where each one ends.
    The messages are described in docs/phone.md, what they mean is decided in
    conversation.py: here is only the socket."""
    runtime: ServerRuntime = request.app[RUNTIME]
    ws = web.WebSocketResponse(heartbeat=PING_SECS, max_msg_size=MAX_CONVERSATION_MESSAGE,
                               timeout=2.0)     # a goodbye the client may not answer
    await ws.prepare(request)

    # One at a time, like /ws/transcribe, and beside it.
    sem = request.app[CONVERSATION_SEM]
    if sem.locked():
        await ws.send_json({"type": "error", "code": "busy",
                            "error": "another conversation is active"})
        await ws.close()
        return ws
    async with sem:
        try:
            await _converse(ws, runtime, request.app)
        except ConnectionError:
            pass    # the client is gone
        except Exception:  # noqa: BLE001 — never crash the service
            log.exception("conversation failed")
            if not ws.closed:
                with contextlib.suppress(ConnectionError):
                    await ws.send_json({"type": "error", "code": "failed",
                                        "error": "the conversation failed, connect again"})
    await ws.close()
    return ws


def _keep(app: web.Application, *said) -> Future:
    """Runtime.commit(*said) when its turn comes. Each holds its audio until then."""
    kept = app[COMMIT_EXECUTOR].submit(app[RUNTIME].commit, *said)
    app[COMMITS].add(kept)
    kept.add_done_callback(app[COMMITS].discard)
    return kept


async def _converse(ws: web.WebSocketResponse, runtime: ServerRuntime, app) -> None:
    cfg: ServerConfig = app[CONFIG]
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[dict] = asyncio.Queue()

    def post(fn) -> None:
        with contextlib.suppress(RuntimeError):     # the loop has closed: shutdown
            loop.call_soon_threadsafe(fn)

    def new_session(source, on_interim, on_settled):
        return runtime.new_streaming_session(
            on_interim=on_interim, source=source, on_settled=on_settled,
            pause_backoff_secs=PAUSE_BACKOFF_SECS)[0]

    async def send() -> None:
        while True:
            await ws.send_json(await outbox.get())

    # Read all the time, so that a client that leaves is noticed (and its
    # pongs are) while the decoder is behind.
    inbox: asyncio.Queue = asyncio.Queue()
    unheard = 0

    async def receive() -> None:
        nonlocal unheard
        while (msg := await ws.receive()).type in (WSMsgType.BINARY, WSMsgType.TEXT):
            unheard += len(msg.data) + MESSAGE_BYTES
            inbox.put_nowait(msg)
            if unheard > MAX_UNHEARD_BYTES:
                # Waiting here would also wait with the goodbye of a client that left.
                await ws.send_json({"type": "error", "code": "failed",
                                    "error": "sent much faster than speech, connect again"})
                return

    async def talk() -> None:
        nonlocal unheard
        while outbox.qsize() < MAX_UNREAD_MESSAGES:
            due = conversation.check_in()
            try:
                async with asyncio.timeout(None if due is None else max(due, 0)):
                    msg = await inbox.get()
            except TimeoutError:
                conversation.check()
                continue
            if msg.type == WSMsgType.BINARY:
                for i in range(0, len(msg.data), FEED_BYTES):
                    while conversation.behind:
                        await asyncio.sleep(GONE_CHECK_SECS)
                    conversation.feed(msg.data[i:i + FEED_BYTES])
                    await asyncio.sleep(0)
            else:
                conversation.control(msg.data)
                conversation.check()
            unheard -= len(msg.data) + MESSAGE_BYTES

    retain = runtime.retains    # as it was when this began

    def commit(*turn) -> None:      # on the thread that finishes the turns
        kept = _keep(app, *turn, retain)
        if len(app[COMMITS]) > MAX_COMMITS:
            wait_for_all([kept])

    conversation = Conversation(
        new_session, await loop.run_in_executor(None, runtime.new_vad),
        outbox.put_nowait, post=post, run=app[TURN_EXECUTOR].submit,
        commit=commit, finish_ended=retain,
        voice=runtime.new_turn_voice, language=runtime.model_cfg.language,
        max_secs=cfg.max_audio_secs)
    runtime.new_turn_voice()    # load it now, not at the first word
    outbox.put_nowait({"type": "ready", "sample_rate": SAMPLE_RATE, "format": "pcm_s16le",
                       "channels": 1, "max_audio_secs": cfg.max_audio_secs})
    tasks = [asyncio.create_task(part()) for part in (receive, talk, send)]
    log.info("conversation started")
    try:    # the first to end ends the conversation, whatever the others wait for
        for task in (await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED))[0]:
            task.result()
    finally:
        left = [inbox.get_nowait() for _ in range(inbox.qsize())]
        conversation.close(msg.data for msg in left if msg.type == WSMsgType.TEXT)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        log.info("conversation ended")


# ── text to speech ───────────────────────────────────────────────────────
async def _speak(request: web.Request, fn, *args):
    """`fn(*args, stop)` on the speech thread, `stop` being set once the client
    has left: a call still in the queue is dropped, a running one gives up."""
    stop = threading.Event()
    try:
        return await _while_connected(request, asyncio.get_running_loop().run_in_executor(
            request.app[TTS_EXECUTOR], fn, *args, stop))
    finally:
        stop.set()


async def _stream_speech(request: web.Request, runtime: ServerRuntime, text: str,
                         voice: str, speed: float) -> web.StreamResponse:
    """Raw s16le mono, sent as the engine makes it. A failure before the first
    sound raises, as without streaming; one after it cuts the connection, so
    that half a sentence never passes for a whole one."""
    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue = asyncio.Queue()
    room = threading.Semaphore(TTS_CHUNKS_AHEAD)
    stopped = threading.Event()     # nobody takes chunks any more
    resp: web.StreamResponse | None = None
    sent = 0

    def on_audio(audio, rate: int, name: str) -> None:      # on the engine's thread
        data = audio.astype("<i2").tobytes()
        for i in range(0, max(len(data), 1), TTS_CHUNK_BYTES):
            give_up = time.monotonic() + TTS_STALL_SECS
            while not room.acquire(timeout=GONE_CHECK_SECS):
                check(stopped)
                if time.monotonic() > give_up:
                    raise SynthesisStopped
            loop.call_soon_threadsafe(chunks.put_nowait, (data[i:i + TTS_CHUNK_BYTES], rate, name))

    async def send() -> None:
        nonlocal resp, sent
        while (chunk := await chunks.get()) is not None:
            data, rate, name = chunk
            if resp is None:
                resp = web.StreamResponse(headers={
                    "Content-Type": "application/octet-stream", "X-TTS-Engine": name,
                    "X-TTS-Sample-Rate": str(rate), "Cache-Control": "no-store"})
                await resp.prepare(request)
            if data:
                await taken(resp.write(data))
                sent += len(data)
            room.release()
        await taken(resp.write_eof())

    async def taken(write) -> None:
        try:
            async with asyncio.timeout(TTS_STALL_SECS):
                await write
        except TimeoutError:
            if request.transport is not None:
                request.transport.abort()       # which also stops the engine
            raise SynthesisStopped from None

    sender = asyncio.create_task(send())
    try:
        await _speak(request, runtime.stream_speech, text, voice, speed, on_audio)
        chunks.put_nowait(None)
        await sender
    except Exception as exc:  # noqa: BLE001
        if resp is None:
            raise
        if isinstance(exc, (_ClientGone, ConnectionError, SynthesisStopped)):
            log.info("tts %d chars: the client left or stopped reading, stopped", len(text))
        else:
            log.exception("synthesis failed after %d bytes", sent)
        if request.transport is not None:
            request.transport.abort()
        return resp
    finally:
        stopped.set()
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
    log.info("tts %d chars → %d bytes streamed", len(text), sent)
    return resp


_FILE_LIKE = re.compile(r"[/\\\0]|^~|\.(wav|flac|mp3|ogg|safetensors|pt|ya?ml)$", re.IGNORECASE)


def _names_a_file(voice: str) -> bool:
    """Some engines open the recording that `voice` names (Pocket, Qwen3)."""
    try:
        return bool(_FILE_LIKE.search(voice.strip())) or Path(voice.strip()).is_file()
    except OSError:     # too long for a file name: a description
        return False


async def handle_tts(request: web.Request) -> web.StreamResponse:
    """JSON {text, voice?, speed?} → audio/wav, or with "stream": true raw
    samples as they are made. Closing the request stops it."""
    runtime: ServerRuntime = request.app[RUNTIME]
    cfg: ServerConfig = request.app[CONFIG]

    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return _error(400, "expected a JSON body: {\"text\": \"...\"}")
    if not isinstance(body, dict):
        return _error(400, "expected a JSON object: {\"text\": \"...\"}")

    raw_text = body.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return _error(400, "field 'text' is required and must be a non-empty string")
    text = raw_text.strip()
    raw_voice = body.get("voice")
    if raw_voice is None:
        voice = ""
    elif isinstance(raw_voice, str):
        voice = raw_voice
    else:
        return _error(400, "field 'voice' must be a string")
    # A caller who isn't the owner may not pick from the owner's files.
    if (cfg.shared or cfg.token) and _names_a_file(voice):
        return _error(400, "field 'voice' must be the name of a voice, not a file")
    raw_speed = body.get("speed")
    if raw_speed is None or raw_speed == "":
        speed = 0.0
    elif isinstance(raw_speed, bool):
        return _error(400, "field 'speed' must be a number")
    else:
        try:
            speed = float(raw_speed)
        except (TypeError, ValueError):
            return _error(400, "field 'speed' must be a number")
        if not (0.5 <= speed <= 2.0):
            return _error(400, "field 'speed' must be between 0.5 and 2.0")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        return _error(400, "field 'stream' must be true or false")

    try:
        if stream:
            return await _stream_speech(request, runtime, text, voice, speed)
        wav, rate, name = await _speak(request, runtime.synthesize, text, voice, speed)
    except _ClientGone:
        log.info("tts %d chars: the client left, stopped", len(text))
        return _error(499, "client closed the request")   # nobody reads it
    except TTSUnavailable as exc:
        return _error(503, str(exc))
    except subprocess.TimeoutExpired:
        return _error(504, "speech synthesis timed out")
    except Exception as exc:  # noqa: BLE001
        log.exception("synthesis failed")
        return _error(500, f"synthesis failed: {type(exc).__name__}: {exc}")

    log.info("tts %d chars → %d bytes via %s", len(text), len(wav), name)
    return web.Response(
        body=wav,
        content_type="audio/wav",
        headers={
            "X-TTS-Engine": name,
            "X-TTS-Sample-Rate": str(rate),
            "Cache-Control": "no-store",
        },
    )


# ── plumbing ─────────────────────────────────────────────────────────────
@web.middleware
async def error_middleware(request: web.Request, handler):
    """Every failure path leaves as JSON — a client never parses an HTML error."""
    cfg: ServerConfig = request.app[CONFIG]
    try:
        return await handler(request)
    except web.HTTPException as exc:
        if exc.status == 413:
            return _error(413, f"audio too large (max {cfg.max_bytes} bytes)")
        return _error(exc.status, exc.reason or "request failed")
    except Exception:  # noqa: BLE001
        log.exception("unhandled error")
        return _error(500, "internal error")


@web.middleware
async def guard_middleware(request: web.Request, handler):
    """Refuse browsers and (optionally) unauthenticated callers.

    Loopback is not a security boundary for a WebSocket: any page open in the
    user's browser can connect to ws://127.0.0.1 (WebSockets are not CORS-
    gated) and so can cross-origin POSTs. Browsers always send Origin there;
    server-side proxies (the intended clients) do not. So: an Origin header
    must be explicitly allowlisted. A shared token is required when set.
    """
    cfg: ServerConfig = request.app[CONFIG]
    origin = request.headers.get("Origin")
    if origin and origin not in cfg.allowed_origins:
        log.warning("refused request from origin %s", origin)
        return _error(403, "origin not allowed")
    if cfg.token and request.path != "/health":
        auth = request.headers.get("Authorization", "")
        supplied = auth[7:] if auth.startswith("Bearer ") else request.query.get("token", "")
        if not hmac.compare_digest(supplied.encode(), cfg.token.encode()):
            return _error(401, "missing or invalid token")
    return await handler(request)


def build_app(cfg: ServerConfig | None = None,
              runtime: ServerRuntime | None = None) -> web.Application:
    """The aiohttp application. Pass `runtime` to inject a pre-built or fake one
    (tests do); otherwise it is constructed on startup, which is where the
    multi-second model load belongs."""
    cfg = cfg or ServerConfig()
    app = web.Application(
        middlewares=[error_middleware, guard_middleware], client_max_size=cfg.max_bytes,
    )
    app[CONFIG] = cfg
    # A single worker thread, because there is a single whisper subprocess.
    app[EXECUTOR] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
    # And one for speech, so a long reply being spoken delays no transcription.
    app[TTS_EXECUTOR] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
    # And one for the ends of a conversation's turns: most need no decode, so
    # they should not wait behind a dictation that does.
    app[TURN_EXECUTOR] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")
    # And one for keeping what was said: the next dictation never waits for it.
    app[COMMIT_EXECUTOR] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="commit")
    app[COMMITS] = set()
    app[LOCK] = asyncio.Lock()
    app[QUEUE] = {"transcribe": 0}
    app[STREAM_SEM] = asyncio.Semaphore(1)
    app[CONVERSATION_SEM] = asyncio.Semaphore(1)

    app.router.add_get("/health", handle_health)
    app.router.add_post("/transcribe", handle_transcribe)
    app.router.add_get("/ws/transcribe", handle_ws_transcribe)
    app.router.add_get("/ws/conversation", handle_ws_conversation)
    app.router.add_post("/tts", handle_tts)

    if runtime is not None:
        app[RUNTIME] = runtime

    async def _startup(app: web.Application) -> None:
        if RUNTIME not in app:
            app[RUNTIME] = ServerRuntime(cfg)

    async def _cleanup(app: web.Application) -> None:
        eng = app.get(RUNTIME)
        if eng is not None:
            eng.shutdown()
        app[EXECUTOR].shutdown(wait=False)
        app[COMMIT_EXECUTOR].shutdown(wait=False)
        app[TTS_EXECUTOR].shutdown(wait=False, cancel_futures=True)
        app[TURN_EXECUTOR].shutdown(wait=False, cancel_futures=True)

    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    return app


def run(cfg: ServerConfig | None = None) -> None:
    """Build and serve. Blocks until the process is signalled."""
    cfg = cfg or ServerConfig.from_env()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    from voiceio.safelog import SafeFormatter
    for handler in logging.getLogger().handlers:
        handler.setFormatter(SafeFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    log.info("starting voiceio server on %s:%d", cfg.host, cfg.port)
    web.run_app(build_app(cfg), host=cfg.host, port=cfg.port, print=None,
                access_log=None, shutdown_timeout=5)
