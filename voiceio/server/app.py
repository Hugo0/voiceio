"""HTTP + WebSocket surface over `ServerRuntime`.

Routes
    GET  /health          → model, device, uptime, TTS engine
    POST /transcribe      → buffered: audio bytes in, transcript JSON out
    WS   /ws/transcribe   → streaming: PCM in, interim transcripts + a final
    POST /tts             → text in, WAV out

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
import json
import logging
import subprocess
import threading
import time
import hmac
from concurrent.futures import ThreadPoolExecutor

from aiohttp import WSMsgType, web

from voiceio.server.config import SAMPLE_RATE, ServerConfig
from voiceio.privacy import describe_transcript
from voiceio.server.runtime import (
    AudioTooLong,
    DecodeError,
    TTSUnavailable,
    ServerRuntime,
)

log = logging.getLogger("voiceio.server")

CONFIG = web.AppKey("config", ServerConfig)
RUNTIME = web.AppKey("runtime", ServerRuntime)
EXECUTOR = web.AppKey("executor", ThreadPoolExecutor)
TTS_EXECUTOR = web.AppKey("tts_executor", ThreadPoolExecutor)
LOCK = web.AppKey("lock", asyncio.Lock)
STREAM_SEM = web.AppKey("stream_sem", asyncio.Semaphore)

GONE_CHECK_SECS = 0.05   # how soon a synthesis notices that its client has left

__all__ = ["build_app", "run"]


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"ok": False, "error": message}, status=status)


# ── health ───────────────────────────────────────────────────────────────
async def handle_health(request: web.Request) -> web.Response:
    runtime: ServerRuntime = request.app[RUNTIME]
    health = runtime.health()
    return web.json_response(health, status=200 if health["ok"] else 503)


# ── buffered transcription ───────────────────────────────────────────────
async def handle_transcribe(request: web.Request) -> web.Response:
    runtime: ServerRuntime = request.app[RUNTIME]
    cfg: ServerConfig = request.app[CONFIG]
    t0 = time.monotonic()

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

    loop = asyncio.get_running_loop()
    try:
        # One utterance at a time: the whisper worker is a single subprocess,
        # and queueing here keeps latency honest instead of thrashing the CPU.
        async with request.app[LOCK]:
            result = await loop.run_in_executor(
                request.app[EXECUTOR], runtime.transcribe, data,
            )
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
         "cut_short":false}
        {"type":"error","error":...}

    The final frame is sent before the socket closes. A stream that sends
    neither audio nor stop for `stall_secs`, or passes `max_audio_secs`, still
    gets a final of the audio it sent, with "cut_short":true and a "why". A
    client that simply disconnects still gets its audio finalized server-side
    (for vocabulary statistics), it just is not around to read the result.
    """
    runtime: ServerRuntime = request.app[RUNTIME]
    cfg: ServerConfig = request.app[CONFIG]

    ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=cfg.max_bytes)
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
    return ws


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
    overrun = False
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
        while True:
            try:
                msg = await ws.receive(timeout=cfg.stall_secs or None)
            except TimeoutError:
                cut_short = f"no audio or stop for {cfg.stall_secs:g} s"
                break
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
                break
            if msg.type == WSMsgType.BINARY:
                total = source.feed(msg.data)
                if total / SAMPLE_RATE > cfg.max_audio_secs:
                    overrun = True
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
        if overrun and audio is not None:   # the last frame may run far past the limit
            audio = audio[:int(cfg.max_audio_secs * SAMPLE_RATE)]
        secs = len(audio) / SAMPLE_RATE if audio is not None else 0.0

        text = ""
        try:
            if started:
                # stop() joins the worker thread through a final beam-search decode:
                # seconds of CPU, and it must not block the event loop.
                try:
                    text = await loop.run_in_executor(
                        app[EXECUTOR], session.stop, audio,
                    )
                except Exception as exc:  # noqa: BLE001
                    log.exception("streaming finalization failed")
                    text = session.interim_text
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
                })
            except (ConnectionError, RuntimeError):
                pass
        if text:   # after the reply: retention must not add to the user's wait
            await loop.run_in_executor(app[EXECUTOR], runtime.commit, audio, text,
                                       session.raw_final_text or "")
        log.info("streaming %.1fs audio → %s%s", secs, describe_transcript(text),
                 f" (cut short: {cut_short})" if cut_short else "")
        if not ws.closed:
            try:
                await ws.close()
            except (ConnectionError, RuntimeError):
                pass


# ── text to speech ───────────────────────────────────────────────────────
class _ClientGone(Exception):
    """The client closed the connection before its answer was ready."""


async def _while_connected(request: web.Request, executor, fn, *args):
    """`fn(*args, stop)` on `executor`, for as long as the client waits for it.

    When the client leaves, a call still in the queue is dropped and a running
    one gets its `stop` set. aiohttp could cancel handlers on a disconnect, but
    only for every route at once, and a stream whose client is gone must still
    be finalized.
    """
    stop = threading.Event()
    work = asyncio.get_running_loop().run_in_executor(executor, fn, *args, stop)
    try:
        while not (await asyncio.wait({work}, timeout=GONE_CHECK_SECS))[0]:
            if request.transport is None or request.transport.is_closing():
                raise _ClientGone
        return work.result()
    finally:   # also when the server shuts down and cancels this handler
        if not work.done():
            stop.set()
            work.cancel()


async def handle_tts(request: web.Request) -> web.Response:
    """JSON {text, voice?, speed?} → audio/wav. Closing the request stops it."""
    runtime: ServerRuntime = request.app[RUNTIME]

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

    try:
        wav, rate, name = await _while_connected(
            request, request.app[TTS_EXECUTOR], runtime.synthesize, text, voice, speed)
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
    app[LOCK] = asyncio.Lock()
    app[STREAM_SEM] = asyncio.Semaphore(1)

    app.router.add_get("/health", handle_health)
    app.router.add_post("/transcribe", handle_transcribe)
    app.router.add_get("/ws/transcribe", handle_ws_transcribe)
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
        app[TTS_EXECUTOR].shutdown(wait=False, cancel_futures=True)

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
