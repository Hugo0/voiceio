"""Speaking must not delay listening, and speech nobody waits for must stop.

The server half runs the real app over a socket with a slow fake engine; the
engine half checks that each engine stops where its library lets it.
"""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio.tts.base import SynthesisStopped

SLOW = 20.0   # far past every deadline below: a pass is never luck
SOON = 5.0


class SlowSpeaker:
    """A server runtime whose speech takes SLOW seconds, in small pieces."""

    def __init__(self):
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.decoded = threading.Event()
        self.shutdown_called = False

    def health(self):
        return {"ok": True}

    def transcribe(self, data):
        self.decoded.set()
        return {"text": "Hi.", "raw": "hi", "empty": False, "audio_secs": 1.0}

    def synthesize(self, text, voice="", speed=0.0, stop=None):
        self.started.append(text)
        end = time.monotonic() + (0 if text.startswith("short") else SLOW)
        while time.monotonic() < end:
            if stop.wait(0.01):
                self.stopped.append(text)
                raise SynthesisStopped
        return b"RIFF", 22050, "fake"

    def shutdown(self):
        self.shutdown_called = True


async def _until(condition, secs=SOON):
    end = time.monotonic() + secs
    while not condition():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


def _serve(coro_fn):
    pytest.importorskip("aiohttp", reason="server extra not installed")
    from aiohttp.test_utils import TestClient, TestServer

    from voiceio.server.app import build_app
    from voiceio.server.config import ServerConfig

    runtime = SlowSpeaker()

    async def main():
        client = TestClient(TestServer(build_app(ServerConfig(), runtime=runtime)))
        await client.start_server()
        try:
            await coro_fn(client, runtime)
        finally:
            await client.close()

    asyncio.run(main())
    return runtime


def _say(client, text):
    async def post():
        async with client.post("/tts", json={"text": text}) as resp:
            return resp.status, await resp.read()
    return asyncio.create_task(post())


async def _leave(request):
    """Close the request's connection, as a client that is interrupted does."""
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)


def test_a_running_synthesis_does_not_delay_a_transcription():
    async def go(client, runtime):
        speech = _say(client, "long")
        await _until(lambda: runtime.started)
        resp = await asyncio.wait_for(client.post("/transcribe", data=b"x" * 10), SOON)
        assert resp.status == 200 and (await resp.json())["text"] == "Hi."
        assert not speech.done() and not runtime.stopped   # it spoke on meanwhile
        await _leave(speech)

    _serve(go)


def test_an_abandoned_request_stops_and_frees_the_worker():
    async def go(client, runtime):
        speech = _say(client, "long")
        await _until(lambda: runtime.started)
        await _leave(speech)
        assert await asyncio.wait_for(_say(client, "short"), SOON) == (200, b"RIFF")
        assert runtime.stopped == ["long"]

    _serve(go)


def test_a_queued_request_whose_client_left_is_never_synthesized():
    async def go(client, runtime):
        first = _say(client, "long")
        await _until(lambda: runtime.started)
        queued = _say(client, "long, abandoned in the queue")
        stays = _say(client, "short, still waited for")
        await asyncio.sleep(0.3)      # both are in the queue by now
        await _leave(queued)
        await asyncio.sleep(0.3)      # and the server has seen one leave
        await _leave(first)
        assert (await asyncio.wait_for(stays, SOON))[0] == 200
        assert runtime.started == ["long", "short, still waited for"]

    _serve(go)


def test_shutting_down_stops_a_running_synthesis():
    async def go():
        from aiohttp import ClientSession, web

        from voiceio.server.app import build_app
        from voiceio.server.config import ServerConfig

        runtime = SlowSpeaker()
        runner = web.AppRunner(build_app(ServerConfig(), runtime=runtime), shutdown_timeout=0.1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        async with ClientSession() as http:
            speech = asyncio.create_task(
                http.post(f"http://127.0.0.1:{port}/tts", json={"text": "long"}))
            await _until(lambda: runtime.started)
            await asyncio.wait_for(runner.cleanup(), SOON)
            await _until(lambda: runtime.stopped)   # else its thread outlives the server
            assert runtime.shutdown_called
            await _leave(speech)

    pytest.importorskip("aiohttp", reason="server extra not installed")
    asyncio.run(go())


# ── the read-aloud key ───────────────────────────────────────────────────

def test_the_read_aloud_key_stops_speech_that_is_still_being_made(monkeypatch):
    """A second press used to start a second reading beside the first."""
    from voiceio import clipboard_read
    from voiceio.app import VoiceIO
    from voiceio.config import Config

    monkeypatch.setattr(clipboard_read, "read_text", lambda: "A long text.")
    made, stopped = threading.Event(), threading.Event()

    def synthesize(text, voice, speed, stop=None):
        made.set()
        if stop.wait(SLOW):
            stopped.set()
            raise SynthesisStopped
        return np.zeros(1, np.int16), 16000

    vio = VoiceIO.__new__(VoiceIO)
    vio.cfg = Config()
    vio._reading = None
    vio._tts_engine = SimpleNamespace(synthesize=synthesize)
    vio._tts_player = MagicMock()
    vio._tts_player.is_playing.return_value = False   # nothing to hear yet

    vio.on_tts_hotkey()
    assert made.wait(SOON)
    vio.on_tts_hotkey()
    assert stopped.wait(SOON)
    vio._tts_player.play.assert_not_called()

    made.clear()
    vio.on_tts_hotkey()               # and the next press reads again
    assert made.wait(SOON)
    vio.on_tts_hotkey()


# ── the engines ──────────────────────────────────────────────────────────

def _set() -> threading.Event:
    stop = threading.Event()
    stop.set()
    return stop


def test_a_press_just_before_the_sound_starts_is_not_lost(monkeypatch):
    """play() begins by clearing the last cancel: a press between the end of
    the synthesis and that point was forgotten, and all of it was read."""
    from voiceio.tts.player import TTSPlayer
    written = []
    stream = MagicMock()
    stream.write.side_effect = lambda part: written.append(len(part))
    monkeypatch.setattr("voiceio.feedback.open_output_stream", lambda samplerate: stream)
    player, stop = TTSPlayer(), threading.Event()
    stop.set()
    player.cancel()
    player.play(np.ones(50_000, dtype=np.int16), 16000, stop)
    assert written == []
    player.play(np.ones(5000, dtype=np.int16), 16000, threading.Event())
    assert sum(written) == 5000


def test_the_daemon_hands_the_player_its_stop(monkeypatch):
    from voiceio import app
    monkeypatch.setattr(app, "tray", MagicMock())
    vio = app.VoiceIO.__new__(app.VoiceIO)
    vio.cfg = SimpleNamespace(tts=SimpleNamespace(voice="", speed=1.0))
    vio._tts_engine, vio._tts_player, vio._reading = MagicMock(), MagicMock(), None
    vio._tts_engine.synthesize.return_value = (np.zeros(10, dtype=np.int16), 16000)
    stop = threading.Event()
    vio._speak("Read this.", stop)
    assert vio._tts_player.play.call_args.args[2] is stop


def test_piper_stops_at_the_next_sentence():
    from voiceio.tts.piper_engine import PiperEngine

    stop, made = threading.Event(), []

    def sentences(text, syn_config):
        for n in range(5):
            made.append(n)
            if n == 1:
                stop.set()
            yield SimpleNamespace(audio_int16_array=np.zeros(10, np.int16))

    engine = PiperEngine()
    engine._voice = SimpleNamespace(synthesize=sentences)
    with patch.dict("sys.modules", {"piper": MagicMock()}), pytest.raises(SynthesisStopped):
        engine.synthesize("Five sentences.", "", 1.0, stop=stop)
    assert made == [0, 1]


def test_supertonic_stops_at_the_next_piece():
    from voiceio.tts.supertonic_engine import SupertonicEngine

    stop, answers = threading.Event(), []

    def generate(text, gen, callback):
        answers.append(callback(np.zeros(1), 0.3))
        stop.set()
        answers.append(callback(np.zeros(1), 0.6))
        return SimpleNamespace(samples=[0.0], sample_rate=44100)

    engine = SupertonicEngine()
    engine._tts = SimpleNamespace(generate=generate)
    with patch.dict("sys.modules", {"sherpa_onnx": MagicMock()}), \
            pytest.raises(SynthesisStopped):
        engine.synthesize("Three pieces.", "", 1.0, stop=stop)
    assert answers == [1, 0]          # sherpa-onnx goes on at 1 and ends at 0


def _pocket(model):
    from voiceio.tts.pocket_engine import PocketTTSEngine

    engine = PocketTTSEngine()
    engine._tts = model
    engine._voice_cache["alba"] = {}
    return engine


def test_pocket_hands_its_library_the_stop_and_lets_it_finish():
    ended = []

    def stream(state, text, copy_state=True, stop=None):
        for _ in range(3):
            if stop.is_set():
                break
            yield np.full(4, 0.5, np.float32)
        ended.append(True)            # its threads are idle again

    engine = _pocket(SimpleNamespace(generate_audio_stream=stream))
    audio, _ = engine.synthesize("Hello.", "", 1.0, stop=threading.Event())
    assert audio.dtype == np.int16 and len(audio) == 12 and ended == [True]

    stop = threading.Event()

    def stopped_midway(state, text, copy_state=True, stop=None):
        for n, piece in enumerate(stream(state, text, copy_state, stop)):
            yield piece
            if n == 0:
                stop.set()

    engine._tts = SimpleNamespace(generate_audio_stream=stopped_midway)
    with pytest.raises(SynthesisStopped):
        engine.synthesize("Hello.", "", 1.0, stop=stop)
    assert ended == [True, True] and not engine._lock.locked()


def test_an_older_pocket_runs_to_its_end():
    """Before 3.2 there is no way to stop it, and leaving early would leave its
    threads working in a model that is not thread-safe."""
    model = SimpleNamespace(
        generate_audio_stream=lambda state, text, copy_state=True: iter(()),
        generate_audio=lambda state, text, copy_state=True: np.full(4, 0.5, np.float32))
    audio, _ = _pocket(model).synthesize("Hello.", "", 1.0, stop=threading.Event())
    assert len(audio) == 4


@pytest.mark.parametrize("name", ["piper", "supertonic", "edge-tts", "espeak", "openai", "pocket",
                                  "qwen3-mlx", "zonos3-mlx"])
def test_no_engine_starts_work_already_stopped(name):
    from voiceio.config import TTSConfig
    from voiceio.tts import chain

    engine = chain._create(name, TTSConfig(engine=name))
    libraries = {m: MagicMock() for m in ("piper", "sherpa_onnx", "edge_tts")}
    with patch.dict("sys.modules", libraries), pytest.raises(SynthesisStopped):
        engine.synthesize("Hello.", "", 1.0, stop=_set())
