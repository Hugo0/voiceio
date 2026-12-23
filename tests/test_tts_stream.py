"""/tts with "stream": true: samples go out as the engine makes them, and stop
when the client leaves. Without it the answer is the WAV it always was."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fakes import http_server

from voiceio.tts.base import SynthesisStopped, check

SOON = 20.0
RATE = 22050


class Sentences:
    """An engine that makes one piece for each sentence, when it may."""

    name = "fake"
    streams = True

    def __init__(self):
        self.may = threading.Semaphore(0)
        self.made: list[str] = []
        self.stopped = threading.Event()
        self.fail_after: int | None = None

    def synthesize(self, text, voice, speed, stop=None, on_audio=None):
        pieces = []
        for n, sentence in enumerate(text.split(". ")):
            while not self.may.acquire(timeout=0.01):
                if stop is not None and stop.is_set():
                    self.stopped.set()
                check(stop)
            if n == self.fail_after:
                raise RuntimeError(f"no voice for {sentence}")
            self.made.append(sentence)
            piece = np.full(1000, n + 1, dtype=np.int16)
            if on_audio is None:
                pieces.append(piece)
            else:
                on_audio(piece, RATE)
        return np.concatenate(pieces) if pieces else np.zeros(0, np.int16), RATE


class Whole:
    """An engine that makes everything in one piece and knows no on_audio."""

    name = "whole"

    def __init__(self):
        self.asked: list[str] = []

    def synthesize(self, text, voice, speed, stop=None):
        self.asked.append(text)
        return np.arange(100_000, dtype=np.int16), RATE


class Voices(Whole):
    def __init__(self):
        super().__init__()
        self.voices: list[str] = []

    def synthesize(self, text, voice, speed, stop=None):
        self.voices.append(voice)
        return super().synthesize(text, voice, speed, stop)


def serve(coro_fn, engine, **settings):
    pytest.importorskip("aiohttp", reason="server extra not installed")
    from aiohttp.test_utils import TestClient

    from voiceio.server.app import build_app
    from voiceio.server.config import ServerConfig
    from voiceio.server.runtime import ServerRuntime

    runtime = ServerRuntime.__new__(ServerRuntime)      # no model load
    runtime.cfg = ServerConfig(**settings)
    runtime._tts, runtime._tts_probed = engine, True
    runtime.shutdown = lambda: None

    async def main():
        client = TestClient(http_server(build_app(runtime.cfg, runtime=runtime)))
        await client.start_server()
        try:
            return await asyncio.wait_for(coro_fn(client), SOON)
        finally:
            await client.close()
    return asyncio.run(main())


def test_the_first_sentence_arrives_before_the_second_is_made():
    engine = Sentences()

    async def go(client):
        engine.may.release()
        async with client.post("/tts", json={"text": "One. Two. Three", "stream": True}) as r:
            first = await r.content.readexactly(2000)
            made = list(engine.made)
            engine.may.release(2)
            return r.status, r.headers, made, first + await r.read()

    status, headers, made, data = serve(go, engine)
    assert status == 200 and made == ["One"]
    assert headers["x-tts-sample-rate"] == str(RATE) and headers["x-tts-engine"] == "fake"
    samples = np.frombuffer(data, "<i2")
    assert samples.tolist() == [1] * 1000 + [2] * 1000 + [3] * 1000


def test_an_engine_that_makes_one_piece_gets_a_sentence_at_a_time():
    engine = Whole()

    async def go(client):
        text = "Dr. Smith is here. Shall I open the door?\nYes."
        async with client.post("/tts", json={"text": text, "stream": True}) as r:
            return r.headers["X-TTS-Sample-Rate"], await r.read()

    rate, data = serve(go, engine)
    assert engine.asked == ["Dr. Smith is here.", "Shall I open the door?", "Yes."]
    assert rate == str(RATE)
    assert np.array_equal(np.frombuffer(data, "<i2"), np.tile(np.arange(100_000, dtype="<i2"), 3))


@pytest.mark.parametrize("extra", [{}, {"stream": False}])
def test_without_the_flag_it_is_the_same_wav(extra):
    from voiceio.server.runtime import wav_bytes
    engine = Sentences()
    engine.may.release(2)

    async def go(client):
        async with client.post("/tts", json={"text": "One. Two", **extra}) as r:
            return r.content_type, r.headers["Content-Length"], await r.read()

    kind, length, data = serve(go, engine)
    want = wav_bytes(np.repeat(np.array([1, 2], np.int16), 1000), RATE)
    assert (kind, int(length), data) == ("audio/wav", len(want), want)


def test_a_client_that_leaves_stops_the_engine():
    engine = Sentences()
    engine.may.release()

    async def go(client):
        r = await client.post("/tts", json={"text": "One. Two. Three", "stream": True})
        await r.content.readexactly(2000)
        r.close()
        assert await asyncio.to_thread(engine.stopped.wait, SOON)
        engine.may.release()
        async with client.post("/tts", json={"text": "Next", "stream": True}) as r:
            return await r.read()       # and the engine is free again

    assert len(serve(go, engine)) == 2000
    assert engine.made == ["One", "Next"]


def test_a_failure_before_the_first_sound_is_an_answer():
    engine = Sentences()
    engine.fail_after = 0
    engine.may.release()

    async def go(client):
        async with client.post("/tts", json={"text": "One", "stream": True}) as r:
            return r.status, await r.json()

    status, body = serve(go, engine)
    assert status == 500 and body["ok"] is False


def test_a_failure_later_never_looks_like_the_end(caplog):
    from aiohttp import ClientError
    engine = Sentences()
    engine.fail_after = 1
    engine.may.release()

    async def go(client):
        async with client.post("/tts", json={"text": "One. Two", "stream": True}) as r:
            await r.content.readexactly(2000)
            engine.may.release()
            with pytest.raises(ClientError):
                await r.read()
    serve(go, engine)


def test_a_client_that_reads_nothing_holds_no_more_than_the_limit(monkeypatch):
    """The engine waits when too much is unread, then gives up on the client."""
    from voiceio.server import app
    monkeypatch.setattr(app, "TTS_CHUNKS_AHEAD", 4)
    monkeypatch.setattr(app, "TTS_STALL_SECS", 0.3)
    made = []

    class Endless:
        name, streams = "endless", True

        def synthesize(self, text, voice, speed, stop=None, on_audio=None):
            while True:
                check(stop)
                on_audio(np.zeros(app.TTS_CHUNK_BYTES // 2, np.int16), RATE)
                made.append(1)

    async def go(client):
        r = await client.post("/tts", json={"text": "Hi.", "stream": True})
        seen = -1
        while seen != len(made):        # until nothing more is made
            seen = len(made)
            await asyncio.sleep(0.6)
        r.close()
    serve(go, Endless())
    assert len(made) * app.TTS_CHUNK_BYTES < 64 * 1024 * 1024    # sockets hold a few MB


@pytest.mark.parametrize("stuck", ["write", "write_eof"])
def test_a_client_that_stops_reading_the_end_is_given_up(stuck, monkeypatch):
    """All of it is made and in the queue: the engine no longer watches."""
    pytest.importorskip("aiohttp", reason="server extra not installed")
    from aiohttp import ClientError, web

    from voiceio.server import app
    monkeypatch.setattr(app, "TTS_STALL_SECS", 0.2)
    real, calls = web.StreamResponse.write, []

    async def write(self, data):
        calls.append(data)
        if len(calls) == 2:     # the socket is full, and stays so
            await asyncio.Event().wait()
        await real(self, data)

    async def write_eof(self, data=b""):
        await asyncio.Event().wait()

    async def go(client):
        with monkeypatch.context() as m:
            m.setattr(web.StreamResponse, stuck, {"write": write, "write_eof": write_eof}[stuck])
            r = await client.post("/tts", json={"text": "One. Two. Three", "stream": True})
            with pytest.raises(ClientError):
                await r.read()
        async with client.post("/tts", json={"text": "Next", "stream": True}) as r:
            return await r.read()       # and the engine is free again
    engine = Sentences()
    engine.may.release(4)
    assert len(serve(go, engine)) == 2000


def test_the_flag_must_be_a_boolean():
    async def go(client):
        async with client.post("/tts", json={"text": "Hi.", "stream": "yes"}) as r:
            return r.status
    assert serve(go, Whole()) == 400


# ── engines ──────────────────────────────────────────────────────────────

def test_piper_hands_over_each_sentence():
    from voiceio.tts.piper_engine import PiperEngine
    heard = []

    def sentences(text, syn_config):
        for n in range(3):
            assert len(heard) == n      # the one before is out already
            yield SimpleNamespace(audio_int16_array=np.full(10, n, np.int16))

    engine = PiperEngine()
    engine._voice, engine._sample_rate = SimpleNamespace(synthesize=sentences), RATE
    with patch.dict("sys.modules", {"piper": MagicMock()}):
        rest, rate = engine.synthesize("Three.", "", 1.0,
                                       on_audio=lambda a, r: heard.append((a[0], r)))
        assert heard == [(0, RATE), (1, RATE), (2, RATE)] and len(rest) == 0
        heard.clear()

        def whole(text, syn_config):
            yield from (SimpleNamespace(audio_int16_array=np.full(10, n, np.int16))
                        for n in range(3))
        engine._voice.synthesize = whole
        assert len(engine.synthesize("Three.", "", 1.0)[0]) == 30 and not heard


def test_pocket_hands_over_each_frame_and_waits_for_its_library():
    from voiceio.tts.pocket_engine import PocketTTSEngine
    ended = []

    def stream(state, text, copy_state=True, stop=None):
        for _ in range(3):
            if stop.is_set():
                break
            yield np.full(4, 0.5, np.float32)
        ended.append(True)

    engine = PocketTTSEngine()
    engine._tts = SimpleNamespace(generate_audio_stream=stream)
    engine._voice_cache["alba"] = {}
    heard = []
    rest, _ = engine.synthesize("Hi.", "", 1.0, stop=threading.Event(),
                                on_audio=lambda a, r: heard.append(len(a)))
    assert heard == [4, 4, 4] and len(rest) == 0

    def gone(audio, rate):
        raise SynthesisStopped
    with pytest.raises(SynthesisStopped):
        engine.synthesize("Hi.", "", 1.0, stop=threading.Event(), on_audio=gone)
    assert ended == [True, True] and not engine._lock.locked()


@pytest.mark.parametrize("settings", [{"shared": True}, {"token": "s3cret"}])
@pytest.mark.parametrize("stream", [False, True])
def test_a_caller_may_not_name_a_file_as_the_voice(settings, stream, tmp_path, monkeypatch):
    """Pocket and Qwen3 would open it and speak in the voice of the recording."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plain").write_bytes(b"")
    files = ["/home/me/me.wav", "~/me", "../me", "me.WAV ", "C:\\me", "me.safetensors", "plain",
             "hf://someone/voices/me"]
    engine = Voices()

    async def go(client):
        async def ask(**voice):
            body = {"text": "Hi.", "stream": stream, **voice}
            async with client.post("/tts", json=body, headers={"Authorization": "Bearer s3cret"}) as r:
                await r.read()
                return r.status
        return [await ask(voice=v) for v in files], await ask(voice="alba"), await ask(
            voice="A calm British woman in her forties. " * 20), await ask()

    refused, name, description, default = serve(go, engine, tts_voice="/home/me/me.wav", **settings)
    assert refused == [400] * len(files) and (name, description, default) == (200, 200, 200)
    assert [v[:6] for v in engine.voices] == ["alba", "A calm", "/home/"]    # the owner's may


def test_on_your_own_machine_a_voice_may_be_a_file():
    engine = Voices()

    async def go(client):
        async with client.post("/tts", json={"text": "Hi.", "voice": "/home/me/me.wav"}) as r:
            return r.status
    assert serve(go, engine) == 200 and engine.voices == ["/home/me/me.wav"]
