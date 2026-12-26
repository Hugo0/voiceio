"""A server that several people use: a bounded queue, and nothing that one
request said reaching another (VOICE_MAX_QUEUE, VOICE_SHARED)."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakes import FakeDecoder, LevelVad, http_server

pytest.importorskip("aiohttp", reason="server extra not installed")

from aiohttp.test_utils import TestClient  # noqa: E402

from voiceio import config  # noqa: E402
from voiceio.core.engine import Engine  # noqa: E402
from voiceio.server import app as server_app  # noqa: E402
from voiceio.server import runtime as runtime_module  # noqa: E402
from voiceio.server.app import build_app  # noqa: E402
from voiceio.server.config import ServerConfig  # noqa: E402
from voiceio.server.runtime import ServerRuntime  # noqa: E402

SAID = "The Kalshi password is swordfish."


# ── the queue ────────────────────────────────────────────────────────────

class Slow:
    """A runtime whose transcriptions wait for the test."""

    def __init__(self):
        self.go = threading.Event()
        self.started = 0

    def transcribe(self, data):
        self.started += 1
        assert self.go.wait(20)
        return {"text": "Hi.", "raw": "hi", "empty": False, "audio_secs": 1.0}

    def shutdown(self):
        self.go.set()


def _queue(max_queue, requests):
    """Statuses of `requests` sent while one is being decoded, and of one more
    after the queue has drained."""
    slow = Slow()

    async def main():
        client = TestClient(http_server(build_app(ServerConfig(max_queue=max_queue), runtime=slow)))
        await client.start_server()

        async def post():
            async with client.post("/transcribe", data=b"x") as r:
                return r.status, r.headers.get("Retry-After"), await r.json()
        try:
            tasks = [asyncio.create_task(post())]
            while not slow.started:
                await asyncio.sleep(0.01)
            tasks += [asyncio.create_task(post()) for _ in range(requests)]
            if max_queue is not None:   # the refused ones answer at once
                while sum(t.done() for t in tasks) < requests - max_queue:
                    await asyncio.sleep(0.01)
            slow.go.set()
            return await asyncio.gather(*tasks), await post()
        finally:
            await client.close()
    return asyncio.run(asyncio.wait_for(main(), 30))


@pytest.mark.parametrize("max_queue, refused", [(0, 4), (2, 2), (None, 0)])
def test_only_so_many_may_wait(max_queue, refused):
    during, after = _queue(max_queue, 4)
    full = [r for r in during if r[0] == 503]
    assert len(full) == refused and len(during) - refused == sum(r[0] == 200 for r in during)
    assert all(int(retry) >= 1 and body["ok"] is False for _, retry, body in full)
    assert after[0] == 200


def test_a_client_that_leaves_the_queue_gives_up_its_place():
    slow = Slow()

    async def main():
        app = build_app(ServerConfig(max_queue=1), runtime=slow)
        client = TestClient(http_server(app))
        await client.start_server()

        async def post():
            async with client.post("/transcribe", data=b"x") as r:
                return r.status

        async def waiting(n):
            while app[server_app.QUEUE]["transcribe"] != n:
                await asyncio.sleep(0.01)
        try:
            first, leaves = asyncio.create_task(post()), asyncio.create_task(post())
            await waiting(2)
            assert await post() == 503
            leaves.cancel()
            await waiting(1)
            last = asyncio.create_task(post())
            await waiting(2)
            slow.go.set()
            return await first, await last
        finally:
            slow.go.set()
            await client.close()
    assert asyncio.run(asyncio.wait_for(main(), 20)) == (200, 200)
    assert slow.started == 2        # what nobody waits for is not decoded


def test_a_client_gone_just_before_its_turn_is_not_decoded(monkeypatch):
    """It leaves between two looks at its connection, and then the one before
    it is done."""
    monkeypatch.setattr(server_app, "GONE_CHECK_SECS", 5)
    slow = Slow()

    async def main():
        app = build_app(ServerConfig(), runtime=slow)
        client = TestClient(http_server(app))
        await client.start_server()

        async def post():
            async with client.post("/transcribe", data=b"x") as r:
                return r.status
        try:
            first, leaves = asyncio.create_task(post()), asyncio.create_task(post())
            while app[server_app.QUEUE]["transcribe"] != 2:
                await asyncio.sleep(0.01)
            leaves.cancel()
            await asyncio.sleep(0.2)    # the server hears of it, nobody looks yet
            slow.go.set()
            return await first, await post()
        finally:
            slow.go.set()
            await client.close()
    assert asyncio.run(asyncio.wait_for(main(), 20)) == (200, 200)
    assert slow.started == 2


@pytest.mark.parametrize("env, own, used", [
    (None, 0, 0), (None, 5, 5), ("0", 0, 0), ("3", 5, 3)])      # 0: the decoder decides
def test_threads_are_the_desktops_unless_set(env, own, used, monkeypatch):
    if env is not None:
        monkeypatch.setenv("VOICE_THREADS", env)
    cfg = config.Config()
    cfg.model.cpu_threads = own
    monkeypatch.setattr(config, "load", lambda *a, **k: cfg)
    seen = []
    monkeypatch.setattr("voiceio.core.decoders.build_decoder",
                        lambda model, **k: seen.append(model.cpu_threads) or FakeDecoder())
    ServerRuntime(ServerConfig.from_env())
    assert seen == [used]


def test_settings_from_the_environment(monkeypatch):
    assert (ServerConfig.from_env().max_queue, ServerConfig.from_env().shared) == (None, False)
    monkeypatch.setenv("VOICE_MAX_QUEUE", "0")
    monkeypatch.setenv("VOICE_SHARED", "1")
    assert (ServerConfig.from_env().max_queue, ServerConfig.from_env().shared) == (0, True)
    monkeypatch.setenv("VOICE_SHARED", "False")
    assert ServerConfig.from_env().shared is False


# ── nothing survives a request ───────────────────────────────────────────

def _files():
    roots = (config.CONFIG_DIR, config.LOG_DIR, config.RECORDINGS_DIR, config.HISTORY_PATH.parent)
    return {p: p.read_bytes() for root in roots if root.exists()
            for p in root.rglob("*") if p.is_file()}


def _use_every_route(monkeypatch, shared, stats=None):
    """Say SAID over each route in turn, on a server whose owner keeps
    recordings. Returns the bias of every decode, and /health."""
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (config.CONFIG_DIR / "vocabulary.txt").write_text("HyperNEAT\nKalshi\n")
    (config.CONFIG_DIR / "vocab_stats.json").unlink(missing_ok=True)
    if stats:
        (config.CONFIG_DIR / "vocab_stats.json").write_text(json.dumps(stats))
    config.HISTORY_PATH.unlink(missing_ok=True)
    cfg = config.Config()
    cfg.data.retain_audio = True
    monkeypatch.setattr(config, "load", lambda *a, **k: cfg)
    fake = FakeDecoder()
    fake.transcribe.return_value = SAID
    fake.healthy.return_value = True
    monkeypatch.setattr("voiceio.core.decoders.build_decoder", lambda *a, **k: fake)
    monkeypatch.setattr(ServerRuntime, "new_vad", lambda self: LevelVad())
    monkeypatch.setattr(ServerRuntime, "new_turn_voice", lambda self: None)
    monkeypatch.setattr(runtime_module, "decode_audio",
                        lambda data, max_secs=None: np.frombuffer(data, "<i2").astype(np.float32) / 32768)
    committed = []      # commits run beside the reply: wait for them
    commit = ServerRuntime.commit
    monkeypatch.setattr(ServerRuntime, "commit",
                        lambda self, *a: (commit(self, *a), committed.append(a[1])))
    speech = (np.where(np.arange(16000) % 40 < 20, 0.5, -0.5) * 32767).astype("<i2").tobytes()

    async def main():
        app = build_app(ServerConfig(shared=shared, threads="1", device="cpu"))
        client = TestClient(http_server(app))
        await client.start_server()

        async def all_committed(n):
            while len(committed) < n:
                await asyncio.sleep(0.01)
        try:
            before = _files()
            for n in (1, 2):
                async with client.post("/transcribe", data=speech) as r:
                    assert (await r.json())["text"] == SAID
                await all_committed(n)
            async with client.ws_connect("/ws/transcribe") as ws:
                await ws.send_bytes(speech)
                await ws.send_json({"type": "stop"})
                while (await ws.receive_json(timeout=20))["type"] != "final":
                    pass
            await all_committed(3)
            async with client.ws_connect("/ws/conversation") as ws:
                for n in (4, 5):
                    await ws.send_bytes(speech)
                    await ws.send_json({"type": "end_turn"})
                    while (await ws.receive_json(timeout=20))["type"] != "final":
                        pass
                    await all_committed(n)
            health = await (await client.get("/health")).json()
            return before, _files(), health
        finally:
            await client.close()
    before, after, health = asyncio.run(asyncio.wait_for(main(), 60))
    return fake.biases, before, after, health


def test_a_shared_server_keeps_nothing_anyone_said(monkeypatch):
    # The owner has said "Kalshi" on the desktop: nobody else's business either.
    biases, before, after, health = _use_every_route(
        monkeypatch, shared=True, stats={"kalshi": {"hits": 9, "last_seen_ts": time.time()}})
    assert health["shared"] is True and health["max_queue"] is None
    # Every decode is steered as the first one was: by the owner's vocabulary,
    # in the owner's order, and by no text of an earlier request.
    assert len(biases) >= 5 and set(biases) == {biases[0]}
    assert biases[0].prompt is None and biases[0].hotwords.startswith("HyperNEAT, Kalshi")
    assert after == before      # no usage counts, no history, no recording


@pytest.mark.parametrize("usage", [True, False])
def test_the_spelling_of_listed_terms_remembers_no_words_of_a_shared_server(usage):
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (config.CONFIG_DIR / "vocabulary.txt").write_text("Quillhaven\n")
    engine = Engine.from_config(config.Config(), decoder=FakeDecoder(), prefix=False, usage=usage)
    assert "Quillhaven" in engine.pipeline("My swordfish is in Quilhaven.").text
    stage = next(s for s in engine.pipeline.stages if s.name == "vocabulary")
    assert ("swordfish" in repr(vars(stage._built[1]))) is usage


def test_without_it_the_server_learns_as_before(monkeypatch):
    """The same requests do leave traces: the test above can fail."""
    biases, before, after, health = _use_every_route(monkeypatch, shared=False)
    assert health["shared"] is False
    assert biases[0].prompt is None and "swordfish" in biases[-1].prompt
    assert biases[0].hotwords.startswith("HyperNEAT")
    assert biases[-1].hotwords.startswith("Kalshi")     # used, so ranked first
    names = {p.name for p in after} - {p.name for p in before}
    assert {"vocab_stats.json", config.HISTORY_PATH.name} <= names
    assert any(n.endswith(".wav") or n.endswith(".flac") for n in names)


def test_a_text_without_a_full_stop_is_no_example_for_the_next(monkeypatch):
    """Whisper copies the style of its prompt, so one would do for all that follow."""
    monkeypatch.setitem(globals(), "SAID", SAID.rstrip("."))
    biases, _, after, _ = _use_every_route(monkeypatch, shared=False)
    assert {b.prompt for b in biases} == {None}
    assert any(p.name == "vocab_stats.json" for p in after)     # still counted


def test_a_broken_answer_of_the_whisper_worker_is_not_logged(caplog):
    """A line cut short by a crash still holds what was said."""
    from voiceio.core.decoders.base import DecodeError
    from voiceio.core.decoders.faster_whisper import Transcriber

    tr = Transcriber.__new__(Transcriber)
    tr._cfg, tr._lock, tr._closed = config.ModelConfig(name="small"), threading.Lock(), True
    tr._warm, tr._restarts = True, 0
    tr._proc = MagicMock()
    tr._ensure_worker = lambda: None
    tr._ask = lambda *a: '{"text": "' + SAID
    with pytest.raises(DecodeError):
        tr.decode(np.zeros(1600, dtype=np.float32))
    assert "Invalid response" in caplog.text and "swordfish" not in caplog.text


