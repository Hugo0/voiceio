"""/ws/conversation over a real socket: the real runtime and streaming session
with a scripted decoder."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakes import FakeDecoder, LevelVad, http_server

pytest.importorskip("aiohttp", reason="server extra not installed")

from aiohttp import WSMsgType, WSServerHandshakeError  # noqa: E402
from aiohttp.test_utils import TestClient  # noqa: E402

from voiceio.core.decoders.base import DecodeError  # noqa: E402
from voiceio.server import app as server_app  # noqa: E402
from voiceio.server import conversation  # noqa: E402
from voiceio.server.config import ServerConfig  # noqa: E402
from voiceio.server.runtime import ServerRuntime  # noqa: E402

SOON = 20.0
SECRET = "Lights off in the kitchen."


def pcm(secs, level=0.5):
    n = int(16000 * secs)
    tone = np.where(np.arange(n) % 40 < 20, level, -level)
    return (tone * 32767).astype("<i2").tobytes()


SPEECH, SILENCE = pcm(1.0), pcm(0.45, 0)


@pytest.fixture
def decoder(monkeypatch):
    fake = FakeDecoder()
    fake.transcribe.return_value = SECRET
    fake.healthy.return_value = True
    monkeypatch.setattr("voiceio.core.decoders.build_decoder", lambda *a, **k: fake)
    monkeypatch.setattr(ServerRuntime, "new_vad", lambda self: LevelVad())
    monkeypatch.setattr(ServerRuntime, "new_turn_voice", lambda self: None)
    return fake


def serve(coro_fn, **cfg):
    async def main():
        cfg_ = ServerConfig(threads="1", device="cpu", **cfg)
        client = TestClient(http_server(server_app.build_app(cfg_)))
        await client.start_server()
        try:
            return await asyncio.wait_for(coro_fn(client), 60)
        finally:
            await client.close()
    return asyncio.run(main())


async def until(ws, kind):
    """Messages up to and including the first of that kind."""
    got = []
    while not got or got[-1]["type"] != kind:
        got.append(await ws.receive_json(timeout=SOON))
    return got


async def turn(ws):
    await ws.send_bytes(SPEECH + SILENCE)
    got = await until(ws, "maybe_end")
    await ws.send_bytes(pcm(0.2, 0))
    return got + await until(ws, "final")


def test_two_turns_over_one_socket(decoder, caplog):
    async def go(client):
        async with client.ws_connect("/ws/conversation") as ws:
            ready = await ws.receive_json(timeout=SOON)
            return ready, await turn(ws), await turn(ws)

    with caplog.at_level(logging.DEBUG):
        ready, first, second = serve(go)
    assert ready == {"type": "ready", "sample_rate": 16000, "format": "pcm_s16le",
                     "channels": 1, "max_audio_secs": 120.0}
    for n, got in enumerate((first, second), 1):
        assert [m["type"] for m in got] == [
            "speech_start", "partial", "maybe_end", "end_of_turn", "final"]
        assert {m["turn"] for m in got} == {n}
        assert got[-1]["text"] == SECRET
    assert "kitchen" not in caplog.text and "5 words" in caplog.text


def test_a_second_conversation_is_busy_and_dictation_is_not(decoder):
    async def go(client):
        async with client.ws_connect("/ws/conversation") as ws:
            await ws.receive_json(timeout=SOON)
            async with client.ws_connect("/ws/conversation") as other:
                busy = await other.receive_json(timeout=SOON)
                assert (await other.receive(timeout=SOON)).type == WSMsgType.CLOSE
            async with client.ws_connect("/ws/transcribe") as dictation:
                await dictation.receive_json(timeout=SOON)
                await dictation.send_bytes(SPEECH)
                await dictation.send_json({"type": "stop"})
                assert (await until(dictation, "final"))[-1]["text"] == SECRET
            assert (await turn(ws))[-1]["text"] == SECRET
        async with client.ws_connect("/ws/conversation") as ws:    # free again
            assert (await ws.receive_json(timeout=SOON))["type"] == "ready"
        return busy

    busy = serve(go)
    assert (busy["type"], busy["code"]) == ("error", "busy")


def test_the_place_of_a_client_that_is_gone_is_freed(decoder, monkeypatch):
    """A phone out of reach closes nothing: it just stops answering pings."""
    assert server_app.PING_SECS * 1.5 <= 10
    monkeypatch.setattr(server_app, "PING_SECS", 0.2)

    async def go(client):
        gone = await client.ws_connect("/ws/conversation", autoping=False)
        await gone.receive_json(timeout=SOON)
        await gone.send_bytes(SPEECH)
        for _ in range(200):
            async with client.ws_connect("/ws/conversation") as ws:
                first = await ws.receive_json(timeout=SOON)
            if first["type"] == "ready":
                return True
            await asyncio.sleep(0.05)
    assert serve(go)


def test_a_stalled_turn_is_dropped_and_the_socket_lives_on(decoder, monkeypatch):
    monkeypatch.setattr(conversation, "NO_AUDIO_SECS", 0.3)

    async def go(client):
        async with client.ws_connect("/ws/conversation") as ws:
            await ws.send_bytes(SPEECH)
            assert (await until(ws, "dropped"))[-1] == {"type": "dropped", "turn": 1}
            monkeypatch.setattr(conversation, "NO_AUDIO_SECS", 60.0)
            return await turn(ws)
    final = serve(go)[-1]
    assert (final["turn"], final["text"]) == (2, SECRET)


def test_pongs_do_not_keep_a_stalled_turn_alive(decoder, monkeypatch):
    monkeypatch.setattr(conversation, "NO_AUDIO_SECS", 0.5)
    monkeypatch.setattr(server_app, "PING_SECS", 0.1)

    async def go(client):
        async with client.ws_connect("/ws/conversation") as ws:
            await ws.send_bytes(SPEECH)
            return (await until(ws, "dropped"))[-1]
    assert serve(go) == {"type": "dropped", "turn": 1}


def test_pongs_do_not_keep_a_stalled_dictation_alive(decoder):
    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(SPEECH)

            async def pongs():
                while True:
                    await ws.pong()
                    await asyncio.sleep(0.05)
            task = asyncio.create_task(pongs())
            try:
                return (await until(ws, "final"))[-1]
            finally:
                task.cancel()
    assert serve(go, stall_secs=0.4)["cut_short"] is True


@pytest.mark.parametrize("fails", [True, False])
def test_a_dictation_says_that_its_decode_failed(decoder, fails):
    decoder.transcribe.side_effect = DecodeError("timeout") if fails else None

    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(SPEECH)
            await ws.send_json({"type": "stop"})
            return (await until(ws, "final"))[-1]
    final = serve(go)
    assert final["text"] == ("" if fails else SECRET) and final["cut_short"] is False
    assert final.get("failed", False) is fails


def test_a_client_that_leaves_a_slow_decoder_frees_the_place(decoder):
    """More turns than may be unfinished, then goodbye: nobody waits for them."""
    decoding, go_on = threading.Event(), threading.Event()

    def slow(audio, **_):
        decoding.set()
        assert go_on.wait(60)
        return SECRET
    decoder.transcribe.side_effect = slow

    async def go(client):
        try:
            async with client.ws_connect("/ws/conversation") as ws:
                for _ in range(6):
                    await ws.send_bytes(pcm(0.5))
                    await ws.send_json({"type": "end_turn"})
                for _ in range(4):
                    await until(ws, "end_of_turn")
                assert decoding.is_set()
            while True:
                async with client.ws_connect("/ws/conversation") as ws:
                    if (await ws.receive_json(timeout=SOON))["type"] == "ready":
                        return not go_on.is_set()
                await asyncio.sleep(0.05)
        finally:
            go_on.set()
    assert serve(go)


def test_a_client_far_ahead_of_the_decoder_is_told_and_frees_the_place(decoder, monkeypatch):
    monkeypatch.setattr(server_app, "MAX_UNHEARD_BYTES", 200_000)
    go_on = threading.Event()
    decoder.transcribe.side_effect = lambda audio, **_: go_on.wait(60) and SECRET

    async def go(client):
        try:
            async with client.ws_connect("/ws/conversation") as ws:
                for _ in range(6):
                    await ws.send_bytes(pcm(0.5))
                    await ws.send_json({"type": "end_turn"})
                for _ in range(12):     # nothing more is heard now
                    await ws.send_bytes(pcm(1.0))
                assert (await until(ws, "error"))[-1]["code"] == "failed"
            while True:
                async with client.ws_connect("/ws/conversation") as ws:
                    if (await ws.receive_json(timeout=SOON))["type"] == "ready":
                        return not go_on.is_set()
                await asyncio.sleep(0.05)
        finally:
            go_on.set()
    assert serve(go)


def test_origin_and_token_are_checked(decoder):
    async def go(client):
        async def status(path="/ws/conversation", **headers):
            try:
                async with client.ws_connect(path, headers=headers):
                    return 101
            except WSServerHandshakeError as e:
                return e.status
        return [await status(), await status(Authorization="Bearer s3cret"),
                await status("/ws/conversation?token=s3cret"),
                await status(Authorization="Bearer s3cret", Origin="https://evil.example")]
    assert serve(go, token="s3cret") == [401, 101, 101, 403]


def test_without_a_token_a_web_page_is_refused_all_the_same(decoder):
    """Any page open in a browser on this machine could connect."""
    async def go(client):
        async def status(**headers):
            try:
                async with client.ws_connect("/ws/conversation", headers=headers):
                    return 101
            except WSServerHandshakeError as e:
                return e.status
        return [await status(Origin=origin) for origin in
                ("https://evil.example", "null", "http://localhost:3000", "https://mine.example")]
    assert serve(go, allowed_origins=("https://mine.example",)) == [403, 403, 403, 101]


def test_a_message_that_is_too_large_ends_the_conversation(decoder):
    async def go(client):
        async with client.ws_connect("/ws/conversation") as ws:
            await ws.receive_json(timeout=SOON)
            try:
                await ws.send_bytes(b"\0" * (server_app.MAX_CONVERSATION_MESSAGE + 2))
            except ConnectionError:     # hung up on while still sending (seen on a Mac)
                return WSMsgType.CLOSE, 1009
            msg = await ws.receive(timeout=SOON)
            return msg.type, msg.data
    assert serve(go) == (WSMsgType.CLOSE, 1009)


def test_a_failure_is_told_and_frees_the_place(decoder, monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError(SECRET)

    async def go(client):
        with monkeypatch.context() as m:
            m.setattr(ServerRuntime, "new_streaming_session", broken)
            async with client.ws_connect("/ws/conversation") as ws:
                await ws.send_bytes(SPEECH)
                error = (await until(ws, "error"))[-1]
        async with client.ws_connect("/ws/conversation") as ws:
            return error, await turn(ws)

    error, got = serve(go)
    assert error["code"] == "failed" and SECRET not in json.dumps(error)
    assert got[-1]["text"] == SECRET


# ── reading 4 of 26 December 2026 ────────────────────────────────────────

def test_a_slow_final_reaches_a_phone_that_answers_pings(decoder, monkeypatch):
    """aiohttp hears a pong only while somebody receives."""
    monkeypatch.setattr(server_app, "STREAM_PING_SECS", 0.2)

    def slow(audio, *, final=False, context=""):
        if final:
            time.sleep(1.0)
        return SECRET
    decoder.transcribe.side_effect = slow

    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(SPEECH)
            await ws.send_json({"type": "stop"})
            return (await until(ws, "final"))[-1]
    assert serve(go)["text"] == SECRET


@pytest.mark.parametrize("empty", [b"", '{"type":"pause"}'])
def test_messages_without_audio_do_not_keep_a_stalled_dictation_alive(decoder, empty):
    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(SPEECH)

            async def chatter():
                while True:
                    await (ws.send_bytes(empty) if isinstance(empty, bytes) else ws.send_str(empty))
                    await asyncio.sleep(0.02)
            task = asyncio.create_task(chatter())
            try:
                return (await until(ws, "final"))[-1]
            finally:
                task.cancel()
    final = serve(go, stall_secs=0.4)
    assert final["cut_short"] is True and "no audio" in final["why"]


def test_nothing_past_the_limit_reaches_the_decoder(decoder):
    heard = []

    def note(audio, *, final=False, context=""):
        heard.append(len(audio))
        return SECRET
    decoder.transcribe.side_effect = note

    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(SPEECH[:1001])      # half a sample, too
            await ws.send_bytes(SPEECH[1001:] + SILENCE + SILENCE + SPEECH + SILENCE + SILENCE)
            return (await until(ws, "final"))[-1]
    final = serve(go, max_audio_secs=1.2)
    assert final["cut_short"] is True and final["audio_secs"] == 1.2
    assert max(heard) <= 1.2 * 16000


@pytest.mark.parametrize("fails", [True, False])
def test_the_next_dictation_does_not_wait_until_the_last_is_kept(decoder, monkeypatch, fails):
    go_on, kept = threading.Event(), []

    def commit(self, audio, text, raw, failed=False, retain=True):
        go_on.wait(SOON)
        kept.append((text, failed))
    monkeypatch.setattr(ServerRuntime, "commit", commit)
    if fails:
        monkeypatch.setattr("voiceio.streaming.StreamingSession.stop", MagicMock(side_effect=RuntimeError))
        monkeypatch.setattr("voiceio.streaming.StreamingSession.interim_text", "Lights", raising=False)

    async def go(client):
        for _ in range(2):
            async with client.ws_connect("/ws/transcribe") as ws:
                assert (await ws.receive_json(timeout=SOON))["type"] == "ready"
                await ws.send_bytes(SPEECH)
                await ws.send_json({"type": "stop"})
                await until(ws, "final")
        go_on.set()
        while len(kept) < 2:
            await asyncio.sleep(0.01)
    serve(go)
    assert kept == [("Lights", True)] * 2 if fails else [(SECRET, False)] * 2


def test_a_disk_that_keeps_up_with_nothing_does_not_fill_the_memory(decoder, monkeypatch):
    go_on = threading.Event()
    monkeypatch.setattr(server_app, "MAX_COMMITS", 0)
    monkeypatch.setattr(ServerRuntime, "commit", lambda self, *said: go_on.wait(SOON))

    async def one(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            first = await ws.receive_json(timeout=SOON)
            if first["type"] == "ready":
                await ws.send_bytes(SPEECH)
                await ws.send_json({"type": "stop"})
                await until(ws, "final")
            return first["type"]

    async def go(client):
        holds = asyncio.create_task(one(client))
        while not client.server.app[server_app.COMMITS]:
            await asyncio.sleep(0.01)
        assert await one(client) == "error"     # busy: not one more in memory
        go_on.set()
        assert await holds == "ready"
        while client.server.app[server_app.COMMITS]:
            await asyncio.sleep(0.01)
        assert await one(client) == "ready"
    serve(go)


@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
def test_what_is_kept_was_allowed_when_it_was_said(decoder, monkeypatch, before, after):
    """Another request reads the changed settings while this one is spoken."""
    now, said = [before], []
    monkeypatch.setattr(ServerRuntime, "retains", property(lambda self: now[0]))
    monkeypatch.setattr(ServerRuntime, "commit", lambda self, *args: said.append(args[-1]))

    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            assert (await ws.receive_json(timeout=SOON))["type"] == "ready"
            now[0] = after
            await ws.send_bytes(SPEECH)
            await ws.send_json({"type": "stop"})
            await until(ws, "final")
        now[0] = before
        async with client.ws_connect("/ws/conversation") as ws:
            assert (await ws.receive_json(timeout=SOON))["type"] == "ready"
            now[0] = after
            await turn(ws)
        while len(said) < 2:
            await asyncio.sleep(0.01)
    serve(go)
    assert said == [before, before]


def test_audio_of_exactly_the_limit_is_not_cut_short(decoder):
    async def go(client):
        async with client.ws_connect("/ws/transcribe") as ws:
            await ws.send_bytes(pcm(1.1)[:16016 * 2])
            await ws.send_json({"type": "stop"})
            return (await until(ws, "final"))[-1]
    assert serve(go, max_audio_secs=1.001)["cut_short"] is False


def test_a_slow_health_check_holds_up_nobody(decoder, monkeypatch):
    asked, answer = threading.Event(), threading.Event()
    monkeypatch.setattr(ServerRuntime, "health", lambda self: asked.set() or answer.wait(SOON) and {"ok": True})

    async def go(client):
        health = asyncio.create_task(client.get("/health"))
        while not asked.is_set():
            await asyncio.sleep(0.01)
        async with client.ws_connect("/ws/transcribe") as ws:
            assert (await ws.receive_json(timeout=SOON))["type"] == "ready"
        answer.set()
        assert (await health).status == 200
    serve(go)
