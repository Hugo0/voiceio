"""Tests for the local web review UI (`voiceio.learn.web_review`)."""
from __future__ import annotations

import http.client
import io
import json
import threading
import wave
from pathlib import Path

import pytest

from voiceio import config
from voiceio.learn import store, web_review
from voiceio.learn.store import Clip, Label, Segment


def _write_wav(path: Path, seconds: float = 2.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x01" * int(seconds * sr))
    path.write_bytes(buf.getvalue())


def _setup_corpus(monkeypatch) -> tuple[list[Clip], dict[str, Label]]:
    """Create sandboxed recordings + history + teacher labels."""
    rec = config.RECORDINGS_DIR
    rec.mkdir(parents=True, exist_ok=True)

    _write_wav(rec / "clip1.wav", seconds=6.0)
    _write_wav(rec / "clip2.wav", seconds=4.0)
    _write_wav(store.learn_dir() / "import" / "phone1.wav", seconds=3.0)

    c1 = Clip(
        audio="clip1.wav",
        ts=1000.0,
        duration=6.0,
        raw="we use kalchi daily and voice io works alright",
        final="we use kalchi daily and voice io works alright",
    )
    c2 = Clip(
        audio="clip2.wav",
        ts=1001.0,
        duration=4.0,
        raw="ship the update today",
        final="ship the update today",
    )
    c3 = Clip(
        audio="import/phone1.wav",
        ts=1002.0,
        duration=3.0,
        raw="",
        final="",
        source="phone",
    )

    l1 = store.add_label(
        "clip1.wav",
        [
            Segment(0.0, 3.0, "We use Kalshi daily"),
            Segment(3.0, 6.0, "and voiceio works all right."),
        ],
        "teacher:large-v3-turbo",
        language="en",
    )
    l2 = store.add_label(
        "clip2.wav",
        [Segment(0.0, 4.0, "Ship the update today.")],
        "teacher:large-v3-turbo",
        language="en",
    )
    l3 = store.add_label(
        "import/phone1.wav",
        [Segment(0.0, 3.0, "Testing kalchi on the phone.")],
        "teacher:large-v3-turbo",
        language="en",
    )
    return [c1, c2, c3], {"clip1.wav": l1, "clip2.wav": l2, "import/phone1.wav": l3}


# ── Pure analysis & range unit tests ─────────────────────────────────────


def test_analyze_clip_diffs_timestamps_and_vocab_suggestions():
    idx = web_review._TermIndex(
        terms=["Kalshi", "voiceio", "Parakeet"],
        corrections={"kalchi": "Kalshi"},
    )
    clip = Clip(
        audio="a.wav",
        ts=0.0,
        duration=10.0,
        raw="we use kalchi daily and voice io works all right",
        final="",
    )
    lab = Label(
        audio="a.wav",
        segments=(
            Segment(0.0, 5.0, "We use Kalshi daily"),
            Segment(5.0, 10.0, "and voiceio works alright."),
        ),
        source="teacher:large-v3-turbo",
        ts=0.0,
    )
    detail = web_review.analyze_clip(clip, lab, idx)

    # "alright" vs "all right" is a style-only spelling equivalent, not a dispute.
    disputes = detail["disputes"]
    assert len(disputes) == 2

    d0 = disputes[0]
    assert d0["kind"] == "replace"
    assert d0["teacher"] == "Kalshi"
    assert d0["live"] == "kalchi"
    assert d0["seg_index"] == 0
    assert 0.0 < d0["start"] < d0["end"] < 5.0

    d1 = disputes[1]
    assert d1["kind"] == "replace"
    assert d1["teacher"] == "voiceio"
    assert d1["live"] == "voice io"
    assert d1["seg_index"] == 1
    assert 5.0 <= d1["start"] < d1["end"] <= 10.0

    # Lossless round-trip of segment text from spans.
    for seg in detail["segments"]:
        rebuilt = "".join(
            sp["teacher"] if "id" in sp else sp["text"]
            for sp in seg["spans"]
        )
        assert rebuilt == seg["text"]


def test_analyze_clip_import_has_no_false_disputes_and_flags_near_vocab():
    idx = web_review._TermIndex(
        terms=["Kalshi", "Parakeet"],
        corrections={"kalchi": "Kalshi"},
    )
    clip = Clip(audio="import/note.wav", ts=0.0, duration=4.0, raw="", final="", source="phone")
    lab = Label(
        audio="import/note.wav",
        segments=(Segment(0.0, 4.0, "We check kalchi and parakit today."),),
        source="teacher:x",
        ts=0.0,
    )
    detail = web_review.analyze_clip(clip, lab, idx)
    assert detail["diff_count"] == 0
    assert len(detail["disputes"]) == 2
    assert detail["disputes"][0]["kind"] == "near_vocab"
    assert detail["disputes"][0]["suggestions"][0]["term"] == "Kalshi"
    assert detail["disputes"][1]["kind"] == "near_vocab"
    assert detail["disputes"][1]["suggestions"][0]["term"] == "Parakeet"


def test_parse_range():
    assert web_review._parse_range(None, 100) is None
    assert web_review._parse_range("bytes=0-9", 100) == (0, 9)
    assert web_review._parse_range("bytes=90-", 100) == (90, 99)
    assert web_review._parse_range("bytes=-10", 100) == (90, 99)
    assert web_review._parse_range("bytes=0-500", 100) == (0, 99)
    assert web_review._parse_range("bytes=100-120", 100) == "invalid"
    assert web_review._parse_range("bytes=50-10", 100) == "invalid"
    assert web_review._parse_range("items=0-5", 100) == "invalid"


# ── End-to-end HTTP server tests ─────────────────────────────────────────


@pytest.fixture
def running_server(monkeypatch):
    clips, labels = _setup_corpus(monkeypatch)
    session = web_review.ReviewSession(
        clips=clips,
        labels=labels,
        terms=["Kalshi", "voiceio"],
        corrections={"kalchi": "Kalshi"},
    )
    server, token = web_review.create_server(session, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    _TOKENS[port] = token
    try:
        yield port, token, session
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


_TOKENS: dict[int, str] = {}


def _req(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    auth: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    """GETs carry the session cookie unless auth=False; POSTs set their own token."""
    hdrs = dict(headers or {})
    if auth and method != "POST":
        hdrs.setdefault("Cookie", f"voiceio_review={_TOKENS[port]}")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def test_http_html_bootstrap_and_offline_assets(running_server):
    port, token, _ = running_server
    status, hdrs, body = _req(port, "GET", "/")
    assert status == 200
    assert "text/html" in hdrs["content-type"]
    html = body.decode("utf-8")
    assert token in html
    assert "https://" not in html  # strictly offline, zero external CDN dependencies


def test_http_queue_and_clip_endpoints(running_server):
    port, _, _ = running_server
    status, _, body = _req(port, "GET", "/api/queue?filter=priority")
    assert status == 200
    q = json.loads(body)
    assert q["stats"]["labeled"] == 3
    assert q["stats"]["reviewed"] == 0
    assert [it["audio"] for it in q["items"]] == ["clip1.wav"]

    status, _, body = _req(port, "GET", "/api/queue?filter=all")
    assert status == 200
    assert len(json.loads(body)["items"]) == 3

    status, _, body = _req(port, "GET", "/api/clip?audio=clip1.wav")
    assert status == 200
    clip = json.loads(body)
    assert clip["audio"] == "clip1.wav"
    assert len(clip["segments"]) == 2
    assert len(clip["disputes"]) >= 1

    status, _, _ = _req(port, "GET", "/api/clip?audio=does-not-exist.wav")
    assert status == 404


def test_http_audio_range_and_path_traversal_protection(running_server):
    port, _, _ = running_server

    # Full GET
    status, hdrs, full = _req(port, "GET", "/api/audio/clip1.wav")
    assert status == 200
    assert hdrs["accept-ranges"] == "bytes"
    assert hdrs["content-type"] == "audio/wav"
    assert len(full) > 100

    # Partial Range GET (206)
    status, hdrs, part = _req(port, "GET", "/api/audio/clip1.wav", headers={"Range": "bytes=0-43"})
    assert status == 206
    assert len(part) == 44
    assert part == full[:44]
    assert hdrs["content-range"] == f"bytes 0-43/{len(full)}"

    # HEAD
    status, hdrs, empty = _req(port, "HEAD", "/api/audio/clip1.wav")
    assert status == 200
    assert int(hdrs["content-length"]) == len(full)
    assert empty == b""

    # Invalid Range -> 416
    status, _, _ = _req(port, "GET", "/api/audio/clip1.wav", headers={"Range": "bytes=99999999-"})
    assert status == 416

    # Nested import clip works
    status, _, imp = _req(port, "GET", "/api/audio/import/phone1.wav")
    assert status == 200
    assert len(imp) > 44

    # Path traversal rejected
    for bad in ("/api/audio/../labels.jsonl", "/api/audio/%2e%2e/labels.jsonl", "/api/audio/../../etc/passwd"):
        status, _, _ = _req(port, "GET", bad)
        assert status == 404


def test_http_save_auth_validation_and_persistence(running_server):
    port, token, _ = running_server
    payload = json.dumps({
        "audio": "clip1.wav",
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "We use Kalshi daily"},
            {"start": 3.0, "end": 6.0, "text": "and voiceio works great."},
        ],
    }).encode("utf-8")

    # Missing token -> 403
    status, _, _ = _req(
        port, "POST", "/api/save",
        headers={"Content-Type": "application/json"},
        body=payload,
    )
    assert status == 403

    # Evil Origin -> 403
    status, _, _ = _req(
        port, "POST", "/api/save",
        headers={
            "Content-Type": "application/json",
            "X-Review-Token": token,
            "Origin": "https://evil.example",
        },
        body=payload,
    )
    assert status == 403

    # Empty transcript -> 400
    bad_payload = json.dumps({
        "audio": "clip1.wav",
        "segments": [{"start": 0.0, "end": 3.0, "text": "   "}],
    }).encode("utf-8")
    status, _, _ = _req(
        port, "POST", "/api/save",
        headers={"Content-Type": "application/json", "X-Review-Token": token},
        body=bad_payload,
    )
    assert status == 400

    # Valid save -> 200 + persisted to labels.jsonl with source="human" and language preserved
    status, _, body = _req(
        port, "POST", "/api/save",
        headers={"Content-Type": "application/json", "X-Review-Token": token},
        body=payload,
    )
    assert status == 200
    res = json.loads(body)
    assert res["ok"] is True
    assert res["stats"]["reviewed"] == 1
    assert res["stats"]["session_saved"] == 1

    persisted = store.load_labels()["clip1.wav"]
    assert persisted.reviewed is True
    assert persisted.source == "human"
    assert persisted.language == "en"
    assert persisted.text == "We use Kalshi daily and voiceio works great."
    assert [(s.start, s.end) for s in persisted.segments] == [(0.0, 3.0), (3.0, 6.0)]


def test_http_every_read_needs_the_session_token(running_server):
    port, token, _ = running_server
    for path in ("/", "/api/queue?filter=all", "/api/clip?audio=clip1.wav", "/api/audio/clip1.wav"):
        status, _, body = _req(port, "GET", path, auth=False)
        assert status == 403, path
        assert b"Kalshi" not in body and b"RIFF" not in body
    status, _, _ = _req(port, "HEAD", "/api/audio/clip1.wav", auth=False)
    assert status == 403
    status, _, _ = _req(port, "GET", "/api/queue", auth=False,
                        headers={"Cookie": "voiceio_review=wrong"})
    assert status == 403

    # The printed URL's ?token= opens the page and sets an HttpOnly, SameSite cookie.
    status, hdrs, _ = _req(port, "GET", f"/?token={token}", auth=False)
    assert status == 200
    cookie = hdrs["set-cookie"]
    assert cookie.startswith(f"voiceio_review={token}")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    status, _, _ = _req(port, "GET", "/api/queue", auth=False,
                        headers={"Cookie": f"voiceio_review={token}"})
    assert status == 200


def test_http_save_keeps_segment_text_and_timing(running_server):
    port, token, _ = running_server
    hdrs = {"Content-Type": "application/json", "X-Review-Token": token}
    before = store.load_labels()["clip1.wav"]

    # An emptied box keeps that segment's text, like the terminal reviewer;
    # client-sent times are ignored in favour of the label's own.
    payload = json.dumps({"audio": "clip1.wav", "segments": [
        {"start": 9.0, "end": 99.0, "text": "We use Kalshi daily"},
        {"start": 3.0, "end": 6.0, "text": "   "},
    ]}).encode()
    status, _, _ = _req(port, "POST", "/api/save", headers=hdrs, body=payload)
    assert status == 200
    saved = store.load_labels()["clip1.wav"]
    assert saved.source == "human"
    assert [s.text for s in saved.segments] == ["We use Kalshi daily", before.segments[1].text]
    assert [(s.start, s.end) for s in saved.segments] == [(s.start, s.end) for s in before.segments]

    # A body that is not an object is a 400, not a dropped connection.
    status, _, _ = _req(port, "POST", "/api/save", headers=hdrs, body=b"[]")
    assert status == 400


def test_cli_review_web_flags_parse():
    import argparse

    from voiceio.cli import learn as cli_learn

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    cli_learn.register(sub)
    args = parser.parse_args(["learn", "review", "--web", "--port", "8765", "--no-open", "--test"])
    assert args.web is True
    assert args.port == 8765
    assert args.no_open is True
    assert args.test is True


def test_http_page_has_a_nonce_csp_and_no_referrer(running_server):
    port, _, _ = running_server
    status, hdrs, body = _req(port, "GET", "/")
    assert status == 200
    csp = hdrs["content-security-policy"]
    nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
    assert len(nonce) >= 16
    html = body.decode("utf-8")
    # Every script on the page carries the nonce; nothing else may run.
    assert html.count("<script") == html.count(f'<script nonce="{nonce}">') == 1
    assert "default-src 'none'" in csp and "'unsafe-inline'" not in csp.split("style-src")[0]
    assert "frame-ancestors 'none'" in csp
    assert hdrs["referrer-policy"] == "no-referrer"
    # A new nonce per page load.
    _, hdrs2, _ = _req(port, "GET", "/")
    assert hdrs2["content-security-policy"] != csp
    _, hdrs3, _ = _req(port, "GET", "/api/audio/clip1.wav")
    assert hdrs3["referrer-policy"] == "no-referrer"
