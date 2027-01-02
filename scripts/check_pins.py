#!/usr/bin/env python3
"""Is every model file voiceio downloads still there, and as pinned?

Models come file by file from a pinned Hugging Face revision, or else from a
sherpa-onnx release archive, which upstream sometimes replaces under the same
name. With one source gone setup still works; with both it does not, so
.github/workflows/model-pins.yml runs this every day. It compares the pins with
the digests both sites publish and downloads only the few small files that have
none. A new digest is never trusted by itself: look at what changed upstream,
then pin it by hand.

It also looks up the cloud models setup picks for an API key: a provider that
withdraws one turns the correction off without a word.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voiceio import llm_api  # noqa: E402
from voiceio.core.decoders import catalog  # noqa: E402
from voiceio.tts import supertonic_engine  # noqa: E402


WAITS = (10, 30, 60)   # seconds before each new try at a busy server


def _get(url: str, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "voiceio", **(headers or {})})
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as e:
            # Any other answer is about the file, not about the server's day.
            busy = not isinstance(e, urllib.error.HTTPError) or e.code == 429 or e.code >= 500
            if wait is None or not busy:
                raise
            print(f"   {url}: {e}; again in {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def pinned() -> list[tuple[str, str, tuple[str, ...]]]:
    """(name, url, known digests) of every archive voiceio downloads itself."""
    found = [(m.name, m.url, m.sha256s) for m in catalog.CATALOG if m.url]
    found.append((supertonic_engine.MODEL, supertonic_engine._URL,
                  catalog.pins(supertonic_engine._SHA256)))
    return found


def published(url: str) -> str:
    """The sha256 GitHub lists for a release asset, "" when it has none."""
    # https://github.com/<owner>/<repo>/releases/download/<tag>/<file>
    owner, repo, _, _, tag, file = url.removeprefix("https://github.com/").split("/")
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    assets = json.loads(_get(f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}",
                             headers))["assets"]
    for a in assets:
        if a["name"] == file:
            return (a.get("digest") or "").removeprefix("sha256:")
    raise LookupError(f"{file} is no longer in {owner}/{repo} {tag}")


def hubs() -> list[tuple[str, catalog.HubFiles]]:
    """(name, files) of every model voiceio gets from Hugging Face itself."""
    return [(m.name, m.hub) for m in catalog.CATALOG if m.hub] + [
        (supertonic_engine.MODEL, supertonic_engine._HUB)]


def hub_problem(hub: catalog.HubFiles) -> str:
    """What is wrong with a model's files on Hugging Face, "" when nothing."""
    try:
        tree = json.loads(_get(f"https://huggingface.co/api/models/{hub.repo}/tree/{hub.revision}"))
        listed = {f["path"]: f for f in tree}
        for name, sha256, _size in hub.files:
            if name not in listed:
                return f"{hub.repo} has no {name}"
            live = (listed[name].get("lfs") or {}).get("oid") or hashlib.sha256(
                _get(hub.url(name))).hexdigest()
            if live != sha256:
                return f"{hub.repo} serves another {name} ({live})"
    except urllib.error.HTTPError as e:
        if e.code not in (401, 403, 404, 410):   # what it answers for a repository that is gone
            raise
        return f"{hub.repo} at {hub.revision[:12]} is gone (HTTP {e.code})"
    return ""


def _openrouter_name(host: str, model: str) -> str:
    """What OpenRouter, whose list needs no key, calls a provider's own model."""
    if host == "api.openai.com":
        return f"openai/{model}"
    if host == "api.anthropic.com":   # claude-haiku-5-5 is claude-haiku-5.5 there
        return "anthropic/" + re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", model)
    return model


def cloud_problems() -> list[str]:
    """The cloud models setup picks that are gone, or have an end date."""
    listed = {m["id"]: m for m in json.loads(_get("https://openrouter.ai/api/v1/models"))["data"]}
    bad = []
    for host, model in llm_api._MODELS.items():
        name = _openrouter_name(host, model)
        if name not in listed:
            bad.append(f"{model} ({host}): OpenRouter no longer lists {name}")
        elif end := listed[name].get("expiration_date"):
            bad.append(f"{model} ({host}): OpenRouter says it ends on {end}")
        else:
            print(f"ok {model} ({host})")
    return bad


def problems() -> list[str]:
    bad = cloud_problems()
    for name, hub in hubs():
        if wrong := hub_problem(hub):
            bad.append(f"{name}: {wrong}; new installs now depend on the GitHub archive")
        else:
            print(f"ok {name} (Hugging Face)")
    for name, url, known in pinned():
        try:
            live = published(url)
        except LookupError as e:
            bad.append(f"{name}: {e}")
            continue
        if not live:
            print(f"?  {name}: GitHub lists no digest")
        elif live in known:
            print(f"ok {name}")
        else:
            bad.append(f"{name}: upstream now serves {live}, which voiceio does not pin; "
                       f"new installs now depend on Hugging Face ({url})")
    return bad


def main() -> int:
    bad = problems()
    for line in bad:
        print(f"::error::{line}" if os.environ.get("GITHUB_ACTIONS") else f"!! {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
