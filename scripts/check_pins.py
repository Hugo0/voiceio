#!/usr/bin/env python3
"""Is every model file voiceio downloads still there, and as pinned?

Models come file by file from a pinned Hugging Face revision, or else from a
sherpa-onnx release archive, which upstream sometimes replaces under the same
name. With one source gone setup still works; with both it does not, so
.github/workflows/model-pins.yml runs this every day. It compares the pins with
the digests both sites publish and downloads only the few small files that have
none. A new digest is never trusted by itself: look at what changed upstream,
then pin it by hand.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voiceio.core.decoders import catalog  # noqa: E402
from voiceio.tts import supertonic_engine  # noqa: E402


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
    req = urllib.request.Request(
        f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}",
        headers={"User-Agent": "voiceio", "Accept": "application/vnd.github+json"})
    if token := os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        assets = json.load(resp)["assets"]
    for a in assets:
        if a["name"] == file:
            return (a.get("digest") or "").removeprefix("sha256:")
    raise LookupError(f"{file} is no longer in {owner}/{repo} {tag}")


def hubs() -> list[tuple[str, catalog.HubFiles]]:
    """(name, files) of every model voiceio gets from Hugging Face itself."""
    return [(m.name, m.hub) for m in catalog.CATALOG if m.hub] + [
        (supertonic_engine.MODEL, supertonic_engine._HUB)]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "voiceio"}),
                                timeout=60) as resp:
        return resp.read()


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


def problems() -> list[str]:
    bad = []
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
