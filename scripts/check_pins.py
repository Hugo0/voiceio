#!/usr/bin/env python3
"""Does every model archive voiceio downloads still match its pinned sha256?

sherpa-onnx sometimes replaces a release archive under the same name. Setup then
stops with "checksum mismatch" until a voiceio release pins the new file, so
.github/workflows/model-pins.yml runs this every day. It compares the pins with
the digests GitHub publishes and downloads nothing. A new digest is never
trusted by itself: look at what changed upstream, then pin it by hand.
"""
from __future__ import annotations

import json
import os
import sys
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


def problems() -> list[str]:
    bad = []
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
                       f"new installs of this model fail ({url})")
    return bad


def main() -> int:
    bad = problems()
    for line in bad:
        print(f"::error::{line}" if os.environ.get("GITHUB_ACTIONS") else f"!! {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
