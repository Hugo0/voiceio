"""Drift ratchets for voiceio.dev static pages, generators, sitemap, and llms.txt.

Prevents the marketing/comparison site from falling behind the codebase (e.g.
stale version headers, Linux-only claims after macOS shipped, or new guides
missing from sitemap.xml / llms.txt).
"""
from __future__ import annotations

import re
from pathlib import Path

from voiceio import __version__

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"

_STALE_PHRASES = (
    "Untested best-effort path on Windows/macOS",
    "experimental Parakeet",
    "runs only on Linux",
    "voiceio 1.5",
)

_NON_GUIDE_DIRS = {"assets", "og", "sherpa", "vs"}


def test_vs_pages_match_current_minor_version():
    major_minor = ".".join(__version__.split(".")[:2])
    expected_prefix = f"voiceio {major_minor}"
    vs_pages = sorted(p for p in (SITE / "vs").glob("*/index.html"))
    assert vs_pages, "expected generated /vs/*/index.html pages"
    for page in vs_pages:
        text = page.read_text(encoding="utf-8")
        assert expected_prefix in text, (
            f"{page.relative_to(ROOT)} is stale (missing {expected_prefix!r}); "
            "run `python3 scripts/site/vs.py`"
        )


def test_site_has_no_stale_claims():
    for html_file in sorted(SITE.rglob("*.html")):
        text = html_file.read_text(encoding="utf-8")
        for phrase in _STALE_PHRASES:
            assert phrase not in text, (
                f"stale phrase {phrase!r} found in {html_file.relative_to(ROOT)}"
            )


def test_home_jsonld_lists_linux_and_macos():
    home = (SITE / "index.html").read_text(encoding="utf-8")
    m = re.search(r'"operatingSystem"\s*:\s*"([^"]+)"', home)
    assert m is not None, "missing operatingSystem in site/index.html JSON-LD"
    os_val = m.group(1)
    assert "Linux" in os_val and "macOS" in os_val, f"expected Linux & macOS, got {os_val!r}"


def test_all_guides_in_sitemap_and_llms_txt():
    sitemap = (SITE / "sitemap.xml").read_text(encoding="utf-8")
    llms = (SITE / "llms.txt").read_text(encoding="utf-8")
    guide_dirs = sorted(
        d.name for d in SITE.iterdir()
        if d.is_dir() and d.name not in _NON_GUIDE_DIRS and (d / "index.html").is_file()
    )
    assert "fine-tune-cohere" in guide_dirs
    for slug in guide_dirs:
        url = f"https://voiceio.dev/{slug}/"
        assert url in sitemap, f"{url} missing from site/sitemap.xml"
        assert url in llms, f"{url} missing from site/llms.txt"
