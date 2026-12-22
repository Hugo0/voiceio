"""Drift ratchets for voiceio.dev static pages, generators, sitemap, and llms.txt.

Prevents the marketing/comparison site from falling behind the codebase (e.g.
stale version headers, Linux-only claims after macOS shipped, or new guides
missing from sitemap.xml / llms.txt).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from voiceio import __version__

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"

_STALE_PHRASES = (
    "Untested best-effort path on Windows/macOS",
    "experimental Parakeet",
    "runs only on Linux",
    "voiceio 1.5",
    "Wispr Flow has no Linux app",
    "prerelease Linux build",
    "4.62% WER and 92.6%",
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
            "run `python3 scripts/site/build.py`"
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


def test_indexable_pages_seo_and_jsonld_hygiene():
    pages = sorted(
        p for p in SITE.rglob("index.html")
        if "_og" not in p.parts
    )
    assert pages, "expected indexable pages under site/"
    for p in pages:
        rel = "/" + str(p.relative_to(SITE)).replace("index.html", "")
        html = p.read_text(encoding="utf-8")
        assert len(re.findall(r"<title>.*?</title>", html, re.S)) == 1, rel
        assert len(re.findall(r'<meta\s+name="description"\s+content="[^"]+"', html)) == 1, rel
        assert len(re.findall(r"<h1[^>]*>.*?</h1>", html, re.S)) == 1, rel
        cans = re.findall(r'<link\s+rel="canonical"\s+href="([^"]+)"', html)
        assert cans == [f"https://voiceio.dev{rel}"], (rel, cans)
        blocks = re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S)
        assert blocks, f"missing JSON-LD on {rel}"
        for b in blocks:
            json.loads(b)


def test_og_template_blocked_and_dataset_csv_present():
    robots = (SITE / "robots.txt").read_text(encoding="utf-8")
    headers = (SITE / "_headers").read_text(encoding="utf-8")
    assert "Disallow: /vs/_og/" in robots
    assert "/vs/_og/*" in headers and "noindex, nofollow" in headers
    assert (SITE / "fine-tune-cohere" / "benchmarks.csv").is_file()
    cohere_html = (SITE / "fine-tune-cohere" / "index.html").read_text(encoding="utf-8")
    assert '"@type": "Dataset"' in cohere_html
    assert "benchmarks.csv" in cohere_html


def test_generated_pages_and_readme_are_current():
    """A version bump, a new fact or a hand edit to generated output shows here."""
    res = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/site/build.py"), "--check"],
                         capture_output=True, text=True)
    assert res.returncode == 0, f"run `python3 scripts/site/build.py`\n{res.stdout}{res.stderr}"


def test_home_says_what_it_is_and_where_the_source_is():
    """Without JavaScript, the hero has the install line, the repository, stars and version."""
    home = (SITE / "index.html").read_text(encoding="utf-8")
    hero = home[home.index('<section class="hero"'):home.index('id="try-slot"')]
    stars = json.loads((ROOT / "scripts/site/facts.json").read_text())["github_stars"]
    assert "curl -fsSL https://voiceio.dev/install.sh | sh" in hero
    assert 'href="https://github.com/Hugo0/voiceio"' in hero
    assert f"star on GitHub · {stars}" in hero
    assert f"v{__version__} on PyPI" in hero


def test_pages_never_call_github_from_the_browser():
    for page in SITE.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        assert "api.github.com" not in text and "img.shields.io" not in text, page
