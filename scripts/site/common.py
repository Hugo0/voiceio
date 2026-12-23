"""Shared page shell for voiceio.dev (output is plain static HTML).

`python3 scripts/site/build.py` writes everything; `--check` only says what is stale.
"""
import datetime
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
ORIGIN = "https://voiceio.dev"
CHECKED = "2026-12-23"  # the day every page under `sources` in vs.py was last read
REPO = "https://github.com/Hugo0/voiceio"


def _voiceio_version() -> str:
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "voiceio" / "__init__.py").read_text())
    p = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    if not m or not p or m[1] != p[1]:
        sys.exit(f"version mismatch: voiceio/__init__.py says {m and m[1]}, pyproject.toml says {p and p[1]}")
    return m[1]


def read_facts(raw: str) -> dict:
    """facts.json, or a refusal: these values go into every page as they are."""
    facts = json.loads(raw)
    stars = facts["github_stars"]
    if type(stars) is not int or stars < 0:
        raise ValueError(f"github_stars is not a count: {stars!r}")
    datetime.date.fromisoformat(facts["github_stars_read"])
    return facts


VOICEIO_VERSION = _voiceio_version()
# Written into the pages, so a visit asks GitHub nothing. `build.py --stars` refreshes it.
FACTS = read_facts((Path(__file__).parent / "facts.json").read_text())

FAVICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='2' "
           "fill='%2384cc3a'/%3E%3Cpath d='M3 7h2v2H3zM6 4h2v8H6zM9 6h2v4H9zM12 7h1v2h-1z' fill='%23151820'/%3E%3C/svg%3E")

COMPARE = [  # (slug, label)
    ("voxtype", "Voxtype"), ("aqua-voice", "Aqua Voice"), ("wispr-flow", "Wispr Flow"),
    ("superwhisper", "Superwhisper"), ("dragon", "Dragon"), ("nerd-dictation", "nerd-dictation"),
    ("talon", "Talon"), ("whisper", "Whisper"),
]
GUIDES = [
    ("/fine-tune-cohere/", "Fine-tune Cohere Transcribe 2.0"),
    ("/fine-tune-parakeet/", "Fine-tune Parakeet"),
    ("/fine-tune-qwen3-tts/", "Fine-tune Qwen3-TTS & Pocket TTS"),
    ("/linux-voice-dictation/", "Voice dictation on Linux"),
    ("/offline-speech-to-text/", "Offline speech to text"),
    ("/whisper-dictation-wayland/", "Whisper dictation on Wayland"),
]

esc = html.escape


def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def stars_title() -> str:
    return f'{FACTS["github_stars"]} stars on {FACTS["github_stars_read"]}'


def gh_link() -> str:
    n = FACTS["github_stars"]
    return (f'<a class="gh" href="{REPO}" title="{stars_title()}" aria-label="GitHub, {n} stars">GitHub '
            f'<span class="stars" aria-hidden="true">★ {n}</span></a>')


def header(current: str = "") -> str:
    cur = ' aria-current="page"' if current == "compare" else ""
    return f"""<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <div class="wrap">
    <a class="brand" href="/" aria-label="voiceio home">VOICE<span class="io">IO</span><span class="flick">_</span></a>
    <nav aria-label="Site">
      <a class="opt" href="/#how">How it works</a>
      <a href="/vs/"{cur}>Compare</a>
      <a class="opt" href="/#install">Install</a>
    </nav>
    {gh_link()}
  </div>
</header>"""


def footer() -> str:
    links = "\n        ".join(f'<a href="/vs/{s}/">{"and" if s == "whisper" else "vs"} {esc(label)}</a>' for s, label in COMPARE)
    guides = "\n        ".join(f'<a href="{p}">{esc(label)}</a>' for p, label in GUIDES)
    return f"""<footer>
  <div class="wrap">
    <nav class="compare label" aria-label="Compare">
        <a href="/vs/">Compare</a>
        {links}
    </nav>
    <nav class="compare label" aria-label="Guides">
        {guides}
    </nav>
    <div class="row">
      <span class="brand" style="color:var(--faint);font-size:14px">VOICE<span class="io">IO</span></span>
      <span class="label">local · private · learns you · made with ♥ by <a href="https://hugo0.com">hugo0.com</a></span>
    </div>
  </div>
</footer>"""


def crumbs_html(crumbs) -> str:
    items = []
    for i, (name, path) in enumerate(crumbs):
        if i == len(crumbs) - 1:
            items.append(f'<li aria-current="page">{esc(name)}</li>')
        else:
            items.append(f'<li><a href="{path}">{esc(name)}</a></li>')
    return f'<nav class="crumbs label" aria-label="Breadcrumb"><ol>{"".join(items)}</ol></nav>'


def faq_html(faq) -> str:
    out = []
    for q, a in faq:
        out.append(f"<details>\n  <summary>{esc(q)}</summary>\n  <p>{a}</p>\n</details>")
    return '<div class="faq">\n' + "\n".join(out) + "\n</div>"


def entities() -> list[dict]:
    """The author, the project and the site: the same three nodes on every page."""
    return [
        {
            "@type": "Person",
            "@id": f"{ORIGIN}/#person",
            "name": "Hugo Montenegro",
            "url": "https://hugo0.com",
        },
        {
            "@type": "Organization",
            "@id": f"{ORIGIN}/#organization",
            "name": "voiceio",
            "url": ORIGIN + "/",
            "logo": f"{ORIGIN}/og.png",
            "founder": {"@id": f"{ORIGIN}/#person"},
            "sameAs": [REPO, "https://pypi.org/project/python-voiceio/"],
        },
        {
            "@type": "WebSite",
            "@id": f"{ORIGIN}/#website",
            "name": "voiceio",
            "url": ORIGIN + "/",
            "publisher": {"@id": f"{ORIGIN}/#organization"},
        },
    ]


def software_ld() -> dict:
    return {
        "@type": "SoftwareApplication",
        "@id": f"{ORIGIN}/#software",
        "name": "voiceio",
        "softwareVersion": VOICEIO_VERSION,
        "description": "Free, open-source voice dictation for Linux and macOS. Press a hotkey, speak, and the words are "
                       "typed into the focused app. Speech is decoded on your own computer with Parakeet-TDT, "
                       "Cohere Transcribe 2.0 Nano or Whisper, and the model can be fine-tuned on your voice.",
        "url": ORIGIN + "/",
        "applicationCategory": "UtilitiesApplication",
        "operatingSystem": "Linux, macOS",
        "license": "https://opensource.org/licenses/MIT",
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "author": {"@id": f"{ORIGIN}/#person"},
        "publisher": {"@id": f"{ORIGIN}/#organization"},
        "downloadUrl": "https://pypi.org/project/python-voiceio/",
        "releaseNotes": f"{REPO}/releases",
        "sameAs": [REPO, "https://pypi.org/project/python-voiceio/"],
    }


def faq_ld(url: str, faq) -> dict:
    return {
        "@type": "FAQPage",
        "@id": f"{url}#faq",
        "mainEntity": [
            {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": strip_tags(a)}}
            for q, a in faq
        ],
    }


def ld_script(graph: list[dict]) -> str:
    ld = {"@context": "https://schema.org", "@graph": graph}
    return f'<script type="application/ld+json">\n{json.dumps(ld, ensure_ascii=False)}\n</script>'


def page(*, path: str, og: str, title: str, desc: str, crumbs, body: str, faq=None, app_ld=False, current="") -> str:
    assert len(title) <= 60, (path, len(title), title)
    desc = desc.replace("{checked}", CHECKED)
    assert len(desc) <= 155, (path, len(desc), desc)
    url = ORIGIN + path
    img = f"{ORIGIN}/og/{og}.png"
    graph = entities() + [
        {
            "@type": "BreadcrumbList",
            "@id": f"{url}#breadcrumb",
            "itemListElement": [
                {"@type": "ListItem", "position": i + 1, "name": n, "item": ORIGIN + p}
                for i, (n, p) in enumerate(crumbs)
            ],
        },
    ]
    if faq:
        graph.append(faq_ld(url, faq))
    if app_ld:
        graph.append(software_ld())
    ld_html = ld_script(graph)
    t, d = esc(title), esc(desc)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{t}</title>
<meta name="description" content="{d}">
<meta name="color-scheme" content="light">
<meta name="referrer" content="no-referrer">
<meta name="theme-color" content="#f5f6f8">
<link rel="canonical" href="{url}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="voiceio">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{t}">
<meta property="og:description" content="{d}">
<meta property="og:image" content="{img}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{t}">
<meta name="twitter:description" content="{d}">
<meta name="twitter:image" content="{img}">
{ld_html}
<link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Spline+Sans+Mono:wght@400;500;600&family=Tiny5&display=swap">
<link rel="stylesheet" href="/assets/pages.css">
</head>
<body>
{header(current)}

<main id="main" class="wrap">
{crumbs_html(crumbs)}
{body}
</main>

{footer()}
</body>
</html>
""".replace("{checked}", CHECKED)


def cta(heading="Try voiceio", text=None) -> str:
    text = text or ("Free and MIT licensed. One line installs it on Linux or macOS. Or try dictation in your browser first: "
                    "the demo on the home page runs a small speech model inside the tab.")
    return f"""<section class="band" aria-labelledby="cta-h">
  <span class="label">// get it</span>
  <h2 id="cta-h" style="margin-top:10px">{heading}</h2>
  <p>{text}</p>
  <div class="cta">
    <a class="pill solid" href="/#install"><span class="d" aria-hidden="true">◇</span>Install voiceio</a>
    <a class="pill" href="/"><span class="d" aria-hidden="true">▸</span>Try it in your browser</a>
    <a class="pill" href="{REPO}" title="{stars_title()}"><span class="d" aria-hidden="true">★</span>Star on GitHub · {FACTS["github_stars"]}</a>
  </div>
</section>"""


CHECK = "--check" in sys.argv
STALE: list[str] = []


def save(out: Path, content: str):
    """Write one file, or with --check only note that it would change."""
    if out.is_file() and out.read_text(encoding="utf-8") == content:
        return
    rel = str(out.relative_to(ROOT))
    if CHECK:
        STALE.append(rel)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print("wrote", rel)


def write(path: str, content: str):
    save(SITE / path.strip("/") / "index.html", content)


def fill(file: Path, regions: dict[str, str]):
    """Replace what stands between `<!-- gen:NAME -->` and `<!-- /gen:NAME -->` in a hand-written file."""
    text = file.read_text(encoding="utf-8")
    for name, content in regions.items():
        text, n = re.subn(rf"(<!-- gen:{name} -->).*?(<!-- /gen:{name} -->)",
                          lambda m, c=content: m[1] + c + m[2], text, flags=re.S)
        assert n == 1, f"{file.name}: {n} regions named gen:{name}, expected 1"
    save(file, text)
