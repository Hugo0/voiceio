"""The generated parts of site/index.html, of the hand-written guides, and of the README.

The files are written by hand; only what stands between `<!-- gen:NAME -->`
markers comes from here, so version, star count and the comparison have one source.
"""
from common import (FACTS, ORIGIN, REPO, ROOT, SITE, VOICEIO_VERSION, CHECKED, entities, esc, faq_html, faq_ld, fill,
                    gh_link, ld_script, software_ld, stars_title)

# The short comparison: README and home page. Same facts and sources as vs.py.
TOOLS = [("voiceio", None), ("Wispr Flow", "wispr-flow"), ("Superwhisper", "superwhisper"), ("nerd-dictation", "nerd-dictation")]
TABLE = [
    ("Runs on", ["Linux (Wayland, X11); macOS, best effort", "macOS, Windows, Linux (x86-64), iOS, Android",
                 "macOS, Windows, Linux (Wayland), iOS, Android", "Linux"]),
    ("Speech is decoded", ["on your computer", "in the cloud", "on your computer or in the cloud", "on your computer"]),
    ("Open source", ["yes, MIT", "no", "no", "yes, GPL-3.0"]),
    ("Price", ["free", "free with a weekly limit; Pro $15/month", "free with local Whisper models; Pro $8.49/month", "free"]),
    ("Words appear as you speak", ["yes, inside the app (Linux)", "no, inserted when you stop",
                                   "in its own window (Pro), pasted when you stop", "yes, typed as you speak"]),
    ("Learns from you", ["fine-tunes the model on your recordings, opt-in", "adds words you correct to its dictionary",
                         "learns corrected words (Linux app)", "not stated"]),
    ("Better at", ["privacy, live preview on Linux, your own names and jargon", "AI cleanup, one account on every device",
                   "AI formatting modes, choice of cloud models", "being tiny: one Python file, nothing in the background"]),
]

FAQ = [
    ("Is it really free?",
     "Yes. voiceio is MIT licensed, with no account, no paid tier and no word limit. The speech models are free too; each has its own license, listed in <a href=\"https://github.com/Hugo0/voiceio/blob/main/docs/models.md\">docs/models.md</a>."),
    ("Does it work offline?",
     "Yes. voiceio downloads a speech model once and then decodes your speech on your own computer, with no account and no audio upload. <a href=\"/offline-speech-to-text/\">More about offline use</a>."),
    ("Can I dictate to Claude Code, Codex or another coding agent?",
     "Yes. voiceio types into the focused app, terminals included, and you can add your project's names with <code>voiceio vocab add</code> so they are spelled right. An agent can also speak back to you with <code>voiceio say</code>."),
    ("Does it work on Wayland?",
     "Yes, and on X11. On GNOME, KDE Plasma, Hyprland, sway and i3 it uses its own IBus input method to show an underlined preview in the app, with wtype, ydotool and xdotool as fallbacks. <a href=\"/whisper-dictation-wayland/\">How that works</a>."),
    ("And on macOS?",
     "On Apple Silicon, as a best effort: Linux comes first. It runs as a login item, shows a recording bubble and types the text when you stop. Install it with pipx."),
    ("Can it learn my voice and vocabulary?",
     "Yes. Words you add help at once. If you choose to keep your recordings, <code>voiceio learn</code> fine-tunes the model on them and switches only when the new one does better on clips it never trained on. <a href=\"/fine-tune-cohere/\">See the measurements</a>."),
]


def compare_html() -> str:
    head = "".join(f'<th scope="col"><a href="/vs/{slug}/">{esc(n)}</a></th>' if slug else f'<th scope="col">{esc(n)}</th>'
                   for n, slug in TOOLS)
    rows = "\n".join(
        f'        <tr><th scope="row">{esc(label)}</th>'
        + f'<td class="us">{esc(cells[0])}</td>' + "".join(f"<td>{esc(c)}</td>" for c in cells[1:]) + "</tr>"
        for label, cells in TABLE)
    return f"""
      <table class="ledger cmp">
        <thead><tr><td></td>{head}</tr></thead>
        <tbody>
{rows}
        </tbody>
      </table>
      """


def compare_md() -> str:
    head = "| | " + " | ".join(f"[{n}]({ORIGIN}/vs/{slug}/)" if slug else f"**{n}**" for n, slug in TOOLS) + " |"
    rows = "\n".join(f"| **{label}** | " + " | ".join(cells) + " |" for label, cells in TABLE)
    return f"\n{head}\n|{'---|' * (len(TOOLS) + 1)}\n{rows}\n\nFrom each project's own pages, read on {CHECKED}.\n"


def main():
    n = FACTS["github_stars"]
    fill(SITE / "index.html", {
        "ld": "\n" + ld_script(entities() + [software_ld(), faq_ld(ORIGIN + "/", FAQ)]) + "\n",
        "gh": gh_link(),
        "star": f'<a class="pill star" href="{REPO}" title="{stars_title()}">★ star on GitHub · {n}</a>',
        "facts": (f'<a href="https://pypi.org/project/python-voiceio/">v{VOICEIO_VERSION} on PyPI</a>'
                  f'<a href="{REPO}/blob/main/LICENSE">MIT</a>'),
        "compare": compare_html(),
        "checked": CHECKED,
        "faq": "\n" + faq_html(FAQ) + "\n",
    })
    for guide in ("fine-tune-cohere", "fine-tune-parakeet", "fine-tune-qwen3-tts"):
        fill(SITE / guide / "index.html", {"gh": gh_link()})
    fill(ROOT / "README.md", {"compare": compare_md()})


if __name__ == "__main__":
    main()
