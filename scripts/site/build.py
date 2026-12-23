"""Write every generated page and region of voiceio.dev and the README.

    python3 scripts/site/build.py           # after a version bump or a text change
    python3 scripts/site/build.py --check   # change nothing; exit 1 if something is stale
    python3 scripts/site/build.py --stars   # first read the star count from GitHub into facts.json
"""
import datetime
import json
import sys
import urllib.request
from pathlib import Path

if unknown := set(sys.argv[1:]) - {"--check", "--stars"}:
    sys.exit(f"unknown option: {' '.join(sorted(unknown))}")
if {"--check", "--stars"} <= set(sys.argv):
    sys.exit("--check changes nothing and --stars writes facts.json: use one of them")

import common  # noqa: E402  (reads facts.json)

if "--stars" in sys.argv:
    req = urllib.request.Request("https://api.github.com/repos/Hugo0/voiceio",
                                 headers={"User-Agent": "voiceio-site-build"})
    with urllib.request.urlopen(req, timeout=20) as r:
        stars = json.load(r)["stargazers_count"]
    facts = {"github_stars": stars, "github_stars_read": datetime.date.today().isoformat()}
    text = json.dumps(facts, indent=2) + "\n"
    common.FACTS.update(common.read_facts(text))  # refused before anything is written
    out = Path(__file__).parent / "facts.json"
    out.with_suffix(".tmp").write_text(text)
    out.with_suffix(".tmp").replace(out)

import home  # noqa: E402
import intent  # noqa: E402
import vs  # noqa: E402

vs.main()
intent.main()
home.main()
if common.STALE:
    sys.exit("stale, run `python3 scripts/site/build.py`: " + ", ".join(common.STALE))
