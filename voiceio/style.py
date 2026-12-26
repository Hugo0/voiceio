"""How text is written in the app it goes to: a chat message without a full
stop, a command without a capital.

`profile_for` turns the focused window (focus.py) into a style and, if the
user gave the app one, a polish level. An app it does not know, and a desktop
that does not say which app it is, get "neutral": the text as it always was.

A style only touches capitals and punctuation, by rule. At the level "polish"
its `tone` is also a line in the model's prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from voiceio import focus, guard
from voiceio.config import POLISH_LEVELS

if TYPE_CHECKING:
    from voiceio.config import StyleConfig

STYLES = {
    "neutral": "",
    "casual": "This is a chat message: keep it relaxed and in the speaker's words.",
    "lowercase": "This is a chat message: keep it relaxed, in the speaker's words, all in lowercase.",
    "formal": "This is an email or a document: full, correct sentences, in paragraphs. "
              "Add no greeting and no sign-off.",
    "technical": "This goes into a terminal or a code editor: keep commands, paths, flags and "
                 "identifiers exactly as they are, with plain ASCII punctuation.",
}

# App ids (Wayland app_id, X11 class, Flatpak id, macOS bundle id), lowercase.
# Reverse-DNS ids also match on their last part, "org.telegram.desktop" does not.
APPS = {
    "chat": frozenset(
        "discord vesktop webcord slack signal signal-desktop telegram telegramdesktop telegram-desktop "
        "org.telegram.desktop com.tdesktop.telegram ru.keepcoder.telegram whatsapp whatsapp-for-linux "
        "zapzap whatsie net.whatsapp.whatsapp element element-desktop im.riot.riot fractal nheko cinny "
        "dino gajim polari hexchat konversation neochat messages mobilesms chatty mattermost "
        "mattermost-desktop teams teams-for-linux com.microsoft.teams2 com.hnc.discord "
        "com.tinyspeck.slackmacgap org.whispersystems.signal-desktop zulip".split()),
    "email": frozenset(
        "thunderbird org.mozilla.thunderbird thunderbird-esr betterbird evolution geary kmail kontact "
        "mailspring claws-mail sylpheed trojita tutanota-desktop proton-mail com.apple.mail "
        "com.microsoft.outlook com.readdle.smartemail-mac".split()),
    "documents": frozenset(
        "libreoffice libreoffice-writer soffice libreoffice-startcenter abiword onlyoffice "
        "desktopeditors wps wpsoffice obsidian md.obsidian joplin logseq notion notion-app apostrophe "
        "com.apple.iwork.pages com.microsoft.word com.apple.notes".split()),
    "editor": frozenset(
        "code code-oss codium vscodium code-insiders cursor windsurf zed dev.zed.zed sublime_text "
        "sublime-text com.sublimetext.4 emacs gvim neovide jetbrains-idea jetbrains-idea-ce "
        "jetbrains-pycharm jetbrains-pycharm-ce jetbrains-webstorm jetbrains-goland jetbrains-clion "
        "jetbrains-rider jetbrains-phpstorm jetbrains-rubymine jetbrains-rustrover android-studio "
        "com.microsoft.vscode com.todesktop.230313mzl4w4u92 com.apple.dt.xcode qtcreator kdevelop "
        "gnome-builder org.gnome.builder".split()),
    "terminal": focus.TERMINALS | {
        "terminal", "com.apple.terminal", "iterm2", "com.googlecode.iterm2", "dev.warp.warp-stable"},
}
BROWSERS = frozenset(
    "firefox firefox-esr org.mozilla.firefox librewolf io.gitlab.librewolf-community zen waterfox "
    "floorp chromium chromium-browser google-chrome google-chrome-stable com.google.chrome chrome "
    "brave-browser brave com.brave.browser vivaldi vivaldi-stable opera microsoft-edge "
    "com.microsoft.edgemac epiphany org.gnome.epiphany falkon safari com.apple.safari "
    "company.thebrowser.browser qutebrowser".split())
# The site is the last part of a tab's title. Only whole parts count: an
# article about Slack is not Slack.
SITES = {
    "chat": frozenset({"discord", "slack", "whatsapp", "whatsapp web", "telegram", "telegram web",
                       "element", "messenger", "microsoft teams", "google chat", "mattermost"}),
    "email": frozenset({"gmail", "outlook", "proton mail", "fastmail", "tuta mail"}),
    "documents": frozenset({"google docs", "notion", "overleaf"}),
}
_BROWSER_NAMES = re.compile(
    r"\s+[-—–]\s+(?:Mozilla Firefox|Firefox|LibreWolf|Zen Browser|Google Chrome|Chromium|Brave|Vivaldi|"
    r"Opera|Microsoft\W* Edge|Safari|Web)(?: Private Browsing| \(Private Browsing\))?$")


@dataclass(frozen=True)
class Profile:
    style: str = "neutral"
    level: str = ""         # a polish level of its own; "" = the general one
    reason: str = ""        # for `voiceio style`

    @property
    def tone(self) -> str:
        return STYLES[self.style]


def parse(setting: str) -> tuple[str, str]:
    """"casual", "clean" or "casual clean" -> (style, level). Unknown words
    raise ValueError."""
    style, level = "neutral", ""
    for word in setting.lower().replace(",", " ").split():
        if word in STYLES:
            style = word
        elif word in POLISH_LEVELS:
            level = word
        else:
            raise ValueError(f"unknown style {word!r}: use {' | '.join(STYLES)}, "
                             f"and optionally a polish level ({' | '.join(POLISH_LEVELS)})")
    return style, level


def _names(app_id: str) -> tuple[str, str]:
    app = app_id.lower().removesuffix(".desktop").replace(" ", "-")
    return app, app.rsplit(".", 1)[-1]


def _site(title: str) -> tuple[str, str]:
    """(category, site) of a browser window, or ("", "")."""
    title = _BROWSER_NAMES.sub("", title)
    # Last, or first before a bar: "Inbox - me@example.com - Gmail", "(3) Discord | #general"
    for part in (re.split(r"\s+[-—–|•]\s+", title)[-1], title.partition(" | ")[0]):
        part = re.sub(r"^\(\d+\+?\)\s*|\s*[(\[]\d+\+?[)\]]$", "", part.strip().lower())
        for category, sites in SITES.items():
            if part in sites:
                return category, part
    return "", ""


def categorize(window: focus.FocusedWindow | None) -> tuple[str, str]:
    """(category, why) for a window; ("", why) when it is none we know."""
    if window is None:
        return "", "this desktop does not say which app has focus"
    app, last = _names(window.app_id)
    if app in BROWSERS or last in BROWSERS:
        category, site = _site(window.title)
        if category:
            return category, f"the tab's title names {site}"
    for category, apps in APPS.items():
        if app and (app in apps or last in apps):
            return category, f"{window.app_id} is a known {category} app"
    if window.terminal:
        return "terminal", "the text field says it is a terminal"
    return "", f"{window.app_id or 'the app'} is not one with a style of its own"


def keeps_raw(cfg: StyleConfig) -> bool:
    """Some app's text is to stay as recognised, so for no model."""
    return any("raw" in setting.lower().replace(",", " ").split() for setting in (
        cfg.chat, cfg.email, cfg.documents, cfg.editor, cfg.terminal, *cfg.apps.values()))


def profile_for(window: focus.FocusedWindow | None, cfg: StyleConfig) -> Profile:
    """The style for a window: the user's own entry for the app, else its category's."""
    for name in _names(window.app_id) if window is not None and window.app_id else ():
        for key, setting in cfg.apps.items():
            if key.lower() == name:
                return _profile(setting, f"[style.apps] has {key}")
    category, why = categorize(window)
    return _profile(getattr(cfg, category), why) if category else Profile(reason=why)


def _profile(setting: str, why: str) -> Profile:
    try:
        return Profile(*parse(setting), why)
    except ValueError as e:
        return Profile(reason=str(e))


# ── the rules ────────────────────────────────────────────────────────────

# Not the ones that also start an English sentence ("make", "find", "go").
_COMMANDS = frozenset(
    "git npm npx pnpm yarn cd ls ssh scp rsync sudo docker kubectl pip pip3 pipx python python3 uv node "
    "deno bun cargo rustc curl wget grep rg sed awk jq tmux vim nvim nano ffmpeg systemctl journalctl "
    "apt dnf pacman brew chmod chown mkdir rmdir gh psql terraform ansible htop".split())
_ASCII = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."})


_DOT = "\ue000"     # stands for a "." that is a word (see hide_lone_dots)


def hide_lone_dots(text: str) -> str:
    """"git add ." and "cd ..", for the rules that take a "." for a full stop."""
    if not is_command(text):
        return text
    return re.sub(r"(?<=\s)\.{1,2}(?=\s|$)", lambda m: _DOT * len(m[0]), text)


def apply(style: str, text: str, *, final: bool, language: str = "en") -> str:
    """`text` in this style. The full stop goes only on the final pass: until
    then more may follow it."""
    if style == "lowercase":
        text = text.lower()
    if style == "technical":
        text = _plain_command(text.replace(_DOT, ".").translate(_ASCII))
    if final and style in ("casual", "lowercase", "technical"):
        text = _without_full_stop(text, language)
    return text


# Their "." is part of the word where a message ends, too. Not "no", which is
# one of postprocess's abbreviations: "The answer is no."
_KEEP_THEIR_DOT = frozenset(
    "usw usf bzw inkl kl osv enz ecc itd itp atd apod jne stb".split())


_NO_ORDINAL_DOT = frozenset({"fr", "es", "it", "pt", "nl", "sv", "ro", "ca", "gl", "ru", "uk"})


def _without_full_stop(text: str, language: str = "en") -> str:
    """A message of one sentence ends without its "."."""
    from voiceio.postprocess import _not_an_ending, is_english
    body = text.rstrip()
    if not body.endswith(".") or body.endswith("..") or re.search(r"[.!?…]\s|\n", body):
        return text
    last = body.rsplit(None, 1)[-1][:-1]
    if last.isdigit() and int(last) <= 31 and language not in _NO_ORDINAL_DOT and not is_english(text, language):
        return text     # "am 3." is "on the 3rd"
    keeps = not last or last.lower() in _KEEP_THEIR_DOT \
        or last.lower() != "no" and _not_an_ending(last)     # "git add ."
    return text if keeps else body[:-1]


def is_command(text: str) -> bool:
    """"Git push origin main", but not "Docker is down"."""
    first, *following = text.split(None, 2)[:2] or [""]
    return first.lower() in _COMMANDS and bool(following) \
        and following[0].lower() not in guard.LANGUAGES["en"].common


def _plain_command(text: str) -> str:
    first, space, rest = text.partition(" ")
    return first.lower() + space + rest if is_command(text) else text
