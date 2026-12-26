"""IBus text injection backend: atomic text insertion via input method."""
from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import time

from voiceio.backends import ProbeResult
from voiceio.ibus import SOCKET_PATH, ask_engine, install
from voiceio.ibus.session import ENGINE_NAME, set_global_engine
from voiceio.ibus.textlimit import COMMIT_GAP_MS, TAIL_WAIT_SECS, commit_secs
from voiceio.typers import paste
from voiceio.typers.base import Undelivered, describe_error
from voiceio.typers.ydotool import ydotoold_running

log = logging.getLogger(__name__)
PING_TIMEOUT = 2.0
LEFT_PASSWORD = "left password"
FIELD_SECS = 0.5    # in all, for what one commit asks about the text field,
LAST_ASK_SECS = 0.2     # of which this much is left for after the clipboard copy


class IBusTyper:
    """IBus preedit for streaming preview, IBus commit for final text.

    Also copies committed text to clipboard so terminal users (where IBus
    doesn't reach) can paste it.  When the IBus engine reports that no client
    has focus (e.g. terminal emulators), we press the paste chord
    (``output.paste_keys``, see typers/paste.py) via ydotool/wtype/xdotool.
    """

    name = "ibus"
    # The last text was for a password field and went nowhere.
    refused = False
    # Of the last, long text only the start was typed: focus went away.
    unfinished = False
    # The last text is only in the clipboard: the user has to paste it.
    in_clipboard = False
    _unanswered = False     # the last question got no answer in time

    # A healthy IBus setup does not change under our feet, and the full probe
    # spawns ~3 subprocesses. The health watchdog calls probe() every 10s, so
    # cache a successful result and only re-run the full check every few
    # minutes. Failures are never cached — they must be re-checked immediately.
    _PROBE_CACHE_TTL = 300.0

    def __init__(self, platform=None, paste_keys: str = "ctrl+v",
                 terminal_paste_keys: str = "", continue_sentence: str = "", **kwargs):
        self._continue = continue_sentence   # the dictation language, or "" for off
        self._wl_copy = shutil.which("wl-copy")
        self._ydotool = shutil.which("ydotool")
        self._wtype = shutil.which("wtype")
        self._xdotool = shutil.which("xdotool")
        self._keys = paste.PasteKeys(paste_keys, terminal_paste_keys)
        self._sock: socket.socket | None = None
        self._wl_copy_proc: subprocess.Popen | None = None
        self._probe_cache: ProbeResult | None = None
        self._probe_cache_time = 0.0

    def probe(self) -> ProbeResult:
        """Read-only health probe with a cached cheap tier.

        Returns a cached OK result for up to _PROBE_CACHE_TTL to avoid spawning
        subprocesses on every 10s health tick. Never writes files or restarts
        IBus — installation lives in ensure_installed().
        """
        now = time.monotonic()
        cached = self._probe_cache
        if (cached is not None and cached.ok
                and now - self._probe_cache_time < self._PROBE_CACHE_TTL):
            return cached
        result = self._probe_full()
        self._probe_cache = result
        self._probe_cache_time = now
        return result

    def _probe_full(self) -> ProbeResult:
        """Full read-only probe (no side effects)."""
        from voiceio.platform import pkg_install
        if not shutil.which("ibus"):
            return ProbeResult(
                ok=False,
                reason="ibus not installed",
                fix_hint=pkg_install("ibus"),
            )

        if not install.has_ibus_gi():
            return ProbeResult(
                ok=False,
                reason="IBus Python bindings not available for system Python",
                fix_hint=pkg_install("gir1.2-ibus-1.0", "python3-gi"),
            )

        if not install.daemon_running():
            from voiceio.platform import detect
            if detect().input_method == "fcitx":
                return ProbeResult(
                    ok=False,
                    reason="fcitx5 is the active input method (IBus not used)",
                )
            return ProbeResult(
                ok=False,
                reason="IBus daemon not running",
                fix_hint="ibus-daemon -drxR",
            )

        if not install.component_installed():
            return ProbeResult(
                ok=False,
                reason="VoiceIO IBus component not installed",
                fix_hint="Run 'voiceio setup' to install",
            )

        if install.gnome_source_configured() is False:
            return ProbeResult(
                ok=False,
                reason="VoiceIO not in GNOME input sources",
                fix_hint="Run 'voiceio setup' to configure",
            )

        return ProbeResult(ok=True)

    def ensure_installed(self) -> bool:
        """Install the component + GNOME input source if missing.

        This is the ONLY place that writes files / restarts IBus. Call it from
        setup and daemon-start paths, never from the health loop. Invalidates
        the probe cache so the next probe() re-checks.
        """
        installed = install.ensure()
        self._probe_cache = None
        return installed

    def type_text(self, text: str) -> None:
        if not text:
            return
        self._commit(text)

    def delete_chars(self, n: int) -> None:
        pass  # Not needed: preedit handles corrections atomically

    def _field(self, secs: float) -> str:
        """The text field with the focus: "focused", "unfocused" (not one the
        engine reaches), "password", or "" without an answer in `secs`."""
        answer = ask_engine("focus?", secs) or ""
        self._unanswered = not answer
        return answer

    def claimed_field(self) -> str:
        """The field, just after our engine was given the input source: it may
        have to start, then hears of the focus, and a moment later what the
        field is for. So: the answer that stays the same for a moment."""
        start = since = time.monotonic()
        last, limit = "", 4.0
        while True:
            answer, now = self._field(FIELD_SECS), time.monotonic()
            if answer != last:
                if not last:
                    # "left password" is from before: the claim has not worked yet.
                    limit = now - start + (3.0 if answer == LEFT_PASSWORD else 1.5)
                last, since = answer, now
            if now - start >= limit or answer in ("focused", "password") and now - since >= 0.3:
                return "unfocused" if answer == LEFT_PASSWORD else answer
            time.sleep(0.05)

    def _reclaimed_field(self) -> str:
        """The field, when the last one we heard of was for a password. GNOME
        takes our engine away there, so we do not know whether it still has
        the focus: take the engine back, and ask that."""
        set_global_engine(ENGINE_NAME)
        return self.claimed_field()

    def into_password_field(self, wait: float = 0.0) -> bool:
        """The focused field asks for a password. A field that just got focus
        has not said so yet: `wait` is how long to give it."""
        until = time.monotonic() + wait
        while True:
            field = self._field(FIELD_SECS)
            if field == LEFT_PASSWORD and not wait:
                field = self._reclaimed_field()
            if field == "password":
                return True
            if time.monotonic() >= until:
                return False
            time.sleep(0.05)

    def prepare(self) -> None:
        """At the start of a dictation: tell the engine, which may be a new one,
        or an old one that was told otherwise. What became of the last text
        stays: it may still be asked for."""
        self._send(f"continue:{self._continue}")

    def update_preedit(self, text: str) -> None:
        self._send(f"preedit:{text}")

    def commit_text(self, text: str) -> None:
        """Clear preedit and commit via IBus. Also copies to clipboard."""
        if not text:
            self._send("clear")
            return
        log.debug("Committing via IBus (%d chars)", len(text))
        self._commit(text)

    def _commit(self, text: str) -> None:
        """Deliver ``text`` exactly once: by IBus commit when the engine has
        focus, else by pasting it from the clipboard.

        Focus is asked BEFORE anything is sent and only one route is taken.
        The engine answers focus queries from its socket thread but commits
        on its GLib loop later, so asking after the commit could not tell
        whether it landed: a commit that reached window A followed by a
        focus change to B used to paste the same text into B as well.
        And the paste happens only if the copy did: otherwise the chord
        pastes whatever was on the clipboard before. A password field gets
        neither, whether focus was there already or moved there meanwhile.
        """
        self.unfinished = self.in_clipboard = False
        # An engine that just gave no answer (before the model) is not waited for again.
        field = "" if self._unanswered else self._field(FIELD_SECS - LAST_ASK_SECS)
        left = field == LEFT_PASSWORD
        if left:
            field = self._reclaimed_field()
        copied = field != "password" and self._copy_to_clipboard(text)
        if field != "password":     # the copy takes a moment, and may move the focus
            before, field = field, self._field(LAST_ASK_SECS)
            if field == LEFT_PASSWORD:      # just now, or the same as above
                field = before if left and before == "unfocused" else self._reclaimed_field()
        self.refused = field == "password"
        if self.refused:
            log.warning("Not typing into a password field")
            self._send("clear")
            return
        if not field:
            log.warning("IBus engine does not say what has focus, assuming no text field")
        if field == "focused" and self._send(f"commit:{text}"):
            # A long note goes out in timed chunks; returning early would let
            # the caller restore the input source while the tail is pending.
            secs = commit_secs(text)
            time.sleep(secs)
            tail = self._tail() if secs else "done"
            self.unfinished, self.refused = tail == "unfinished", tail == "password"
            return
        if not copied:
            # No paste, so a commit cannot double up: try it anyway, in
            # case the focus answer was wrong (engine slow to reply).
            log.warning("IBus engine has no focus and the clipboard copy "
                        "failed: not pasting (it would paste older clipboard text)")
            if not self._send(f"commit:{text}"):
                raise Undelivered("the IBus engine does not answer")
            return
        self._send("clear")   # no preview left behind
        self._simulate_paste()

    def _tail(self) -> str:
        """How a long text ended, once it has, for its rest waits for the
        focus: "done", "unfinished", or "password": none of it was typed."""
        until = time.monotonic() + TAIL_WAIT_SECS + FIELD_SECS
        waited = False
        while (answer := ask_engine("tail?", LAST_ASK_SECS)) == "typing" and time.monotonic() < until:
            waited = True
            time.sleep(0.05)
        if waited:      # for the app to take the last chunk
            time.sleep(COMMIT_GAP_MS / 1000)
        if answer == "typing":
            answer = "unfinished"
        if answer in ("unfinished", "password"):
            log.warning("A long text was not (all) typed: %s", answer)
            return answer
        return "done"       # or an older engine, which does not say

    def clear_preedit(self) -> None:
        self._send("clear")

    def _send(self, msg: str) -> bool:
        """Send a command to the IBus engine via Unix DGRAM socket. False if
        it could not be sent (the engine never got it)."""
        try:
            if self._sock is None:
                self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                self._sock.settimeout(PING_TIMEOUT)     # an engine that hangs reads nothing
            self._sock.sendto(msg.encode("utf-8"), str(SOCKET_PATH))
            return True
        except OSError as e:
            log.warning("IBus engine not reachable: %s", e)
            # Reset socket on error so next call retries
            if self._sock is not None:
                self._sock.close()
                self._sock = None
            return False

    def _paste_tool(self) -> str | None:
        if self._ydotool and ydotoold_running():
            return "ydotool"
        wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        if wayland and self._wtype:
            return "wtype"
        if not wayland and self._xdotool:
            return "xdotool"
        return None

    def _simulate_paste(self) -> None:
        """Press the paste chord for an app IBus does not reach (terminals)."""
        tool = self._paste_tool()
        if tool is None:
            log.warning("No paste tool available (ydotoold not running, no wtype/xdotool)")
            self.in_clipboard = True
            return
        try:
            paste.press(tool, *self._keys.for_focus())
        except (subprocess.SubprocessError, OSError) as e:
            log.warning("Paste simulation failed: %s", describe_error(e))
            self.in_clipboard = True
        else:
            log.debug("Pasted via %s", tool)

    def _copy_to_clipboard(self, text: str) -> bool:
        """Copy text to clipboard as backup for non-IBus apps (terminals).

        Routed through clipboard_read.copy_text (xclip / XWayland bridge
        first): wl-copy momentarily steals keyboard focus on GNOME, and the
        focus-out discards any visible preedit.
        """
        # Kill any wl-copy left over from the pre-xclip implementation.
        if self._wl_copy_proc is not None:
            try:
                self._wl_copy_proc.kill()
            except OSError:
                pass
            self._wl_copy_proc = None
        from voiceio import clipboard_read
        if not clipboard_read.copy_text(text):
            log.debug("Clipboard copy failed (no working tool)")
            return False
        return True
