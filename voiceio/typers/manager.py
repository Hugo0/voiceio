"""The daemon's current typer: selection, runtime fallback and upgrades."""
from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable

from voiceio import platform as plat
from voiceio.safelog import SystemProblem
from voiceio.typers import chain as typer_chain
from voiceio.typers.base import Undelivered, describe_error, maybe_typed

if TYPE_CHECKING:
    from voiceio.ibus.session import IBusSession
    from voiceio.platform import Platform
    from voiceio.typers.base import TyperBackend

log = logging.getLogger("voiceio")

# A backend that failed at runtime sits out selection this long, so upkeep
# does not swap straight back to it because its probe still passes (an
# installed tool whose daemon or display is gone types nothing).
DEMOTE_SECS = 300.0


class TyperManager:
    """Owns ``typer`` and ``platform`` and the upgrade/fallback policy.

    The hotkey and finalizer paths read both, so after start-up they change
    only through the swap helpers: under ``lock`` (the daemon's hotkey lock)
    and only while ``is_idle()``. ``state`` is for log messages.
    """

    def __init__(
        self,
        platform: Platform,
        typer: TyperBackend,
        *,
        ibus: IBusSession,
        method: str,
        auto_fallback: bool,
        lock: threading.Lock,
        is_idle: Callable[[], bool],
        state: Callable[[], object],
        shutdown: threading.Event,
        options: dict | None = None,
    ):
        self.platform = platform
        self.typer = typer
        self._ibus = ibus
        self._method = method
        self._auto_fallback = auto_fallback
        self._lock = lock
        self._is_idle = is_idle
        self._state = state
        self._shutdown = shutdown
        self._options = options or {}   # typers.typer_options(cfg)
        self._upgrade_lock = threading.Lock()
        self._upgrading = False
        self._last_outcome: tuple = ()   # what the last upgrade attempt found
        self._demoted: dict[str, float] = {}   # name -> monotonic expiry
        self._demoted_lock = threading.Lock()

    # ── Daemon start ────────────────────────────────────────────────────

    def redetect_at_start(self) -> None:
        """Refresh env and platform in case the desktop session exported
        vars between __init__ and run() (e.g. boot race with user@.service)."""
        plat.import_graphical_env()
        old_platform = self.platform
        self.platform = plat.redetect()
        if (self.platform.display_server != old_platform.display_server
                or self.platform.desktop != old_platform.desktop):
            log.info(
                "Platform changed since init: display=%s desktop=%s (was %s/%s), re-selecting typer",
                self.platform.display_server, self.platform.desktop,
                old_platform.display_server, old_platform.desktop,
            )
            self.try_upgrade(reason="run-init")

    def prepare(self) -> None:
        """Bring the selected backend up before hotkeys start."""
        if self.typer.name == "ibus":
            # Daemon-start is one of the only places allowed to install the
            # component / restart IBus (probe() is read-only now, fix #6).
            try:
                if hasattr(self.typer, "ensure_installed"):
                    self.typer.ensure_installed()
            except Exception:
                log.exception("IBus ensure_installed failed (continuing)")
            # Register the engine but never claim the input source at boot —
            # the instance is created on first activation (record start).
            ibus, other = self.typer, self._without_ibus()
            if other is None:   # nothing else would type a first dictation
                self._ibus.ensure_engine(activate=False)
                return
            self.typer = other
            log.info("IBus engine starting; typing with %s until it is up", other.name)
            threading.Thread(target=self._start_ibus, args=(ibus,), daemon=True,
                             name="ibus-start").start()
        elif self._ibus_may_come():
            threading.Thread(target=self.await_ibus, daemon=True, name="ibus-wait").start()

    def _without_ibus(self) -> TyperBackend | None:
        """The next working typer after IBus, if there is one to fall back to
        and IBus is one try_upgrade() can come back to (a chosen IBus may not be
        in this desktop's chain).
        Clipboard alone is none: where its paste works, so does ydotool, wtype
        or xdotool; on GNOME and KDE with only wtype it cannot paste, though
        its probe passes."""
        if not self._auto_fallback or "ibus" not in typer_chain._get_chain(self.platform):
            return None
        try:
            other = typer_chain.select(self.platform, exclude=self._excluded() | {"ibus", "clipboard"},
                                       **self._options)
        except RuntimeError:
            return None
        if other.name == "ydotool" and not other.can_paste():
            return None   # its probe passes, but it may not type a word of this
        return other

    def _start_ibus(self, typer: TyperBackend) -> None:
        """Start the engine (1 to 4 s, more on a busy machine) beside the
        hotkey, then switch to IBus between two dictations: one in progress
        keeps the typer it began with."""
        try:
            self._ibus.ensure_engine(activate=False)
        except Exception:
            log.exception("IBus engine start failed")
        while self._ibus.starting() and not self._shutdown.wait(0.1):
            pass
        if not self._ibus.up():
            log.warning("IBus engine did not come up; typing with %s", self.typer.name)
            return   # the watchdog tries again
        while not self._shutdown.is_set() and self.typer.name != "ibus":
            if not self._ibus.up():
                log.warning("IBus engine stopped again; typing with %s", self.typer.name)
                return   # the watchdog tries again
            if self._is_idle() and self.swap_typer(typer, "ibus-ready"):
                return
            self._shutdown.wait(0.1)

    def _ibus_ready(self) -> bool:
        """The engine is up, started now if it was not running. Without it an
        IBus typer types nothing, so it comes before the swap, not after."""
        if not self._ibus.up() and not self._ibus.starting():
            try:
                self._ibus.ensure_engine(activate=False)   # never claims the source
            except Exception:
                log.exception("Failed to start the IBus engine")
        return self._ibus.up()

    def _ibus_may_come(self) -> bool:
        """Can waiting for ibus-daemon end on the IBus typer? Only where
        voiceio is set up for IBus and nothing else was chosen."""
        from voiceio.ibus import install
        return (self._method in ("", "auto", "ibus")
                and "ibus" in typer_chain._get_chain(self.platform)
                and self.platform.input_method != "fcitx"
                and install.COMPONENT_DEST.exists())

    def await_ibus(self) -> None:
        """At login voiceio may start before ibus-daemon: wait for it and
        switch to the IBus typer. In its own thread: the hotkey and the mic
        work meanwhile, with the typer that was selected (waiting for it
        first kept both dead for 15 s wherever IBus never came)."""
        if not self._ibus.wait_for_daemon():
            log.warning("IBus daemon did not start in time, using fallback typer: %s",
                        self.typer.name)
            return
        from voiceio.ibus.install import refresh_stale_launcher
        refresh_stale_launcher()
        if not self._shutdown.is_set():
            self.try_upgrade(reason="ibus-ready")   # the watchdog retries if not IDLE

    # ── Runtime fallback ────────────────────────────────────────────────

    # ── per-recording ────────────────────────────────────────────────────
    def begin(self, rid: int) -> None:
        """A recording starts: an IBus typer needs the input source."""
        if self.typer.name == "ibus":
            self._ibus.claim(rid)

    def end(self, rid: int) -> None:
        """Its output is committed (or abandoned): give the source back. A
        no-op if a newer recording has claimed it, or nothing was claimed."""
        self._ibus.release(rid)

    @property
    def pastes_from_clipboard(self) -> bool:
        """The typer pastes from the clipboard, so nothing else may overwrite
        it while a paste may still be pending."""
        return self.typer.name == "clipboard"

    def type_with_fallback(self, text: str) -> None:
        """Type ``text``, with the next working typer if this one fails. Raises
        when none could, or part of it may be typed already: the caller keeps
        the text and tells the user."""
        try:
            self.typer.type_text(text)
        except Exception as e:
            if maybe_typed(e):
                self.on_broken()    # another one for the next text, not for this
                raise
            if not self._auto_fallback or isinstance(e, Undelivered):
                raise
            failed = self.typer
            log.warning("Typer '%s' failed: %s, trying fallback",
                        failed.name, describe_error(e))
            self._demote(failed.name)
            probe = failed.probe()
            if not probe.ok:
                log.warning("Typer '%s' no longer works: %s", failed.name, probe.reason)
            try:
                # probes: outside the lock; never the backend that just failed,
                # nor IBus, which commits only for a recording that claimed it
                new = typer_chain.select(self.platform, exclude=self._excluded() | {"ibus"},
                                         **self._options)
            except RuntimeError:
                log.error("No working typer backend available")
                raise SystemProblem("no typer works") from None
            swapped = False
            with self._lock:
                cur_state = self._state()
                if (str(getattr(cur_state, "value", cur_state)).lower() == "idle"
                        and self.typer is failed):
                    self.typer = new
                    swapped = True
                    log.info("Switched to typer: %s", new.name)
            if not swapped:
                # Busy (finalizing, the next recording): replace it once IDLE.
                self.on_broken()
            new.type_text(text)

    def clipboard_fallback(self) -> TyperBackend | None:
        """A clipboard typer for the current platform, or None if unavailable."""
        try:
            from voiceio.typers import create_typer_backend
            return create_typer_backend("clipboard", self.platform, **self._options)
        except Exception:
            log.debug("Could not build clipboard fallback typer", exc_info=True)
            return None

    def on_broken(self) -> None:
        """Called by streaming session when typer fails repeatedly.

        Defers the re-probe+upgrade to a background thread that waits
        for the state to reach IDLE. We cannot hot-swap mid-recording:
        the streaming session's TypedText tracks text in terms of the old
        typer's behavior (char-level for clipboard vs preedit for ibus),
        and mid-stream swapping would leave stale or duplicated chars.
        The current recording is already broken — accept that, fix it
        before the next one. The failing backend is demoted, so the swap can
        go to a lower-ranked backend (an upgrade never would).
        """
        self._demote(self.typer.name)
        with self._upgrade_lock:
            if self._upgrading:
                return
            self._upgrading = True
        threading.Thread(
            target=self._deferred_upgrade,
            daemon=True, name="typer-upgrade",
        ).start()

    def _deferred_upgrade(self) -> None:
        """Wait for IDLE state, then re-detect platform and upgrade typer.

        Lock discipline: all subprocess probing (redetect, chain resolve,
        select, engine start) runs OUTSIDE the hotkey lock. Only the field
        assignments go through the lock-guarded swap helpers, which apply the
        change only while IDLE. We must never hold the lock across a typer or
        engine subprocess call.
        """
        try:
            # Wait up to 30s for recording/finalizing to complete
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if self._is_idle() or self._shutdown.is_set():
                    break
                if self._shutdown.wait(0.5):
                    break
            if self._shutdown.is_set():
                return
            if not self._is_idle():
                log.debug("Typer upgrade abandoned: state=%s after 30s", self._state())
                return
            plat.import_graphical_env()
            if not self.swap_platform(plat.redetect()):
                return  # left IDLE before we could apply
            log.info(
                "Typer broken: re-detected platform: display=%s desktop=%s",
                self.platform.display_server, self.platform.desktop,
            )
            if self.typer.name in self._excluded():
                self.reselect(reason="streaming-failure")
            else:
                self.try_upgrade(reason="streaming-failure")
        finally:
            with self._upgrade_lock:
                self._upgrading = False

    # ── IDLE-gated swaps ────────────────────────────────────────────────

    def swap_platform(self, new_platform: Platform) -> bool:
        """Assign ``platform`` under the lock, only while IDLE.

        Health/upgrade threads must not mutate shared state that the hotkey and
        finalizer paths read, except while IDLE and holding the lock. Returns
        True if applied.
        """
        with self._lock:
            if not self._is_idle():
                return False
            self.platform = new_platform
            return True

    def swap_typer(self, new_typer: TyperBackend, reason: str = "") -> bool:
        """Assign ``typer`` under the lock, only while IDLE.

        Contains NO subprocess/engine operations — callers perform those
        (probing, engine start) outside the lock. Returns True if applied.
        """
        with self._lock:
            if not self._is_idle():
                log.debug("Typer swap (%s) skipped: state=%s", reason, self._state())
                return False
            old = self.typer.name
            self.typer = new_typer
        log.info("Typer upgraded: %s -> %s (%s)", old, new_typer.name, reason)
        return True

    def refresh_platform(self) -> None:
        """Re-detect the platform now that env vars may have been refreshed
        (lock-guarded, IDLE-only — a live recording keeps its platform)."""
        plat.import_graphical_env()
        self.swap_platform(plat.redetect())

    # ── Upgrades ────────────────────────────────────────────────────────

    def try_upgrade(self, reason: str = "") -> bool:
        """Try to switch to a better typer backend.

        Called on resume, after env import, or after repeated typer failures.
        If the current typer is a fallback (e.g. clipboard) and a preferred
        backend (e.g. ibus) is now available, switch to it.

        Returns True if typer was upgraded.
        """
        chain = typer_chain._get_chain(self.platform)
        current_idx = chain.index(self.typer.name) if self.typer.name in chain else len(chain)
        log.debug(
            "Upgrade attempt (%s): current=%s (idx %d) chain=%s",
            reason, self.typer.name, current_idx, chain,
        )
        if current_idx == 0 or self._method == self.typer.name:
            log.debug("Upgrade (%s) skipped: already on best backend in chain", reason)
            return False  # already on the best backend, or the one the user chose
        if self._method in self._excluded():
            log.debug("Upgrade (%s) skipped: %s just failed", reason, self._method)
            return False  # resolve() probes a chosen backend whatever is excluded

        # Reset clipboard tool cache so re-probe sees updated env
        from voiceio.typers.clipboard import ClipboardTyper
        if isinstance(self.typer, ClipboardTyper):
            self.typer.reset_tools()

        # Probe only what ranks above the current typer: the watchdog comes here
        # every 10 s while a fallback is in use, and probes start processes.
        try:
            results = typer_chain.resolve(
                self.platform, self._method,
                exclude=self._excluded() | set(chain[current_idx:]), **self._options)
        except Exception:
            log.exception("Upgrade (%s): typer resolve failed", reason)
            return False
        # Why it stayed on the fallback, once per answer, not once per check.
        outcome = tuple((name, probe.ok or probe.reason) for name, _backend, probe in results)
        level = logging.DEBUG if outcome == self._last_outcome else logging.INFO
        self._last_outcome = outcome
        for name, result in outcome:
            log.log(level, "Upgrade (%s): probe %s -> %s", reason, name,
                    "OK" if result is True else f"FAIL: {result}")

        # Subprocess work first, outside the lock; then the IDLE-gated swap.
        new_typer = next((b for name, b, probe in results if probe.ok and b is not None
                          and (name != "ibus" or self._ibus_ready())), None)
        if new_typer is not None:
            return self.swap_typer(new_typer, reason)

        log.log(level, "Upgrade (%s): no better backend available (stayed on %s)",
                reason, self.typer.name)
        # Even if same backend, re-resolve tools (e.g. clipboard switching
        # from xclip to wl-copy after env vars change)
        if isinstance(self.typer, ClipboardTyper):
            self.typer._resolve_tools()
            log.debug("Clipboard typer tools re-resolved (%s)", reason)

        return False

    def health_upkeep(self) -> None:
        """IDLE-only: refresh platform + upgrade/repair the typer.

        Runs the expensive probing outside the hotkey lock; the platform and
        typer field mutations go through the lock-guarded swap helpers.
        """
        plat.import_graphical_env(periodic=True)
        old_desktop = self.platform.desktop
        new_platform = plat.redetect()
        if new_platform.desktop != old_desktop:
            log.info(
                "Platform refreshed: display=%s desktop=%s (was desktop=%s)",
                new_platform.display_server, new_platform.desktop, old_desktop,
            )
        self.swap_platform(new_platform)

        chain = typer_chain._get_chain(self.platform)
        current_idx = chain.index(self.typer.name) if self.typer.name in chain else len(chain)
        if current_idx > 0:
            self.try_upgrade(reason="health-check")

        # Re-probe current backend; re-select if it broke. An upgrade alone
        # cannot do that: a broken top-ranked backend has nothing above it.
        probe = self.typer.probe()
        if not probe.ok:
            log.warning("Typer '%s' probe failed: %s — re-selecting", self.typer.name, probe.reason)
            self._demote(self.typer.name)
            self.reselect(reason="probe-failed")

    # ── Failure-driven reselection ──────────────────────────────────────

    def _demote(self, name: str) -> None:
        with self._demoted_lock:
            self._demoted[name] = time.monotonic() + DEMOTE_SECS

    def _excluded(self) -> frozenset[str]:
        """Backends demoted after a runtime failure, still sitting out."""
        now = time.monotonic()
        with self._demoted_lock:
            for name in [n for n, until in self._demoted.items() if until <= now]:
                del self._demoted[name]
            return frozenset(self._demoted)

    def reselect(self, reason: str = "") -> bool:
        """Replace the current (broken) typer with the best working backend
        other than it, whatever their ranks. IDLE-gated like every swap;
        True if swapped."""
        failing = self.typer.name
        from voiceio.typers.clipboard import ClipboardTyper
        if isinstance(self.typer, ClipboardTyper):
            self.typer.reset_tools()
        exclude = self._excluded() | {failing}
        try:
            new_typer = typer_chain.select(self.platform, self._method,
                                           exclude=exclude, **self._options)
            if new_typer.name == "ibus" and failing != "ibus" and not self._ibus_ready():
                new_typer = typer_chain.select(self.platform, exclude=exclude | {"ibus"},
                                               **self._options)
        except RuntimeError as e:
            log.warning("Reselect (%s): no other working typer: %s", reason, e)
            return False
        if new_typer.name == failing:   # output.method pins this backend
            return False
        return self.swap_typer(new_typer, reason)
