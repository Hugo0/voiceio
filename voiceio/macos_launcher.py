"""voiceio.app: the macOS app that the background service runs voiceio from.

macOS grants Accessibility, Input Monitoring and the Microphone per program,
and checks them against the process responsible for the caller. From a
terminal, voiceio is attributed to the terminal and uses its grants. Under
launchd, `<venv>/bin/voiceio run` would be attributed to the Python
interpreter uv installed: a grant there covers every Python script, and is
lost when uv upgrades Python. So the launchd agent runs a small launcher app
instead (data/macos_launcher.c), which spawns voiceio as its child and stays
its parent: the child is attributed to the app, and uses the app's grants.

A grant is tied to the app's code signature. The app is signed ad hoc, so
its designated requirement is its cdhash, a hash of the executable and
Info.plist. Anything that changes either drops every grant: voiceio rebuilds
the app only when the launcher source, the Info.plist below or the compiler
flags change, never for a Python or voiceio upgrade. (A rebuild from the same
source with another compiler version can also change the cdhash; that only
happens when the app was deleted.)
"""
from __future__ import annotations

import hashlib
import json
import logging
import plistlib
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

APP = Path.home() / "Applications" / "voiceio.app"
BUNDLE_ID = "org.voiceio.launcher"
_EXECUTABLE = "voiceio"
SOURCE = Path(__file__).resolve().parent / "data" / "macos_launcher.c"
_CFLAGS = ["-O2"]
_BUILD_KEY = "VoiceioLauncherSource"
_LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/"
               "LaunchServices.framework/Support/lsregister")

_PANE = "x-apple.systempreferences:com.apple.preference.security?Privacy_"
PANES = {
    "Accessibility": _PANE + "Accessibility",
    "Input Monitoring": _PANE + "ListenEvent",
    "Microphone": _PANE + "Microphone",
}

NO_COMPILER = f"""\
voiceio's background service runs as a small app, {APP}, that macOS
grants its permissions to. Building it needs the Xcode Command Line Tools:
  xcode-select --install
Then run 'voiceio service install' again. Until then, start voiceio in a
terminal with 'voiceio run': it uses the terminal's permissions."""


def _info(build: str) -> dict:
    """The app's Info.plist. It is part of the cdhash: changing anything here
    drops the grants, so it holds no voiceio version."""
    return {
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleName": "voiceio",
        "CFBundleExecutable": _EXECUTABLE,
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "LSUIElement": True,   # no Dock icon, no menu bar
        # macOS shows this when it asks for the microphone, and refuses
        # access to an app without it.
        "NSMicrophoneUsageDescription": "voiceio turns what you say into text.",
        _BUILD_KEY: build,
    }


def build_id() -> str:
    """Identifies what the app is built from: the launcher source, the
    Info.plist and the compiler flags."""
    h = hashlib.sha256(SOURCE.read_bytes())
    h.update(plistlib.dumps(_info("")))
    h.update(" ".join(_CFLAGS).encode())
    return h.hexdigest()


def executable() -> Path:
    return APP / "Contents" / "MacOS" / _EXECUTABLE


def is_current() -> bool:
    """The app exists and is built from this version's launcher."""
    try:
        info = plistlib.loads((APP / "Contents" / "Info.plist").read_bytes())
    except (OSError, ValueError):
        return False
    return (isinstance(info, dict) and info.get(_BUILD_KEY) == build_id()
            and executable().is_file())


def _compiler() -> list[str] | None:
    """How to run clang, or None without the Command Line Tools (or Xcode).
    Asks xcode-select first: without the tools, /usr/bin/clang and xcrun
    open an install dialog instead of compiling."""
    try:
        dev = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    root = Path(dev.stdout.strip())
    if dev.returncode != 0 or not any(
            (root / sub / "usr" / "bin" / "clang").is_file()
            for sub in (".", "Toolchains/XcodeDefault.xctoolchain")):
        return None
    return ["xcrun", "clang"]   # xcrun supplies the SDK


def lacks_tools() -> bool:
    """voiceio.app has yet to be built, and there is nothing to build it with."""
    return not is_current() and _compiler() is None


def install_tools() -> bool:
    """Open Apple's installer for the Command Line Tools, a window of its own."""
    try:
        subprocess.run(["xcode-select", "--install"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return True


def _run(tool: str, argv: list[str]) -> None:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise OSError(f"{tool} failed: {proc.stderr.strip()[-400:]}")


def _build(cc: list[str]) -> None:
    """Compile and sign the app next to APP, then move it into place."""
    APP.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=APP.parent, prefix=".voiceio-app-") as tmp:
        app = Path(tmp) / APP.name
        exe = app / "Contents" / "MacOS" / _EXECUTABLE
        exe.parent.mkdir(parents=True)
        (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps(_info(build_id())))
        _run("clang", [*cc, *_CFLAGS, "-o", str(exe), str(SOURCE)])
        _run("codesign", ["codesign", "--force", "--sign", "-", str(app)])
        if APP.exists():
            shutil.rmtree(APP)
        app.rename(APP)
    # Without a Launch Services record, tccd cannot find the app for its
    # bundle id, and System Settings has no name to list it under.
    try:
        subprocess.run([_LSREGISTER, "-f", str(APP)], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass


def ensure() -> Path | None:
    """The launcher's executable, built first when it is missing or out of
    date. None, after saying why, when it cannot be built."""
    if is_current():
        return executable()
    cc = _compiler()
    if cc is None:
        print(NO_COMPILER, file=sys.stderr)
        return None
    rebuilt = APP.exists()
    try:
        _build(cc)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"Could not build {APP}: {e}", file=sys.stderr)
        return None
    log.info("Built %s", APP)
    if rebuilt:
        print(f"Rebuilt {APP} for this version. macOS ties its permissions to the "
              "build: grant them again ('voiceio doctor' shows which).", file=sys.stderr)
    return executable()


# ── Permissions ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Permission:
    name: str
    granted: bool | None   # None: macOS has not asked yet (microphone only)

    @property
    def pane(self) -> str:
        return PANES[self.name]


@dataclass
class LauncherStatus:
    """What doctor reports for voiceio.app while the launchd agent is installed."""
    problem: str = ""        # why the permissions could not be checked
    rebuild: bool = False    # `voiceio service install` fixes the problem
    permissions: list[Permission] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problem and all(p.granted is not False for p in self.permissions)

    @property
    def missing(self) -> list[Permission]:
        return [p for p in self.permissions if p.granted is False]


_PREFLIGHT = "from voiceio.macos_launcher import _print_preflight; _print_preflight()"
_REQUEST = "from voiceio.macos_launcher import _request; _request()"


def _framework(name: str):
    import ctypes
    return ctypes.cdll.LoadLibrary(f"/System/Library/Frameworks/{name}.framework/{name}")


def _print_preflight() -> None:
    """Run as the launcher's child: print what macOS has granted the app, as
    JSON. Preflight calls only: none of them asks the user or opens the
    microphone."""
    import ctypes
    trusted = _framework("ApplicationServices").AXIsProcessTrusted
    trusted.restype = ctypes.c_bool
    listen = _framework("CoreGraphics").CGPreflightListenEventAccess
    listen.restype = ctypes.c_bool
    print(json.dumps({"accessibility": trusted(), "input_monitoring": listen(),
                      "microphone": microphone_status()}))


def _request() -> None:
    """Run as the launcher's child: have macOS ask the user for the two
    permissions, which also puts the app in both lists of System Settings."""
    from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
    AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
    _framework("CoreGraphics").CGRequestListenEventAccess()


def ask_permissions(st: LauncherStatus | None) -> None:
    """Let macOS ask for the keyboard permissions the app is missing. Best
    effort: the steps to turn them on by hand are printed either way."""
    if st is None or {"Accessibility", "Input Monitoring"}.isdisjoint(p.name for p in st.missing):
        return
    try:
        subprocess.run([str(executable()), sys.executable, "-I", "-c", _REQUEST],
                       capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.debug("macOS could not be made to ask: %s", e)


def microphone_status() -> int:
    """This process's AVAuthorizationStatus for the microphone:
    [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]"""
    import ctypes
    objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_void_p)(("objc_msgSend", objc))
    audio = ctypes.c_void_p.in_dll(_framework("AVFoundation"), "AVMediaTypeAudio").value
    return send(objc.objc_getClass(b"AVCaptureDevice"),
                objc.sel_registerName(b"authorizationStatusForMediaType:"), audio)


# AVAuthorizationStatus: 0 not determined, 1 restricted, 2 denied, 3 authorized
_MIC = {0: None, 3: True}


def microphone_refused() -> bool:
    """macOS gives this process silence instead of the microphone."""
    if sys.platform != "darwin":
        return False
    try:
        return _MIC.get(microphone_status(), False) is False
    except Exception:  # noqa: BLE001 — only picks the words of a message
        log.debug("Could not ask macOS about the microphone", exc_info=True)
        return False


def check_permissions() -> list[Permission]:
    """Ask macOS, through the app itself, what it has granted the app. Run
    from this terminal instead, the terminal's grants would answer.
    RuntimeError when the app could not answer."""
    argv = [str(executable()), sys.executable, "-I", "-c", _PREFLIGHT]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"could not run {APP.name}: {e}") from None
    try:
        answer = json.loads(proc.stdout.strip().splitlines()[-1])
        return [Permission("Accessibility", bool(answer["accessibility"])),
                Permission("Input Monitoring", bool(answer["input_monitoring"])),
                Permission("Microphone", _MIC.get(answer["microphone"], False))]
    except (IndexError, ValueError, KeyError, TypeError):
        why = (proc.stderr.strip().splitlines() or ["no answer"])[-1]
        raise RuntimeError(f"{APP.name} could not check its permissions: {why}") from None


def status() -> LauncherStatus | None:
    """voiceio.app's state for doctor; None when the launchd agent is not
    installed (voiceio then runs from a terminal, with its grants)."""
    from voiceio import install_env, service
    if not service.LAUNCH_AGENT_PATH.exists():
        return None
    if not is_current():
        return LauncherStatus(problem=f"{APP} is missing or out of date", rebuild=True)
    if install_env.launch_agent_programs(service.LAUNCH_AGENT_PATH)[:1] != [str(executable())]:
        return LauncherStatus(
            problem="the background service starts Python directly, without voiceio.app's "
                    "permissions", rebuild=True)
    try:
        return LauncherStatus(permissions=check_permissions())
    except RuntimeError as e:
        return LauncherStatus(problem=str(e))


def grant_steps(p: Permission) -> list[str]:
    """How to give voiceio.app one permission."""
    if p.granted is None:
        return ["macOS asks the first time voiceio listens: choose Allow"]
    add = "" if p.name == "Microphone" else f", or click + and add {APP}"
    return [f"open '{p.pane}'", f"turn voiceio on there{add}"]


STALE_GRANT_HINT = ("Already on? It was granted to an older build of voiceio.app: "
                    "select it, click −, then add it again.")


def missing_text(st: LauncherStatus | None) -> str:
    """What voiceio.app still needs before the service can work; "" when
    nothing (or when the agent is not installed)."""
    if st is None or st.ok:
        return ""
    if st.problem:
        fix = "\n  Run 'voiceio service install'." if st.rebuild else ""
        return f"voiceio.app: {st.problem}.{fix}"
    lines = ["The background service runs as voiceio.app. Give it these permissions:"]
    for p in st.missing:
        lines.append(f"  ✗ {p.name}")
        lines += [f"      {step}" for step in grant_steps(p)]
    lines += [STALE_GRANT_HINT, "Then run 'voiceio service restart'."]
    return "\n".join(lines)
