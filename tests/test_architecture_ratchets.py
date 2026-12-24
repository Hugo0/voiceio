"""Architectural CI ratchets and exhaustive finite-table verification.

These tests enforce structural invariants directly against the production AST
and tables so architectural entropy cannot creep back in silently:
1. Single owner for daemon state mutations (no scattered state writes).
2. Single canonical source of truth for `DEBOUNCE_SECS`.
3. Headless import boundary (no desktop-only module-level imports in core/server).
4. Atomic 0600 persistence on history and retention rewrites.
5. Wayland 4096-byte IBus safety boundary (`VoiceIOEngine.preedit`/`commit`).
6. No dead duplicate diff helpers anywhere in `voiceio/streaming.py`.
7. Exhaustive reachability, partition, and totality proofs over production
   finite state and backend chain tables.
"""
from __future__ import annotations

import ast
import functools
from collections import deque
from pathlib import Path

from voiceio.hotkeys import chain as hotkey_chain
from voiceio.state import (
    ALLOWED_TRANSITIONS,
    DaemonEvent,
    DaemonState,
    DaemonStateMachine,
    ToggleAction,
)
from voiceio.typers import chain as typer_chain

SRC_ROOT = Path(__file__).resolve().parent.parent / "voiceio"


@functools.lru_cache(maxsize=1)
def _parsed_sources() -> dict[str, ast.Module]:
    """Parse every Python module under voiceio/ once per test session."""
    return {
        py.relative_to(SRC_ROOT).as_posix(): ast.parse(
            py.read_text(encoding="utf-8"),
            filename=py.relative_to(SRC_ROOT).as_posix(),
        )
        for py in sorted(SRC_ROOT.rglob("*.py"))
    }


def _iter_target_nodes(target: ast.AST):
    """Yield leaf assignment targets, unpacking tuples and lists."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_target_nodes(elt)
    else:
        yield target


def _is_state_enum_value(node: ast.AST | None) -> bool:
    """True if AST expression directly evaluates to DaemonState.* / _State.*
    (including conditional expressions and tuples, excluding nested lambdas/calls)."""
    if node is None:
        return False
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in ("DaemonState", "_State"):
            return True
        if (isinstance(node.value, ast.Attribute)
                and node.value.attr in ("DaemonState", "_State")):
            return True
        return False
    if isinstance(node, ast.IfExp):
        return _is_state_enum_value(node.body) or _is_state_enum_value(node.orelse)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_is_state_enum_value(elt) for elt in node.elts)
    return False


# ── AST Architectural Ratchets ──────────────────────────────────────────


def test_single_owner_for_daemon_state_mutations():
    """Daemon state transitions must go through DaemonStateMachine methods in
    voiceio/state.py:
    - voiceio/app.py has zero `._state =`, `.state =` on state-machine attrs,
      or `setattr(..., "_state"|"state", ...)` outside VoiceIO._state.setter.
    - No module outside voiceio/state.py assigns DaemonState.* / _State.* to
      an object attribute (local variables like `expected = DaemonState.IDLE`
      are allowed).
    """
    sources = _parsed_sources()
    app_tree = sources["app.py"]
    app_offenders: list[str] = []

    def scan_app(node: ast.AST, in_state_setter: bool = False) -> None:
        if isinstance(node, ast.FunctionDef) and node.name == "_state":
            is_setter = any(
                isinstance(d, ast.Attribute) and d.attr == "setter"
                for d in node.decorator_list
            )
            if is_setter:
                return  # legacy compatibility setter for test fixtures
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw_t in targets:
                for t in _iter_target_nodes(raw_t):
                    if isinstance(t, ast.Attribute) and t.attr == "_state":
                        app_offenders.append(f"app.py:{node.lineno} (._state)")
                    elif (isinstance(t, ast.Attribute) and t.attr == "state"
                          and isinstance(t.value, (ast.Name, ast.Attribute))):
                        name = t.value.id if isinstance(t.value, ast.Name) else t.value.attr
                        if name in ("_sm", "sm"):
                            app_offenders.append(f"app.py:{node.lineno} ({name}.state)")
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Name) and node.func.id == "setattr"
              and len(node.args) >= 2
              and isinstance(node.args[1], ast.Constant)
              and node.args[1].value in ("_state", "state")):
            app_offenders.append(f"app.py:{node.lineno} (setattr)")
        for child in ast.iter_child_nodes(node):
            scan_app(child, in_state_setter)

    scan_app(app_tree)
    assert not app_offenders, f"Direct daemon state mutations in app.py: {app_offenders}"

    attr_enum_offenders: list[str] = []
    for rel, tree in sources.items():
        if rel == "state.py":
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if not _is_state_enum_value(node.value):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw_t in targets:
                for t in _iter_target_nodes(raw_t):
                    if isinstance(t, ast.Attribute):
                        attr_enum_offenders.append(f"{rel}:{node.lineno}")
    assert not attr_enum_offenders, (
        f"Direct DaemonState attribute assignment outside state.py: {attr_enum_offenders}"
    )


def test_debounce_secs_has_single_definition():
    """DEBOUNCE_SECS must be defined (via Assign or AnnAssign) ONLY in
    voiceio/hotkeys/base.py; every other module must import it."""
    defs: list[str] = []
    for rel, tree in _parsed_sources().items():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw_t in targets:
                for t in _iter_target_nodes(raw_t):
                    name = t.id if isinstance(t, ast.Name) else (
                        t.attr if isinstance(t, ast.Attribute) else None
                    )
                    if name in ("DEBOUNCE_SECS", "_DEBOUNCE_SECS"):
                        defs.append(f"{rel}:{node.lineno}")
    assert len(defs) == 1 and defs[0].startswith("hotkeys/base.py:"), (
        f"Expected single DEBOUNCE_SECS definition in hotkeys/base.py, found: {defs}"
    )


def test_headless_modules_never_import_desktop_deps_at_module_load():
    """Core, server, streaming, state, display, and audio_source must stay
    importable on headless servers without desktop-only libraries — checking
    all module-level statements including if/try blocks (excluding function
    bodies and TYPE_CHECKING blocks)."""
    desktop_only = {"sounddevice", "evdev", "pynput", "pystray", "PIL", "gi",
                    # pyobjc (macOS): AppKit, Quartz and friends
                    "AppKit", "Foundation", "Quartz", "objc", "PyObjCTools"}
    sources = _parsed_sources()
    headless_rels = [
        rel for rel in sources
        if rel in ("state.py", "streaming.py", "display.py", "audio_source.py")
        or rel.startswith("core/")
        or rel.startswith("server/")
    ]
    offenders: list[str] = []

    def is_type_checking(test: ast.AST) -> bool:
        return isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"

    def scan_module_level(stmts: list[ast.stmt], rel: str) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue  # lazy imports inside functions/methods are allowed
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    root = alias.name.split(".")[0]
                    if root in desktop_only:
                        offenders.append(f"{rel}:{stmt.lineno} imports {alias.name}")
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                root = stmt.module.split(".")[0]
                if root in desktop_only:
                    offenders.append(f"{rel}:{stmt.lineno} imports from {stmt.module}")
            elif isinstance(stmt, ast.If):
                if not is_type_checking(stmt.test):
                    scan_module_level(stmt.body, rel)
                scan_module_level(stmt.orelse, rel)
            elif isinstance(stmt, ast.Try):
                scan_module_level(stmt.body, rel)
                for h in stmt.handlers:
                    scan_module_level(h.body, rel)
                scan_module_level(stmt.orelse, rel)
                scan_module_level(stmt.finalbody, rel)
            elif isinstance(stmt, (ast.With, ast.For, ast.While)):
                scan_module_level(stmt.body, rel)
                if hasattr(stmt, "orelse"):
                    scan_module_level(stmt.orelse, rel)

    for rel in headless_rels:
        scan_module_level(sources[rel].body, rel)
    assert not offenders, f"Desktop-only module-load imports in headless modules: {offenders}"


def test_sounddevice_is_imported_in_one_place():
    """The first import decides which PortAudio a Mac uses: only
    portaudio_mac.load_sounddevice() makes it the build that is safe to stop."""
    found = [f"{rel}:{node.lineno}" for rel, tree in _parsed_sources().items()
             if rel != "portaudio_mac.py" for node in ast.walk(tree)
             if (isinstance(node, ast.Import) and any(a.name == "sounddevice" for a in node.names))
             or (isinstance(node, ast.ImportFrom) and node.module == "sounddevice")]
    assert not found


def test_sensitive_persistence_uses_atomic_secure_write():
    """history.py and retention.py must rewrite files via config.secure_write(),
    never via non-atomic write_text/write_bytes or truncating open(..., 'w')."""
    sources = _parsed_sources()
    offenders: list[str] = []
    secure_write_calls: dict[str, int] = {"history.py": 0, "retention.py": 0}

    for rel in ("history.py", "retention.py"):
        tree = sources[rel]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ("write_text", "write_bytes"):
                    offenders.append(f"{rel}:{node.lineno} (.{node.func.attr})")
                elif node.func.attr == "secure_write":
                    secure_write_calls[rel] += 1
                elif (node.func.attr == "open"
                      and not (isinstance(node.func.value, ast.Name)
                               and node.func.value.id == "wave")):
                    mode_args = [
                        a.value for a in node.args
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    ] + [
                        kw.value.value for kw in node.keywords
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                    ]
                    if any("w" in m for m in mode_args):
                        offenders.append(f"{rel}:{node.lineno} (Path.open write)")
            elif isinstance(node.func, ast.Name) and node.func.id == "open":
                mode = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                if isinstance(mode, str) and "w" in mode:
                    offenders.append(f"{rel}:{node.lineno} (open({mode!r}))")

    assert not offenders, f"Non-atomic writes in sensitive persistence modules: {offenders}"
    assert secure_write_calls["history.py"] >= 1
    assert secure_write_calls["retention.py"] >= 1


def test_ibus_engine_only_emits_bounded_text():
    """All calls to update_preedit_text / update_preedit_text_with_mode /
    commit_text in voiceio/ibus/engine.py must stay inside VoiceIOEngine.preedit()
    or VoiceIOEngine.commit(), and those methods must call tail_utf8 / split_utf8."""
    tree = _parsed_sources()["ibus/engine.py"]
    sanctioned = {
        "update_preedit_text": ("VoiceIOEngine", "preedit"),
        "update_preedit_text_with_mode": ("VoiceIOEngine", "preedit"),
        "commit_text": ("VoiceIOEngine", "commit"),
    }
    offenders: list[str] = []
    seen_bounds = {"preedit": False, "commit": False}

    def scan(node: ast.AST, cls_name: str | None, fn_stack: tuple[str, ...]) -> None:
        if isinstance(node, ast.ClassDef):
            cls_name = node.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_stack = (*fn_stack, node.name)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                req = sanctioned.get(node.func.attr)
                if req is not None:
                    req_cls, req_fn = req
                    if cls_name != req_cls or req_fn not in fn_stack:
                        offenders.append(
                            f"ibus/engine.py:{node.lineno} {node.func.attr} in "
                            f"{cls_name or '<module>'}.{'/'.join(fn_stack) or '<top>'}"
                        )
            elif isinstance(node.func, ast.Name):
                if cls_name == "VoiceIOEngine" and "preedit" in fn_stack and node.func.id == "tail_utf8":
                    seen_bounds["preedit"] = True
                if cls_name == "VoiceIOEngine" and "commit" in fn_stack and node.func.id == "split_utf8":
                    seen_bounds["commit"] = True
        for child in ast.iter_child_nodes(node):
            scan(child, cls_name, fn_stack)

    scan(tree, None, ())
    assert not offenders, f"Unbounded IBus text call outside VoiceIOEngine.preedit/commit: {offenders}"
    assert seen_bounds["preedit"], "VoiceIOEngine.preedit must bound text via tail_utf8"
    assert seen_bounds["commit"], "VoiceIOEngine.commit must bound text via split_utf8"


def test_no_asyncio_wait_for():
    """Python 3.11 loses a cancellation that arrives together with the awaited
    result: the task goes on, and a conversation kept its place for good.
    `async with asyncio.timeout(...)` doesn't."""
    found = [f"{path}:{node.lineno}" for path, tree in _parsed_sources().items() for node in ast.walk(tree)
             if (isinstance(node, ast.Attribute) and node.attr == "wait_for"
                 and isinstance(node.value, ast.Name) and node.value.id == "asyncio")
             or (isinstance(node, ast.ImportFrom) and node.module == "asyncio"
                 and any(alias.name == "wait_for" for alias in node.names))]
    assert not found


def test_no_duplicate_diff_helpers_in_streaming():
    """Text-diff helpers live canonically in voiceio/display.py, never copied
    anywhere (top-level, method, or nested) in voiceio/streaming.py."""
    tree = _parsed_sources()["streaming.py"]
    defs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    forbidden = {"_common_prefix_len", "_clean_word", "_word_match_len"}
    assert not (defs & forbidden), f"Duplicate diff helpers in streaming.py: {defs & forbidden}"


# ── Exhaustive Finite-Table Proofs ──────────────────────────────────────


def test_daemon_state_partition_and_reachability_proof():
    """Universal finite-state proof over voiceio.state.ALLOWED_TRANSITIONS:
    1. IDLE, active ({RECORDING, FINALIZING}), and ERROR form an exact disjoint
       partition of DaemonState.
    2. Every DaemonState is reachable from IDLE.
    3. Every DaemonState has a finite recovery/completion path back to IDLE
       (zero absorbing trap states).
    4. Safety properties hold universally across all edges in the table.
    """
    idle = {DaemonState.IDLE}
    active = {DaemonState.RECORDING, DaemonState.FINALIZING}
    error = {DaemonState.ERROR}
    all_states = set(DaemonState)

    # Exact disjoint partition
    assert idle | active | error == all_states
    assert not (idle & active) and not (idle & error) and not (active & error)

    # Build adjacency graph directly from production ALLOWED_TRANSITIONS
    adj: dict[DaemonState, set[DaemonState]] = {s: set() for s in DaemonState}
    for (src, _ev), dst in ALLOWED_TRANSITIONS.items():
        adj[src].add(dst)

    def reachable(start: DaemonState) -> set[DaemonState]:
        seen = {start}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    # Every state is reachable from IDLE
    assert reachable(DaemonState.IDLE) == all_states
    # No trap state: IDLE is reachable from every state
    for state in DaemonState:
        assert DaemonState.IDLE in reachable(state), f"{state} cannot reach IDLE"

    # Universal edge invariants
    assert ALLOWED_TRANSITIONS[(DaemonState.RECORDING, DaemonEvent.DECODER_FAILED)] is DaemonState.RECORDING
    assert ALLOWED_TRANSITIONS[(DaemonState.ERROR, DaemonEvent.CANCEL)] is DaemonState.ERROR
    recover_sources = {src for (src, ev) in ALLOWED_TRANSITIONS if ev is DaemonEvent.RECOVER}
    assert recover_sources == {DaemonState.ERROR}
    assert ALLOWED_TRANSITIONS[(DaemonState.ERROR, DaemonEvent.RECOVER)] is DaemonState.IDLE

    # Toggle decision totality & iff RESUME exclusivity
    sm = DaemonStateMachine()
    for state in DaemonState:
        sm.state = state
        for pending in (False, True):
            action = sm.decide_toggle(has_pending_stop=pending)
            assert isinstance(action, ToggleAction)
            assert (action is ToggleAction.RESUME) == (
                state is DaemonState.RECORDING and pending is True
            )


def test_backend_chain_tables_have_no_duplicates_and_valid_names():
    """Every backend listed in typer and hotkey chain tables is unique per chain
    and constructs a backend whose `.name` matches the chain entry."""
    from voiceio.hotkeys import create_hotkey_backend
    from voiceio.platform import Platform
    from voiceio.typers import create_typer_backend

    plat = Platform(os="linux", display_server="wayland", desktop="gnome")

    typer_names: set[str] = set()
    for key, chain in typer_chain._CHAINS.items():
        assert len(chain) == len(set(chain)), f"Duplicate typer in chain {key}: {chain}"
        typer_names.update(chain)
    for name in sorted(typer_names):
        backend = create_typer_backend(name, plat)
        assert backend.name == name

    hotkey_names: set[str] = set()
    for key, chain in hotkey_chain._CHAINS.items():
        assert len(chain) == len(set(chain)), f"Duplicate hotkey in chain {key}: {chain}"
        hotkey_names.update(chain)
    for name in sorted(hotkey_names):
        backend = create_hotkey_backend(name, plat)
        assert backend.name == name
