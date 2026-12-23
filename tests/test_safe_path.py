"""`python -m` imports from the current folder first, so voiceio started in an
unpacked download could run that folder's json.py. Every Python we start with
-m gets -P (Python 3.11+)."""
import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "voiceio"


def test_every_python_we_start_ignores_the_current_folder():
    found = 0
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.List, ast.Tuple)):
                continue
            words = [e.value if isinstance(e, ast.Constant) else ast.unparse(e) for e in node.elts]
            if words[:1] == ["sys.executable"] and "-m" in words:
                found += 1
                assert "-P" in words[:words.index("-m")], f"{path}:{node.lineno}: add -P"
    assert found >= 5


def test_the_search_for_the_system_python_ignores_the_current_folder(tmp_path, monkeypatch):
    import sys

    from voiceio import platform
    (tmp_path / "planted.py").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VOICEIO_SYSTEM_PYTHON", sys.executable)
    monkeypatch.setattr(platform, "_system_python_hits", {})
    monkeypatch.setattr(platform, "_SYSTEM_PYTHON_PATHS", ())
    assert platform.find_system_python("import json")
    assert not platform.find_system_python("import planted")
