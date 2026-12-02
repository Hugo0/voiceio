"""Tests for LLM post-processing via Ollama."""
from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from voiceio.config import LLMConfig
from voiceio.llm import LLMProcessor, _strip_echo


def _make_processor(**kwargs) -> LLMProcessor:
    defaults = {"enabled": True, "model": "phi3:mini", "base_url": "http://localhost:11434"}
    defaults.update(kwargs)
    return LLMProcessor(LLMConfig(**defaults))


def _reply(text: str) -> dict:
    """An OpenAI-compatible chat completion, as Ollama's /v1 returns it."""
    return {"choices": [{"message": {"content": text}}]}


def _mock_response(data: dict) -> MagicMock:
    """Create a mock urllib response with JSON body."""
    body = json.dumps(data).encode()
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


class TestProcess:
    @patch("voiceio.llm_api._post_json")
    def test_success(self, mock_post):
        mock_post.return_value = _reply("The sky is blue.")
        proc = _make_processor()
        result = proc.process("the skys is blue")
        assert result == "The sky is blue."

    @patch("voiceio.llm_api._post_json")
    def test_log_never_contains_the_words(self, mock_post, caplog):
        mock_post.return_value = _reply("My secret plan.")
        with caplog.at_level("DEBUG", logger="voiceio.llm"):
            assert _make_processor().process("my secrit plan") == "My secret plan."
        assert "secr" not in caplog.text and "chars" in caplog.text

    @patch("urllib.request.urlopen")
    def test_timeout_returns_original(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.URLError("timed out")
        proc = _make_processor()
        result = proc.process("hello world")
        assert result == "hello world"

    @patch("urllib.request.urlopen")
    def test_connection_error_returns_original(self, mock_urlopen):
        mock_urlopen.side_effect = ConnectionRefusedError("refused")
        proc = _make_processor()
        result = proc.process("hello world")
        assert result == "hello world"

    @patch("voiceio.llm_api._post_json")
    def test_hallucination_too_long(self, mock_post):
        mock_post.return_value = _reply("x " * 500)  # way longer than input
        proc = _make_processor()
        result = proc.process("short text")
        assert result == "short text"

    @patch("voiceio.llm_api._post_json")
    def test_hallucination_too_short(self, mock_post):
        mock_post.return_value = _reply("x")
        proc = _make_processor()
        original = "this is a much longer piece of text that should not shrink to one char"
        result = proc.process(original)
        assert result == original

    @patch("voiceio.llm_api._post_json")
    def test_empty_response_returns_original(self, mock_post):
        mock_post.return_value = _reply("")
        proc = _make_processor()
        result = proc.process("hello world")
        assert result == "hello world"

    def test_empty_passthrough(self):
        proc = _make_processor()
        assert proc.process("") == ""
        assert proc.process("   ") == "   "

    @patch("voiceio.llm_api._post_json")
    def test_prompt_echo_stripped(self, mock_post):
        mock_post.return_value = _reply("Here is the corrected text: The sky is blue.")
        proc = _make_processor()
        result = proc.process("the skys is blue")
        assert result == "The sky is blue."

    @patch("voiceio.llm_api._post_json")
    def test_quoted_response_stripped(self, mock_post):
        mock_post.return_value = _reply('"The sky is blue."')
        proc = _make_processor()
        result = proc.process("the skys is blue")
        assert result == "The sky is blue."


class TestIsAvailable:
    @patch("urllib.request.urlopen")
    def test_running_with_model(self, mock_urlopen):
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "phi3:mini"}, {"name": "llama3.2:1b"}]}
        )
        proc = _make_processor(model="phi3:mini")
        assert proc.is_available() is True

    @patch("urllib.request.urlopen")
    def test_running_model_not_found(self, mock_urlopen):
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "llama3.2:1b"}]}
        )
        proc = _make_processor(model="phi3:mini")
        assert proc.is_available() is False

    @patch("urllib.request.urlopen")
    def test_not_running(self, mock_urlopen):
        mock_urlopen.side_effect = ConnectionRefusedError("refused")
        proc = _make_processor()
        assert proc.is_available() is False

    @patch("urllib.request.urlopen")
    def test_caches_result(self, mock_urlopen):
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "phi3:mini"}]}
        )
        proc = _make_processor(model="phi3:mini")
        proc.is_available()
        proc.is_available()
        assert mock_urlopen.call_count == 1

    @patch("urllib.request.urlopen")
    def test_auto_select_first_model(self, mock_urlopen):
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "mistral:7b"}, {"name": "phi3:mini"}]}
        )
        proc = _make_processor(model="")
        assert proc.is_available() is True
        assert proc._model == "mistral:7b"

    @patch("urllib.request.urlopen")
    def test_model_matches_with_tag(self, mock_urlopen):
        """Model 'phi3' should match 'phi3:latest' from Ollama."""
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "phi3:latest"}]}
        )
        proc = _make_processor(model="phi3")
        assert proc.is_available() is True


class TestListModels:
    @patch("urllib.request.urlopen")
    def test_returns_model_names(self, mock_urlopen):
        mock_urlopen.return_value = _mock_response(
            {"models": [{"name": "phi3:mini"}, {"name": "mistral:7b"}]}
        )
        proc = _make_processor()
        assert proc.list_models() == ["phi3:mini", "mistral:7b"]

    @patch("urllib.request.urlopen")
    def test_returns_empty_on_error(self, mock_urlopen):
        mock_urlopen.side_effect = ConnectionRefusedError("refused")
        proc = _make_processor()
        assert proc.list_models() == []


class TestStripEcho:
    def test_here_is_prefix(self):
        assert _strip_echo("Here is the corrected text: Hello.") == "Hello."

    def test_corrected_text_prefix(self):
        assert _strip_echo("Corrected text: Hello.") == "Hello."

    def test_quoted_response(self):
        assert _strip_echo('"Hello world."') == "Hello world."

    def test_no_echo(self):
        assert _strip_echo("Hello world.") == "Hello world."


class TestModesAndPrompts:
    @patch("voiceio.llm_api._post_json")
    def test_ramble_mode_uses_ramble_prompt_and_allows_condensation(self, mock_post):
        original = (
            "um so basically I was thinking we should meet at 3 pm "
            "actually no wait let's make it 4 pm instead"
        )
        edited = "Let's meet at 4 pm."
        mock_post.return_value = _reply(edited)
        proc = _make_processor(mode="ramble")
        assert proc.describe_mode() == "ramble"
        assert proc.process(original) == edited
        sent_messages = mock_post.call_args[0][2]["messages"]
        assert "self-corrections" in sent_messages[0]["content"].lower()

    @patch("voiceio.llm_api._post_json")
    def test_ramble_mode_rejects_refusal(self, mock_post):
        mock_post.return_value = _reply("I'm sorry, I cannot assist with that.")
        proc = _make_processor(mode="ramble")
        original = "please check why the server crashed at midnight"
        assert proc.process(original) == original

    @patch("voiceio.llm_api._post_json")
    def test_custom_prompt_file_and_context(self, mock_post, tmp_path):
        pfile = tmp_path / "ollama_prompt.txt"
        pfile.write_text("Summarize into one crisp sentence.", encoding="utf-8")
        mock_post.return_value = _reply("Ship v1.19 today.")
        proc = _make_processor(prompt_file=str(pfile))
        proc.set_context(vocabulary="voiceio, Parakeet", recent=["last note"], title="Slack")
        assert proc.process("we should ship voiceio 1.19 today after tests pass") == "Ship v1.19 today."
        sent_messages = mock_post.call_args[0][2]["messages"]
        assert sent_messages[0]["content"] == "Summarize into one crisp sentence."
        assert "voiceio, Parakeet" in sent_messages[1]["content"]
        assert "Active window: Slack" in sent_messages[1]["content"]


def test_cli_config_prompt_command(capsys, tmp_path, monkeypatch):
    import argparse
    from voiceio.cli.configcmd import cmd_prompt
    from voiceio.llm_prompts import PROMPT_RAMBLE

    cmd_prompt(argparse.Namespace(preset="ramble"))
    assert capsys.readouterr().out.strip() == PROMPT_RAMBLE.strip()

    from voiceio import config as cfgmod
    monkeypatch.setattr(cfgmod, "CONFIG_PATH", tmp_path / "config.toml")
    cmd_prompt(argparse.Namespace(preset=None))
    out = capsys.readouterr().out
    assert "[postcorrect]" in out and "[llm]" in out


class TestIntegration:
    """Integration tests requiring a running Ollama instance. Skipped by default."""

    @pytest.fixture(autouse=True)
    def _require_ollama(self):
        proc = _make_processor(model="")
        if not proc.is_available():
            pytest.skip("Ollama not running")
        self.proc = proc

    def test_real_correction(self):
        result = self.proc.process("the skys is blue and the grass are green")
        # Should fix at least "skys" → "sky" or "sky's" and "are" → "is"
        assert "sky" in result.lower()
        assert result != "the skys is blue and the grass are green"

    def test_real_latency(self):
        import time
        t0 = time.monotonic()
        self.proc.process("hello world how are you doing today")
        elapsed = time.monotonic() - t0
        assert elapsed < 10.0  # generous timeout

    def test_real_idempotency(self):
        first = self.proc.process("The sky is blue and the grass is green.")
        second = self.proc.process(first)
        # LLM may introduce minor variations; check they're at least close
        assert len(second) > 0
        # Length ratio should be stable (not hallucinating)
        ratio = len(second) / len(first)
        assert 0.8 < ratio < 1.2
