import pytest

from voiceio import llm_prompts


@pytest.mark.parametrize("name", [n for n in dir(llm_prompts) if n.startswith("PROMPT_")])
def test_every_prompt_keeps_the_language(name):
    assert llm_prompts.KEEP_LANGUAGE in getattr(llm_prompts, name)
