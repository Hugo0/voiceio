"""The texts paste-last still has to type (voiceio/untyped.py)."""
from __future__ import annotations

from voiceio.untyped import Untyped


def test_a_refused_text_is_typed_alone_and_the_others_after_it():
    u = Untyped()
    u.keep((2.0, 1), "second")
    u.keep((1.0, 1), "first")
    u.refuse("hunter2")
    assert u.waiting() == ("hunter2", {})
    u.was_pasted(*u.waiting())
    text, texts = u.waiting()
    assert text == "first\n\nsecond"
    u.was_pasted(text, texts)
    assert u.waiting() == ("", {}) and u.pasted == {(1.0, 1), (2.0, 1)}


def test_what_was_recovered_in_full_meanwhile_stays():
    u = Untyped()
    u.keep((1.0, 1), "half")
    asked = u.waiting()
    u.keep((1.0, 1), "half and the rest")
    u.was_pasted(*asked)
    assert u.waiting()[0] == "half and the rest"


def test_the_user_is_told_once_and_only_of_what_is_still_missing():
    u = Untyped()
    assert u.tell() is None
    u.keep((1.0, 1), "a")
    u.withhold(True)
    u.withhold(False)
    assert u.tell() is True and u.tell() is None
    u.withhold(True)
    u.was_pasted(*u.waiting())
    assert u.tell() is None
    u.withhold(False)
    assert u.tell() is False    # not the part of the one before
