"""The word check compares what was meant with what a listener heard, so spelling differences must not count."""

from speechdock.speech_text import normalize, word_error_rate


def test_numbers_and_symbols_are_read_the_way_they_are_spoken():
    assert normalize("In 2024, the 10 GB file") == normalize("in twenty twenty four the ten gigabytes file")
    assert normalize("It's 68 degrees") == normalize("it is sixty eight degrees")
    assert normalize("three point five") == normalize("3.5")
    assert normalize("50%") == normalize("fifty percent")
    assert normalize("1,200 items") == normalize("one thousand two hundred items")
    assert normalize("the 3rd") == normalize("the third")


def test_punctuation_contractions_titles_and_compounds_are_ignored():
    assert normalize("Don't stop \u2014 health-care!") == normalize("do not stop health care")
    assert normalize("Mr. Brown") == normalize("mister brown")
    assert normalize("I\u2019m here") == normalize("I am here")


def test_word_error_rate_counts_a_wrong_missing_or_extra_word():
    assert word_error_rate("the front door is locked", "The front door is locked.") == 0
    assert word_error_rate("a b c d", "a x c d") == 0.25
    assert word_error_rate("hello world", "hello") == 0.5
    assert word_error_rate("the front door is locked", "the front door is locked well") == 0.2  # one extra word at the end
    assert word_error_rate("", "") == 1.0  # nothing to compare against never counts as a pass
    assert word_error_rate("!!!", "hello") == 1.0
    assert word_error_rate("hello", "") == 1.0


def test_only_english_text_is_accepted_and_text_without_words_is_not_text():
    from speechdock.speech_text import unsupported
    assert unsupported("Good morning. Breakfast is served at 7:30, caf\u00e9 \u2013 naive r\u00e9sum\u00e9.") is None
    assert unsupported("\u4eca\u5929\u5929\u6c23\u5f88\u597d\u3002") is not None  # Chinese: the model is only checked for English
    assert unsupported("Hello \u4e16\u754c") is not None
    assert unsupported("!!! ... ???") is not None and unsupported("   ") is not None


def test_the_real_pairs_a_perfect_clip_was_wrongly_marked_down_for():
    # found with the real model: each pair is the text and what the speech-to-text model heard for a correct clip
    assert word_error_rate("An 8-billion-parameter model.", "An eight billion parameter model.") == 0
    assert word_error_rate("It scored 3.40 on the test.", "It scored three point four on the test.") == 0
    assert word_error_rate("Your neighbours came.", "Your neighbors came.") == 0
    assert word_error_rate("Her favourites and behaviours.", "Her favorites and behaviors.") == 0
    assert normalize("1.5 million") == normalize("one point five million") and normalize("2 thousand") == normalize("two thousand")
    assert word_error_rate("It scored 3.40.", "It scored three point five.") > 0  # a different number is still an error
