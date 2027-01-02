import pytest

import tiktoken


def _byte_ranks():
    return {bytes([i]): i for i in range(256)}


def _encoding(**kwargs):
    return tiktoken.Encoding(name="vocab", pat_str=r"\S+", mergeable_ranks=_byte_ranks(), **kwargs)


def test_zero_explicit_n_vocab_is_rejected():
    with pytest.raises(ValueError, match="explicit_n_vocab is 0"):
        _encoding(special_tokens={}, explicit_n_vocab=0)


def test_explicit_n_vocab_below_the_vocabulary_is_rejected():
    with pytest.raises(ValueError, match="explicit_n_vocab is 255"):
        _encoding(special_tokens={}, explicit_n_vocab=255)


def test_explicit_n_vocab_above_the_vocabulary_is_rejected():
    with pytest.raises(ValueError, match="explicit_n_vocab is 257"):
        _encoding(special_tokens={}, explicit_n_vocab=257)


def test_matching_explicit_n_vocab_is_accepted():
    enc = _encoding(special_tokens={}, explicit_n_vocab=256)
    assert enc.max_token_value == 255


def test_omitting_explicit_n_vocab_skips_the_check():
    enc = _encoding(special_tokens={})
    assert enc.max_token_value == 255
