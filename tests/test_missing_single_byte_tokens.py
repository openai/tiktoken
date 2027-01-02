import pytest

import tiktoken


def test_encoder_without_single_byte_tokens_is_rejected():
    with pytest.raises(ValueError, match="missing tokens for"):
        tiktoken.Encoding(
            name="incomplete",
            pat_str=r"'s|'t|\s+|\S",
            mergeable_ranks={b"ab": 0, b"abc": 1},
            special_tokens={},
        )


def test_complete_byte_encoder_is_accepted():
    mergeable_ranks = {bytes([i]): i for i in range(256)}
    mergeable_ranks[b"ab"] = 256
    enc = tiktoken.Encoding(
        name="complete",
        pat_str=r"'s|'t|\s+|\S+",
        mergeable_ranks=mergeable_ranks,
        special_tokens={},
    )

    assert enc.encode_ordinary("ab") == [256]
