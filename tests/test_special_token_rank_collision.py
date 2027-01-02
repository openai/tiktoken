import pytest

import tiktoken


def test_special_token_cannot_reuse_a_vocabulary_id():
    mergeable_ranks = {bytes([i]): i for i in range(256)}

    with pytest.raises(ValueError, match="already used by a mergeable rank"):
        tiktoken.Encoding(
            name="collision",
            pat_str=r"'s|'t|\s+|\S",
            mergeable_ranks=mergeable_ranks,
            special_tokens={"<x>": 5},
        )


def test_special_token_above_the_vocabulary_is_fine():
    mergeable_ranks = {bytes([i]): i for i in range(256)}
    enc = tiktoken.Encoding(
        name="no-collision",
        pat_str=r"'s|'t|\s+|\S",
        mergeable_ranks=mergeable_ranks,
        special_tokens={"<x>": 256},
    )

    assert enc.encode("<x>", allowed_special="all") == [256]
    assert enc.decode([256]) == "<x>"
