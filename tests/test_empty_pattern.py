import tiktoken


def test_pattern_that_matches_the_empty_string_does_not_panic():
    mergeable_ranks = {bytes([i]): i for i in range(256)}
    enc = tiktoken.Encoding(
        name="empty-pattern",
        pat_str="",
        mergeable_ranks=mergeable_ranks,
        special_tokens={},
    )

    assert enc.encode_ordinary("hi") == []
