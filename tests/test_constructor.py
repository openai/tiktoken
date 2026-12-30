import pytest

from tiktoken import Encoding


@pytest.mark.parametrize("size", [0, 255, 257])
def test_explicit_vocab_size_must_match(size):
    ranks = {bytes([i]): i for i in range(256)}
    with pytest.raises(AssertionError):
        Encoding("bytes", pat_str=r"(?s).", mergeable_ranks=ranks, special_tokens={}, explicit_n_vocab=size)


@pytest.mark.parametrize("size", [None, 256])
def test_matching_or_unspecified_vocab_size(size):
    ranks = {bytes([i]): i for i in range(256)}
    encoding = Encoding("bytes", pat_str=r"(?s).", mergeable_ranks=ranks, special_tokens={}, explicit_n_vocab=size)
    assert encoding.n_vocab == 256
    assert encoding.decode(encoding.encode("abc")) == "abc"
