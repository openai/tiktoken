from tiktoken._educational import SimpleBytePairEncoding, bpe_train


def _byte_ranks():
    return {bytes([i]): i for i in range(256)}


def test_encode_with_capturing_group_preserves_full_match():
    enc = SimpleBytePairEncoding(pat_str=r"([a-z]+)\s*", mergeable_ranks=_byte_ranks())
    tokens = enc.encode("abc def ", visualise=None)
    assert enc.decode(tokens) == "abc def "


def test_encode_with_multiple_capturing_groups():
    enc = SimpleBytePairEncoding(pat_str=r"([a-z]+)(\s*)", mergeable_ranks=_byte_ranks())
    tokens = enc.encode("abc def ", visualise=None)
    assert enc.decode(tokens) == "abc def "


def test_encode_with_non_capturing_group_still_works():
    enc = SimpleBytePairEncoding(pat_str=r"(?:[a-z]+)\s*", mergeable_ranks=_byte_ranks())
    tokens = enc.encode("abc def ", visualise=None)
    assert enc.decode(tokens) == "abc def "


def test_bpe_train_with_capturing_group():
    ranks = bpe_train(
        data="hello world " * 100, vocab_size=265, pat_str=r"([a-z]+)\s*", visualise=None
    )
    # Full matches (including trailing whitespace) must be used for training,
    # so a token containing the space after "hello" is learned.
    assert b"hello " in ranks
    enc = SimpleBytePairEncoding(pat_str=r"([a-z]+)\s*", mergeable_ranks=ranks)
    assert enc.decode(enc.encode("hello world ", visualise=None)) == "hello world "
