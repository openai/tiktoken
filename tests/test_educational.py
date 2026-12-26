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


def test_encode_unicode_with_capturing_groups_matches_non_capturing():
    # "e" + combining acute, space, a CJK character, tab, "é", space
    text = "e\u0301 \u597d\t\u00e9 "
    ranks = _byte_ranks()
    control = SimpleBytePairEncoding(pat_str=r"(?:\p{L}\p{M}*)[ \t]*", mergeable_ranks=ranks)
    expected = control.encode(text, visualise=None)
    assert control.decode(expected) == text

    for pat_str in (r"(\p{L}\p{M}*)[ \t]*", r"(\p{L}\p{M}*)([ \t]*)"):
        enc = SimpleBytePairEncoding(pat_str=pat_str, mergeable_ranks=ranks)
        tokens = enc.encode(text, visualise=None)
        # Capturing groups must not change token boundaries vs. the control.
        assert tokens == expected
        assert enc.decode(tokens) == text


def test_bpe_train_unicode_with_capturing_group():
    text = "e\u0301 \u597d\t\u00e9 "
    pat_str = r"(\p{L}\p{M}*)[ \t]*"
    # The three full matches are 4, 4 and 3 bytes long, so reaching
    # 256 + 8 merges means every match was trained as a single token.
    ranks = bpe_train(data=text, vocab_size=264, pat_str=pat_str, visualise=None)
    enc = SimpleBytePairEncoding(pat_str=pat_str, mergeable_ranks=ranks)
    tokens = enc.encode(text, visualise=None)
    assert len(tokens) == 3
    assert enc.decode(tokens) == text
