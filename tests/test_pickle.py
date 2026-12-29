import tiktoken


def test_pickle():
    import pickle

    enc_old = tiktoken.get_encoding("r50k_base")
    enc_new = pickle.loads(pickle.dumps(enc_old))
    assert enc_old.encode("hello world") == enc_new.encode("hello world")

    enc_old = tiktoken.Encoding(
        name="custom_enc",
        pat_str=enc_old._pat_str,
        mergeable_ranks=enc_old._mergeable_ranks,
        special_tokens={"<|pickle|>": 100_000},
    )
    enc_new = pickle.loads(pickle.dumps(enc_old))
    assert enc_old.encode("hello world") == enc_new.encode("hello world")
    assert (
        enc_old.encode("<|pickle|>", allowed_special="all")
        == enc_new.encode("<|pickle|>", allowed_special="all")
        == [100_000]
    )


def test_pickle_after_mutating_mergeable_ranks():
    import pickle

    ranks = {bytes([i]): i for i in range(256)}
    enc = tiktoken.Encoding(
        name="custom_enc",
        pat_str=".",
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": 256},
    )
    # Mutating the caller's dict must not change the encoding, including
    # after a pickle round-trip rebuilds it from the stored ranks.
    ranks[b"a"] = 999
    ranks[b"ab"] = 1000
    restored = pickle.loads(pickle.dumps(enc))
    for encoding in (enc, restored):
        assert encoding.encode_single_token(b"a") == ord("a")
        assert encoding.max_token_value == 256
