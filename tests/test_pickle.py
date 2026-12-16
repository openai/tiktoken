import tiktoken


def test_pickle_after_reusing_special_tokens():
    import pickle

    specials = {"<|endoftext|>": 256}
    enc = tiktoken.Encoding(
        name="custom_enc",
        pat_str=".",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens=specials,
    )
    specials["<|endoftext|>"] = 257
    restored = pickle.loads(pickle.dumps(enc))
    for encoding in (enc, restored):
        assert encoding.eot_token == 256
        assert encoding.encode_single_token("<|endoftext|>") == 256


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
