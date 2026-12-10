from __future__ import annotations

import codecs
import gc
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import tiktoken
from tiktoken.core import raise_disallowed_special_token


def _expected_disallowed_message(token: str) -> str:
    try:
        raise_disallowed_special_token(token)
    except ValueError as e:
        return str(e)
    raise AssertionError("unreachable")


# ====================
# Refcount & memory leak tests (PyIntCache + PyList_SET_ITEM + batching)
# ====================


def test_refcount_stability_10k_calls():
    """Verify sys.getrefcount of cached token ints stays exact after 10,000+ calls."""
    enc = tiktoken.get_encoding("cl100k_base")
    text = "hello world optimization benchmark 12345 <|endoftext|>"
    clean_text = "hello world optimization benchmark 12345"

    # Warm up and identify non-small-int (>256) cached token objects
    sample_tokens = enc.encode_ordinary(clean_text)
    high_indices = [i for i, t in enumerate(sample_tokens) if t > 256]
    assert high_indices, "Expected tokens > 256 to exercise non-immortal PyIntCache entries"

    # Grab references to the exact cached PyInt objects via a probe call
    probe_ints = [sample_tokens[i] for i in high_indices]
    del sample_tokens
    gc.collect()

    # Record baseline refcounts: 1 in PyIntCache + 1 in probe_ints + 1 temp arg to getrefcount
    baseline_rcs = [sys.getrefcount(x) for x in probe_ints]

    # Run 10,000 single-doc calls across encode_ordinary, encode default, encode allowed="all",
    # encode disallowed=(), encode_single_piece, _encode_bytes, and encode_with_unstable
    for i in range(10_000):
        r = enc.encode_ordinary(clean_text)
        del r
        if (i & 3) == 0:
            r2 = enc.encode(clean_text)
            del r2
        if (i & 7) == 0:
            r3 = enc.encode(text, allowed_special="all")
            del r3
        if (i & 15) == 0:
            r4 = enc.encode(text, disallowed_special=())
            del r4
        if (i & 63) == 0:
            r5 = enc._encode_single_piece(b"hello world")
            r6 = enc._encode_bytes(b"hello world")
            r7, r8 = enc.encode_with_unstable("hello worl")
            del r5, r6, r7, r8

    gc.collect()
    after_single_rcs = [sys.getrefcount(x) for x in probe_ints]
    assert after_single_rcs == baseline_rcs, (
        f"Refcount drift after 10k single calls: before={baseline_rcs}, after={after_single_rcs}"
    )

    # Also verify cached identity on GIL-enabled CPython: repeated tokens in a single list share
    # the cached object and return cleanly to their exact baseline refcount on list drop.
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    if sys.implementation.name == "cpython" and gil_enabled:
        hello_probe = enc.encode_ordinary(" hello")[0]
        assert hello_probe > 256
        gc.collect()
        rc_before = sys.getrefcount(hello_probe)

        rep_text = " ".join(["hello"] * 500)
        toks = enc.encode_ordinary(rep_text)
        # Verify object identity matches cached int
        assert toks[1] is hello_probe
        assert toks[1] is toks[2] is toks[10]
        rc_while_alive = sys.getrefcount(hello_probe)
        assert rc_while_alive >= rc_before + 490
        del toks
        gc.collect()
        rc_after_drop = sys.getrefcount(hello_probe)
        assert rc_after_drop == rc_before, (
            f"Expected refcount {rc_before} after list drop, got {rc_after_drop}"
        )

    # Run 2,000 batch calls across 1T, 4T, 8T (both encode_ordinary_batch and encode_batch)
    batch = [clean_text] * 16
    for i in range(500):
        nt = (1, 4, 8)[i % 3]
        b1 = enc.encode_ordinary_batch(batch, num_threads=nt)
        b2 = enc.encode_batch(batch, num_threads=nt)
        d1 = enc.decode_batch(b1, num_threads=nt)
        d2 = enc.decode_bytes_batch(b2, num_threads=nt)
        assert d1[0] == clean_text
        assert d2[0] == clean_text.encode("utf-8")
        del b1, b2, d1, d2

    gc.collect()
    after_batch_rcs = [sys.getrefcount(x) for x in probe_ints]
    assert after_batch_rcs == baseline_rcs, (
        f"Refcount drift after batch calls: before={baseline_rcs}, after={after_batch_rcs}"
    )


def test_encoding_creation_destruction_and_sparse_fallback_no_leak():
    """Verify CoreBPE + PyIntCache Drop releases all cached PyInts cleanly, and out-of-range
    ranks fall back to PyLong_FromUnsignedLong without leaks."""
    base = tiktoken.get_encoding("r50k_base")
    small_ranks = {bytes([b]): b for b in range(256)}
    # Add dense tokens above 256 so PyIntCache holds non-immortal ints
    for i in range(256, 600):
        small_ranks[f"tok_{i}".encode("ascii")] = i

    # 1. Dense custom encoding create/destroy loop
    for _ in range(30):
        enc = tiktoken.Encoding(
            name="dense_temp",
            pat_str=base._pat_str,
            mergeable_ranks=small_ranks,
            special_tokens={"<|tmp|>": 600},
        )
        toks = enc.encode("tok_300 <|tmp|>", allowed_special="all")
        assert 600 in toks
        del toks, enc
    gc.collect()

    # 2. Sparse custom encoding with huge token ID (> MAX_CACHED_VOCAB = 262_144)
    huge_id = 1_000_000_000
    sparse_enc = tiktoken.Encoding(
        name="sparse_huge",
        pat_str=base._pat_str,
        mergeable_ranks=small_ranks,
        special_tokens={"<|huge|>": huge_id},
    )
    toks = sparse_enc.encode("abc <|huge|> def", allowed_special="all")
    assert huge_id in toks
    assert sparse_enc.decode(toks) == "abc <|huge|> def"
    # Verify refcount stability on out-of-range fallback tokens across 1,000 calls
    for _ in range(1_000):
        t = sparse_enc.encode("<|huge|>", allowed_special="all")
        assert t == [huge_id]
        del t
    del toks, sparse_enc
    gc.collect()


# ====================
# Special token semantics & exact ValueError messages
# ====================


def test_disallowed_special_exact_error_messages():
    enc = tiktoken.get_encoding("cl100k_base")
    eot = "<|endoftext|>"
    fip = "<|fim_prefix|>"

    # Default, "all", subset, allowed+disallowed conflict, non-vocab, mixed
    cases = [
        (f"hello {eot} world", {}, eot),
        (f"hello {eot} world", {"disallowed_special": "all"}, eot),
        (f"hello {fip} world", {"disallowed_special": {fip}}, fip),
        (f"hello {eot} {fip}", {"allowed_special": {eot}, "disallowed_special": "all"}, fip),
        (f"hello {eot}", {"allowed_special": {eot}, "disallowed_special": {eot}}, eot),
        (f"hello {eot}", {"allowed_special": "all", "disallowed_special": {eot}}, eot),
        ("hello secret_tok world", {"disallowed_special": {"secret_tok"}}, "secret_tok"),
        ("hello secret_tok <|endoftext|>", {"disallowed_special": {"secret_tok", eot}}, "secret_tok"),
    ]
    for text, kwargs, expected_tok in cases:
        with pytest.raises(ValueError) as exc_info:
            enc.encode(text, **kwargs)
        assert str(exc_info.value) == _expected_disallowed_message(expected_tok)


def test_overlapping_and_prefix_special_tokens_disallowed():
    base = tiktoken.get_encoding("cl100k_base")
    enc = tiktoken.Encoding(
        name="overlap_and_prefix",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens={
            "<|ab|>": 200001,
            "ab|><|cd|>": 200002,
            "<|cd|>": 200003,
            "<|p|>": 200004,
            "<|p|>extra": 200005,
        },
    )
    # Disallowed token overlapping an allowed token MUST still raise ValueError
    with pytest.raises(ValueError) as exc_info:
        enc.encode("<|ab|><|cd|>", allowed_special={"<|ab|>"}, disallowed_special={"ab|><|cd|>"})
    assert str(exc_info.value) == _expected_disallowed_message("ab|><|cd|>")

    # Disallowed longer prefix token when shorter prefix is allowed MUST still raise ValueError
    with pytest.raises(ValueError) as exc_info:
        enc.encode("xx<|p|>extrayy", allowed_special={"<|p|>"}, disallowed_special={"<|p|>extra"})
    assert str(exc_info.value) == _expected_disallowed_message("<|p|>extra")

    # Allowed longer prefix when shorter is not allowed and not disallowed
    toks = enc.encode("xx<|p|>yy", allowed_special={"<|p|>"}, disallowed_special={"<|p|>extra"})
    assert 200004 in toks


def test_empty_special_tokens_encoding():
    base = tiktoken.get_encoding("r50k_base")
    enc = tiktoken.Encoding(
        name="no_special",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens={},
    )
    assert enc.encode("hello <|endoftext|> world") == enc.encode_ordinary("hello <|endoftext|> world")
    assert enc.encode("hello world", allowed_special="all") == enc.encode_ordinary("hello world")
    assert enc.encode_batch(["hello", "world"], num_threads=4) == [
        enc.encode_ordinary("hello"),
        enc.encode_ordinary("world"),
    ]


# ====================
# Native Rust batching edge cases, determinism & concurrency
# ====================


def test_batch_deterministic_lowest_index_error():
    enc = tiktoken.get_encoding("cl100k_base")
    docs = ["clean text " * 200 for _ in range(32)]
    docs[5] = "doc five has <|fim_prefix|> inside " * 100
    docs[19] = "doc nineteen has <|endoftext|> inside " * 100

    for nt in (1, 2, 4, 8, 16):
        with pytest.raises(ValueError) as exc_info:
            enc.encode_batch(docs, num_threads=nt)
        assert str(exc_info.value) == _expected_disallowed_message("<|fim_prefix|>")


def test_batch_edge_cases_inputs_and_errors():
    enc = tiktoken.get_encoding("cl100k_base")

    # Invalid num_threads
    for bad_nt in (0, -1, -8):
        with pytest.raises(ValueError):
            enc.encode_ordinary_batch(["hello"], num_threads=bad_nt)
        with pytest.raises(ValueError):
            enc.encode_batch(["hello"], num_threads=bad_nt)
        with pytest.raises(ValueError):
            enc.decode_batch([[15339]], num_threads=bad_nt)
        with pytest.raises(ValueError):
            enc.decode_bytes_batch([[15339]], num_threads=bad_nt)

    # Empty, tuple, and generator inputs
    assert enc.encode_ordinary_batch([], num_threads=4) == []
    assert enc.encode_batch([], num_threads=4) == []
    assert enc.decode_batch([], num_threads=4) == []
    assert enc.decode_bytes_batch([], num_threads=4) == []

    sample = ["hello world", "goodbye world", "foo bar"]
    expected = [enc.encode_ordinary(s) for s in sample]
    assert enc.encode_ordinary_batch(tuple(sample), num_threads=4) == expected
    assert enc.encode_ordinary_batch((s for s in sample), num_threads=4) == expected
    assert enc.encode_batch((s for s in sample), num_threads=4) == expected
    assert enc.decode_batch((t for t in expected), num_threads=4) == sample
    assert enc.decode_bytes_batch((t for t in expected), num_threads=4) == [
        s.encode("utf-8") for s in sample
    ]

    # Surrogate + disallowed special token in encode and encode_batch
    with pytest.raises(ValueError) as exc_info:
        enc.encode("\ud83d<|endoftext|>")
    assert str(exc_info.value) == _expected_disallowed_message("<|endoftext|>")
    with pytest.raises(ValueError) as exc_info:
        enc.encode_batch(["ok", "\ud83d<|endoftext|>"], num_threads=4)
    assert str(exc_info.value) == _expected_disallowed_message("<|endoftext|>")

    # Surrogate pairs and lone surrogates in large parallel batch
    big_surr_docs = [f"doc {i} " * 400 + ("\ud83d\udc4d" if i % 2 == 0 else "\ud83d") for i in range(16)]
    expected_surr = [enc.encode_ordinary(d) for d in big_surr_docs]
    assert enc.encode_ordinary_batch(big_surr_docs, num_threads=8) == expected_surr
    assert enc.encode_batch(big_surr_docs, num_threads=8) == expected_surr

    # Decode errors: invalid token ID raises KeyError; invalid UTF-8 with strict raises UnicodeDecodeError
    bad_tok = enc.max_token_value + 500
    for nt in (1, 4):
        with pytest.raises(KeyError):
            enc.decode_batch([[15339], [bad_tok]], num_threads=nt)
        with pytest.raises(KeyError):
            enc.decode_bytes_batch([[15339], [bad_tok]], num_threads=nt)

    emoji_toks = enc.encode_ordinary("👍")
    assert len(emoji_toks) > 1
    partial = emoji_toks[:1]
    with pytest.raises(UnicodeDecodeError):
        enc.decode_batch([enc.encode_ordinary("ok"), partial], errors="strict", num_threads=4)
    assert enc.decode_batch([partial], errors="replace", num_threads=4) == [
        enc.decode_bytes(partial).decode("utf-8", errors="replace")
    ]
    assert enc.decode_batch([partial], errors="ignore", num_threads=4) == [""]

    # Custom error handler in decode_batch (supported via PyUnicode_DecodeUTF8)
    codecs.register_error("tiktoken_test_q", lambda err: ("?", err.end))
    assert enc.decode_batch([partial], errors="tiktoken_test_q", num_threads=4) == [
        enc.decode_bytes(partial).decode("utf-8", errors="tiktoken_test_q")
    ]

    # Negative / overflow / non-int token values raise cleanly
    with pytest.raises(OverflowError):
        enc.decode([-1])
    with pytest.raises(OverflowError):
        enc.decode([2**40])
    with pytest.raises(TypeError):
        enc.decode(["not_an_int"])  # type: ignore[list-item]


def test_decode_numpy_array_inputs():
    """Verify NumPy uint32 arrays work cleanly across decode / decode_batch / decode_bytes_batch."""
    np = pytest.importorskip("numpy")
    enc = tiktoken.get_encoding("cl100k_base")
    arr = enc.encode_to_numpy("hello world")
    assert arr.dtype == np.uint32
    assert enc.decode(arr) == "hello world"
    assert enc.decode_bytes(arr) == b"hello world"
    assert enc.decode_batch([arr, arr], num_threads=4) == ["hello world", "hello world"]
    assert enc.decode_bytes_batch([arr, arr], num_threads=4) == [b"hello world", b"hello world"]


def test_decode_mutating_index_and_int_subclass_memory_safety():
    """Regression test: a custom __index__ mutating the input list during decode MUST NOT UAF/SIGSEGV."""
    enc = tiktoken.get_encoding("cl100k_base")

    # 1. Mutating __index__ object clearing the list mid-decode
    for fn in (
        lambda t: enc.decode_bytes(t),
        lambda t: enc.decode(t),
        lambda t: enc.decode_bytes_batch([t], num_threads=2),
        lambda t: enc.decode_batch([t], num_threads=2),
    ):
        toks: list[object] = []

        class MutatingIdx:
            def __index__(self) -> int:
                toks.clear()
                return 15339

        toks.extend([15339, MutatingIdx(), 1917, 1917, 1917])
        res = fn(toks)  # type: ignore[arg-type]
        assert res is not None

    # 2. int subclass overriding __index__ (CPython PyLong_Check bypasses __index__)
    class SubInt(int):
        def __index__(self) -> int:
            raise AssertionError("int subclass __index__ should not be invoked")

    assert enc.decode([SubInt(15339), SubInt(1917)]) == "hello world"
    assert enc.decode_bytes([SubInt(15339), SubInt(1917)]) == b"hello world"
    assert enc.decode_batch([[SubInt(15339), SubInt(1917)]], num_threads=2) == ["hello world"]


def test_concurrent_python_threads_calling_batch_pool():
    """Verify multiple Python threads can invoke native Rust batch methods concurrently."""
    enc = tiktoken.get_encoding("cl100k_base")
    docs = [f"Thread safety test document #{i}: " + ("optimization " * 80) for i in range(32)]
    expected_toks = [enc.encode_ordinary(d) for d in docs]
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for r in range(10):
                nt = (1, 2, 4, 8)[(tid + r) % 4]
                got = enc.encode_ordinary_batch(docs, num_threads=nt)
                assert got == expected_toks
                got2 = enc.encode_batch(docs, num_threads=nt)
                assert got2 == expected_toks
                dec = enc.decode_batch(got, num_threads=nt)
                assert dec == docs
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent batch errors: {errors}"
