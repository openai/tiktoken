import base64
import hashlib

import pytest

from tiktoken.load import load_tiktoken_bpe, read_file_cached


def _write_vocab(path, tokens):
    with open(path, "wb") as f:
        for i, token in enumerate(tokens):
            f.write(base64.b64encode(token) + b" " + str(i).encode() + b"\n")


def test_local_vocab_is_not_served_from_the_download_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    path = str(tmp_path / "my_vocab.tiktoken")

    _write_vocab(path, [b"a", b"b"])
    assert load_tiktoken_bpe(path) == {b"a": 0, b"b": 1}

    _write_vocab(path, [b"a", b"b", b"ab"])
    assert load_tiktoken_bpe(path) == {b"a": 0, b"b": 1, b"ab": 2}
    assert not cache_dir.exists()


def test_local_file_still_checks_expected_hash(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"hello")

    good = hashlib.sha256(b"hello").hexdigest()
    assert read_file_cached(str(path), good) == b"hello"
    with pytest.raises(ValueError, match="Hash mismatch"):
        read_file_cached(str(path), "0" * 64)
