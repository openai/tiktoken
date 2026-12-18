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


def test_existing_cache_entry_cannot_mask_a_changed_local_file(tmp_path, monkeypatch):
    # a cache entry written by an earlier release, whose bytes still match the original hash
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    path = tmp_path / "data.bin"
    old_hash = hashlib.sha256(b"old").hexdigest()
    cache_entry = cache_dir / hashlib.sha1(str(path).encode()).hexdigest()
    cache_entry.write_bytes(b"old")

    path.write_bytes(b"new")
    with pytest.raises(ValueError, match="Hash mismatch"):
        read_file_cached(str(path), old_hash)
    assert read_file_cached(str(path), hashlib.sha256(b"new").hexdigest()) == b"new"

    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_file_cached(str(path), old_hash)
    assert cache_entry.read_bytes() == b"old"
