import hashlib

import pytest

import tiktoken.load


@pytest.fixture
def sha1_that_needs_usedforsecurity_false(monkeypatch):
    # Mimics an OpenSSL that blocks SHA-1, such as some FIPS-hardened builds.
    real_sha1 = hashlib.sha1

    def sha1(*args, usedforsecurity=True, **kwargs):
        if usedforsecurity:
            raise ValueError("[digital envelope routines] unsupported")
        return real_sha1(*args, usedforsecurity=False, **kwargs)

    monkeypatch.setattr(hashlib, "sha1", sha1)


def test_read_file_cached_finds_a_cached_file_without_a_security_grade_sha1(
    sha1_that_needs_usedforsecurity_false, monkeypatch, tmp_path
):
    blobpath = "https://example.com/vocab.tiktoken"
    cache_key = hashlib.sha1(blobpath.encode(), usedforsecurity=False).hexdigest()
    (tmp_path / cache_key).write_bytes(b"cached vocab")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))

    assert tiktoken.load.read_file_cached(blobpath) == b"cached vocab"
