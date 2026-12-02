import subprocess
import sys

import tiktoken


def test_encoding_for_model():
    enc = tiktoken.encoding_for_model("gpt2")
    assert enc.name == "gpt2"
    enc = tiktoken.encoding_for_model("text-davinci-003")
    assert enc.name == "p50k_base"
    enc = tiktoken.encoding_for_model("text-davinci-edit-001")
    assert enc.name == "p50k_edit"
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo-0301")
    assert enc.name == "cl100k_base"
    enc = tiktoken.encoding_for_model("gpt-4")
    assert enc.name == "cl100k_base"
    enc = tiktoken.encoding_for_model("gpt-4o")
    assert enc.name == "o200k_base"
    enc = tiktoken.encoding_for_model("gpt-oss-120b")
    assert enc.name == "o200k_harmony"


def test_optional_blobfile_dependency():
    prog = """
import tiktoken
import sys
assert "blobfile" not in sys.modules
"""
    subprocess.check_call([sys.executable, "-c", prog])


def test_read_file_http_default_timeout(monkeypatch):
    from unittest.mock import MagicMock

    import requests
    from tiktoken.load import read_file

    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        resp = MagicMock()
        resp.content = b"abc"
        return resp

    monkeypatch.setattr(requests, "get", fake_get)
    assert read_file("https://example.com/cl100k_base.tiktoken") == b"abc"
    assert captured["kwargs"]["timeout"] == 30.0

    assert read_file("https://example.com/cl100k_base.tiktoken", timeout=5.0) == b"abc"
    assert captured["kwargs"]["timeout"] == 5.0
