import builtins

import pytest

from tiktoken import _educational


def test_training_reads_utf8_source(tmp_path, monkeypatch):
    source = tmp_path / "example.py"
    source.write_bytes("# café".encode("utf-8"))
    monkeypatch.setattr(_educational, "__file__", str(source))

    def open_with_ascii_default(path, *, encoding="ascii"):
        return builtins.open(path, encoding=encoding)

    monkeypatch.setattr(_educational, "open", open_with_ascii_default, raising=False)

    class ReachedTraining(Exception):
        pass

    def check_corpus(data, **kwargs):
        assert data == "# café"
        raise ReachedTraining

    monkeypatch.setattr(_educational.SimpleBytePairEncoding, "train", staticmethod(check_corpus))
    with pytest.raises(ReachedTraining):
        _educational.train_simple_encoding()
