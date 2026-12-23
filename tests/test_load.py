import pytest

from tiktoken.load import load_tiktoken_bpe


@pytest.mark.parametrize("separator", [b"\n", b"\r\n", b"\r"])
@pytest.mark.parametrize("trailing_separator", [False, True])
def test_load_tiktoken_bpe(tmp_path, separator, trailing_separator):
    path = tmp_path / "vocab.tiktoken"
    contents = separator.join([b"", b"YQ== 0", b"", b"Yg== 1", b"YQ== 2"])
    path.write_bytes(contents + (separator if trailing_separator else b""))
    assert load_tiktoken_bpe(str(path)) == {b"a": 2, b"b": 1}


@pytest.mark.parametrize("separator", [b"\n", b"\r\n", b"\r"])
@pytest.mark.parametrize("bad_line", [b" ", b"YQ==", b"YQ== invalid"])
def test_load_tiktoken_bpe_invalid_line(tmp_path, separator, bad_line):
    path = tmp_path / "vocab.tiktoken"
    path.write_bytes(separator.join([b"YQ== 0", bad_line, b""]))
    with pytest.raises(ValueError) as exc_info:
        load_tiktoken_bpe(str(path))
    assert str(exc_info.value) == f"Error parsing line {bad_line!r} in {path}"
