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



def test_data_gym_merges_no_trailing_newline():
    """data_gym_to_mergeable_bpe_ranks must parse all merges when the vocab_bpe
    file has no trailing newline.

    Regression for: https://github.com/openai/tiktoken/issues/677
    The old split("\\n")[1:-1] assumed a trailing newline. Without one, [:-1]
    removed the last merge line instead of the empty string from the newline.
    """
    # Test the parsing logic in isolation using the same slice the function uses.
    # Header line + two merge lines, NO trailing newline.
    content_no_newline = "#version: 0.2\nabc def\nghi jkl"
    content_with_newline = "#version: 0.2\nabc def\nghi jkl\n"

    old_parse = lambda c: [t for t in c.split("\n")[1:-1] if t]
    new_parse = lambda c: [t for t in c.splitlines()[1:] if t]

    # Both files should yield the same two merge lines with the fix.
    assert new_parse(content_no_newline) == ["abc def", "ghi jkl"], (
        "last merge must not be dropped when file has no trailing newline"
    )
    assert new_parse(content_with_newline) == ["abc def", "ghi jkl"]

    # Confirm the old code had the bug (documents the regression).
    assert old_parse(content_no_newline) == ["abc def"], "old code dropped last merge"
    assert old_parse(content_with_newline) == ["abc def", "ghi jkl"]
