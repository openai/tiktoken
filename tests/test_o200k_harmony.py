import tiktoken


def test_every_special_token_has_its_own_id():
    encoding = tiktoken.get_encoding("o200k_harmony")

    values = list(encoding._special_tokens.values())

    assert len(values) == len(set(values))


def test_endofprompt_round_trips():
    encoding = tiktoken.get_encoding("o200k_harmony")

    tokens = encoding.encode("<|endofprompt|>", allowed_special="all")

    assert encoding.decode(tokens) == "<|endofprompt|>"
