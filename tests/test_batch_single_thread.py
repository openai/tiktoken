import tiktoken


def test_single_text_batch_does_not_start_a_thread_pool(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("a thread pool was started for a single text")

    monkeypatch.setattr(tiktoken.core, "ThreadPoolExecutor", explode)
    enc = tiktoken.get_encoding("cl100k_base")

    assert enc.encode_batch(["hello world"]) == [enc.encode("hello world")]
    assert enc.encode_ordinary_batch(["hello world"]) == [enc.encode_ordinary("hello world")]


def test_single_threaded_batch_does_not_start_a_thread_pool(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("a thread pool was started for num_threads=1")

    monkeypatch.setattr(tiktoken.core, "ThreadPoolExecutor", explode)
    enc = tiktoken.get_encoding("cl100k_base")

    assert enc.encode_batch(["a", "b"], num_threads=1) == [enc.encode("a"), enc.encode("b")]
    assert enc.encode_ordinary_batch(["a", "b"], num_threads=1) == [
        enc.encode_ordinary("a"),
        enc.encode_ordinary("b"),
    ]
