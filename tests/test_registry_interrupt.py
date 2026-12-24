"""Registry recovery after an interrupted plugin import."""

import sys
from types import SimpleNamespace

import pytest

import tiktoken
import tiktoken.registry as registry


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, RuntimeError])
@pytest.mark.parametrize("failed_module", ["first", "second"])
@pytest.mark.parametrize("entrypoint", ["get", "list"])
def test_interrupted_discovery_is_retried(monkeypatch, error_type, failed_module, entrypoint):
    monkeypatch.setattr(registry, "ENCODINGS", {})
    monkeypatch.setattr(registry, "ENCODING_CONSTRUCTORS", None)
    monkeypatch.setattr(registry, "_available_plugin_modules", lambda: ["first", "second"])
    failure = error_type("Synthetic interrupted plugin")
    should_fail = True
    imports = []

    def constructor(name):
        return lambda: dict(
            name=name,
            pat_str=r"(?s:.)",
            mergeable_ranks={bytes([value]): value for value in range(256)},
            special_tokens={},
        )

    modules = {
        "first": SimpleNamespace(
            ENCODING_CONSTRUCTORS={"first_encoding": constructor("first_encoding")}
        ),
        "second": SimpleNamespace(
            ENCODING_CONSTRUCTORS={"second_encoding": constructor("second_encoding")}
        ),
    }

    def import_module(name):
        nonlocal should_fail
        imports.append(name)
        if name == failed_module and should_fail:
            should_fail = False
            raise failure
        return modules[name]

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    invoke = (
        (lambda: registry.get_encoding("second_encoding"))
        if entrypoint == "get"
        else registry.list_encoding_names
    )
    with pytest.raises(error_type) as raised:
        invoke()
    assert raised.value is failure
    assert registry.ENCODING_CONSTRUCTORS is None
    assert registry.ENCODINGS == {}

    imports.clear()
    assert registry.list_encoding_names() == ["first_encoding", "second_encoding"]
    assert imports == ["first", "second"]
    encoding = registry.get_encoding("second_encoding")
    assert isinstance(encoding, tiktoken.Encoding)
    assert encoding.decode(encoding.encode("synthetic café")) == "synthetic café"
    assert registry.get_encoding("second_encoding") is encoding
    assert imports == ["first", "second"]


def test_repeated_interruptions_do_not_publish_partial_constructors(monkeypatch):
    monkeypatch.setattr(registry, "ENCODINGS", {})
    monkeypatch.setattr(registry, "ENCODING_CONSTRUCTORS", None)
    monkeypatch.setattr(registry, "_available_plugin_modules", lambda: ["first", "broken"])
    failure = KeyboardInterrupt("Synthetic repeated interruption")

    def import_module(name):
        if name == "broken":
            raise failure
        return SimpleNamespace(ENCODING_CONSTRUCTORS={"synthetic": lambda: {}})

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt) as raised:
            registry.list_encoding_names()
        assert raised.value is failure
        assert registry.ENCODING_CONSTRUCTORS is None


def test_retry_after_real_plugin_import_is_interrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "ENCODING_CONSTRUCTORS", None)
    monkeypatch.setattr(registry.tiktoken_ext, "__path__", [str(tmp_path)])
    first = "tiktoken_ext.a_retry_test"
    second = "tiktoken_ext.b_retry_test"
    (tmp_path / "a_retry_test.py").write_text("ENCODING_CONSTRUCTORS = {'first': dict}\n")
    (tmp_path / "b_retry_test.py").write_text(
        "from tiktoken_ext import a_retry_test\n"
        "if not hasattr(a_retry_test, 'interrupted'):\n"
        "    a_retry_test.interrupted = True\n"
        "    raise KeyboardInterrupt\n"
        "ENCODING_CONSTRUCTORS = {'second': dict}\n"
    )

    registry._available_plugin_modules.cache_clear()
    try:
        with pytest.raises(KeyboardInterrupt):
            registry.list_encoding_names()
        cached = sys.modules[first]
        assert second not in sys.modules

        assert registry.list_encoding_names() == ["first", "second"]
        assert sys.modules[first] is cached
    finally:
        registry._available_plugin_modules.cache_clear()
        for name in (first, second):
            sys.modules.pop(name, None)
            vars(registry.tiktoken_ext).pop(name.rsplit(".", 1)[1], None)
