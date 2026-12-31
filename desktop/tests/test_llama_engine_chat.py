
"""Regression tests for the llama engine's chat() handling.

Tests cover default and explicit max_tokens values, native JSON mode,
JSON extraction and reasoning-fence removal. No real model is loaded;
plain asyncio.run is used without an async pytest plugin.
"""

import asyncio

import pytest

import engine.llama_engine as llama_engine


THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"


class _FakeLLM:
    def __init__(self, record: list):
        self._record = record

    def create_chat_completion(
        self,
        messages,
        max_tokens,
        temperature,
        stop,
        stream=False,
        **kwargs,
    ):
        self._record.append(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": stream,
                **kwargs,
            }
        )
        return {"choices": [{"message": {"content": "ok"}}]}


@pytest.fixture
def fake_model(monkeypatch):
    record = []
    monkeypatch.setattr(llama_engine, "ensure_loaded", lambda: None)
    monkeypatch.setattr(
        llama_engine,
        "_STATE",
        {"model": _FakeLLM(record), "path": "fake.gguf"},
    )
    return record


def test_default_plain_chat_uses_2048(fake_model):
    asyncio.run(
        llama_engine.chat([{"role": "user", "content": "hi"}])
    )
    assert fake_model[0]["max_tokens"] == 2048


def test_default_json_mode_uses_3072(fake_model):
    asyncio.run(
        llama_engine.chat(
            [{"role": "user", "content": "hi"}],
            json_mode=True,
        )
    )
    assert fake_model[0]["max_tokens"] == 3072


def test_explicit_max_tokens_is_passed_through(fake_model):
    asyncio.run(
        llama_engine.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=512,
        )
    )
    assert fake_model[0]["max_tokens"] == 512


def test_explicit_max_tokens_zero_is_respected_not_defaulted(fake_model):
    asyncio.run(
        llama_engine.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=0,
        )
    )
    assert fake_model[0]["max_tokens"] == 0


def test_json_mode_requests_native_json_output(fake_model):
    asyncio.run(
        llama_engine.chat(
            [{"role": "user", "content": "hi"}],
            json_mode=True,
        )
    )
    assert fake_model[0]["response_format"] == {"type": "json_object"}


def test_plain_chat_does_not_request_native_json_output(fake_model):
    asyncio.run(
        llama_engine.chat([{"role": "user", "content": "hi"}])
    )
    assert "response_format" not in fake_model[0]


def test_json_mode_content_is_extracted(fake_model):
    payload = "Sure! ```json\n" + '{"ok": true}' + "\n```"

    class _JsonLLM:
        def create_chat_completion(
            self,
            messages,
            max_tokens,
            temperature,
            stop,
            stream=False,
            **kwargs,
        ):
            return {"choices": [{"message": {"content": payload}}]}

    llama_engine._STATE["model"] = _JsonLLM()

    out = asyncio.run(
        llama_engine.chat(
            [{"role": "user", "content": "hi"}],
            json_mode=True,
        )
    )

    assert out == '{"ok": true}'


def test_reasoning_fences_are_stripped(fake_model):
    payload = (
        THINK_OPEN
        + " pondering hard "
        + THINK_CLOSE
        + "\nThe answer is 42."
    )

    class _ReasoningLLM:
        def create_chat_completion(
            self,
            messages,
            max_tokens,
            temperature,
            stop,
            stream=False,
            **kwargs,
        ):
            return {"choices": [{"message": {"content": payload}}]}

    llama_engine._STATE["model"] = _ReasoningLLM()

    out = asyncio.run(
        llama_engine.chat([{"role": "user", "content": "hi"}])
    )

    assert out == "The answer is 42."
