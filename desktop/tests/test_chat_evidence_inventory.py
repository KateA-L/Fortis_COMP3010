
import asyncio

import pytest

from core.routers import chat as chat_module


# ---------------------------------------------------------------------------
# Evidence inventory request detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "message",
    [
        "Show me the evidence inventory",
        "Please provide the evidence register",
        "List uploaded evidence",
        "List the uploaded files",
        "Show uploaded evidence",
        "Show the evidence register",
        "What evidence has been uploaded?",
        "Which files have been uploaded?",
    ],
)
def test_detects_evidence_inventory_requests(message):
    assert chat_module._is_evidence_inventory_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "Analyse the USB device events",
        "What happened during the incident?",
        "Summarise the network activity",
        "Find evidence of unauthorised access",
    ],
)
def test_does_not_misidentify_normal_questions(message):
    assert chat_module._is_evidence_inventory_request(message) is False


# ---------------------------------------------------------------------------
# Deterministic evidence register formatting
# ---------------------------------------------------------------------------

def test_formats_evidence_register(monkeypatch):
    sample_register = [
        {
            "evidence_id": "evidence-001",
            "filename": "incident_report.txt",
            "sha256": "a" * 64,
            "chunks_indexed": 2,
            "validation_status": "VALID",
        },
        {
            "evidence_id": "evidence-002",
            "filename": "usb_events.csv",
            "sha256": "b" * 64,
            "chunks_indexed": 1,
            "validation_status": "INCOMPLETE",
        },
    ]

    monkeypatch.setattr(
        chat_module.vectorstore,
        "generate_evidence_register",
        lambda engagement_id: sample_register,
    )

    result = chat_module._format_evidence_inventory("test-engagement")

    assert "## Evidence Register" in result
    assert "evidence-001" in result
    assert "incident_report.txt" in result
    assert "a" * 64 in result
    assert "evidence-002" in result
    assert "usb_events.csv" in result
    assert "**Total evidence items:** 2" in result
    assert "**Valid:** 1 | **Incomplete:** 1 | **Inconsistent:** 0" in result


def test_empty_evidence_register(monkeypatch):
    monkeypatch.setattr(
        chat_module.vectorstore,
        "generate_evidence_register",
        lambda engagement_id: [],
    )

    result = chat_module._format_evidence_inventory("empty-engagement")

    assert result == (
        "No uploaded evidence records were found for this engagement."
    )


def test_escapes_markdown_table_delimiters(monkeypatch):
    sample_register = [
        {
            "evidence_id": "evidence-003",
            "filename": "report|draft.txt",
            "sha256": "c" * 64,
            "chunks_indexed": 1,
            "validation_status": "VALID",
        }
    ]

    monkeypatch.setattr(
        chat_module.vectorstore,
        "generate_evidence_register",
        lambda engagement_id: sample_register,
    )

    result = chat_module._format_evidence_inventory("test-engagement")

    assert r"report\|draft.txt" in result


# ---------------------------------------------------------------------------
# Non-streaming chat endpoint
# ---------------------------------------------------------------------------

def test_chat_endpoint_returns_inventory_without_rag(monkeypatch):
    sample_register = [
        {
            "evidence_id": "evidence-001",
            "filename": "incident_report.txt",
            "sha256": "a" * 64,
            "chunks_indexed": 1,
            "validation_status": "VALID",
        }
    ]

    # Prevent the test from accessing or modifying the real engagement store.
    monkeypatch.setattr(
        chat_module,
        "_require_engagement",
        lambda engagement_id: None,
    )

    # Supply a controlled evidence register.
    monkeypatch.setattr(
        chat_module.vectorstore,
        "generate_evidence_register",
        lambda engagement_id: sample_register,
    )

    # Record whether the normal RAG path is accidentally invoked.
    rag_calls = []

    def unexpected_rag_call(*args, **kwargs):
        rag_calls.append((args, kwargs))
        raise AssertionError("RAG should not run for an evidence inventory request")

    monkeypatch.setattr(
        chat_module.rag,
        "build_chat_messages",
        unexpected_rag_call,
    )

    async def fake_persist(*args, **kwargs):
        return None

    monkeypatch.setattr(
        chat_module,
        "_persist_turn",
        fake_persist,
    )

    request = chat_module.ChatRequest(
        engagement_id="test-engagement",
        message="Please show the evidence register",
    )

    result = asyncio.run(chat_module.chat_endpoint(request))

    assert "reply" in result
    assert "evidence-001" in result["reply"]
    assert "incident_report.txt" in result["reply"]
    assert rag_calls == []


# ---------------------------------------------------------------------------
# Streaming chat endpoint
# ---------------------------------------------------------------------------

def test_streaming_chat_endpoint_returns_inventory_without_rag(monkeypatch):
    sample_register = [
        {
            "evidence_id": "evidence-004",
            "filename": "usb_events.csv",
            "sha256": "d" * 64,
            "chunks_indexed": 1,
            "validation_status": "VALID",
        }
    ]

    monkeypatch.setattr(
        chat_module,
        "_require_engagement",
        lambda engagement_id: None,
    )

    monkeypatch.setattr(
        chat_module.vectorstore,
        "generate_evidence_register",
        lambda engagement_id: sample_register,
    )

    def unexpected_rag_call(*args, **kwargs):
        raise AssertionError("RAG should not run for an evidence inventory request")

    monkeypatch.setattr(
        chat_module.rag,
        "build_chat_messages",
        unexpected_rag_call,
    )

    async def fake_persist(*args, **kwargs):
        return None

    monkeypatch.setattr(
        chat_module,
        "_persist_turn",
        fake_persist,
    )

    request = chat_module.ChatRequest(
        engagement_id="test-engagement",
        message="Show uploaded evidence",
    )

    response = asyncio.run(chat_module.chat_stream_endpoint(request))

    assert response.media_type == "text/plain"

    async def read_response():
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(
                chunk.decode() if isinstance(chunk, bytes) else chunk
            )
        return "".join(chunks)

    body = asyncio.run(read_response())

    assert "evidence-004" in body
    assert "usb_events.csv" in body


# ---------------------------------------------------------------------------
# Normal chat continues to use the existing RAG workflow
# ---------------------------------------------------------------------------

def test_normal_chat_still_uses_rag(monkeypatch):
    rag_calls = []

    monkeypatch.setattr(
        chat_module,
        "_require_engagement",
        lambda engagement_id: None,
    )

    async def fake_condense(*args, **kwargs):
        return "condensed investigation question"

    monkeypatch.setattr(
        chat_module,
        "condense_query",
        fake_condense,
    )

    def fake_build_messages(*args, **kwargs):
        rag_calls.append((args, kwargs))
        return [{"role": "user", "content": "Test question"}]

    monkeypatch.setattr(
        chat_module.rag,
        "build_chat_messages",
        fake_build_messages,
    )

    async def fake_chat(messages):
        return "Normal RAG response"

    monkeypatch.setattr(
        chat_module,
        "chat",
        fake_chat,
    )

    async def fake_persist(*args, **kwargs):
        return None

    monkeypatch.setattr(
        chat_module,
        "_persist_turn",
        fake_persist,
    )

    request = chat_module.ChatRequest(
        engagement_id="test-engagement",
        message="What happened during the incident?",
    )

    result = asyncio.run(chat_module.chat_endpoint(request))

    assert result == {"reply": "Normal RAG response"}
    assert len(rag_calls) == 1
