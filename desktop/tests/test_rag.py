def test_build_context_block_includes_mitre_official_title(monkeypatch):
    from core import rag

    monkeypatch.setattr(rag.settings, "rag_level", "basic")
    monkeypatch.setattr(
        rag.vectorstore,
        "query_user_documents",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(
        rag.vectorstore,
        "query_frameworks",
        lambda *args, **kwargs: [
            {
                "metadata": {
                    "framework": "MITRE_ATTACK",
                    "control_id": "T1197",
                    "title": "BITS Jobs",
                    "version": "MITRE ATT&CK Enterprise v20.2",
                },
                "text": "Adversaries may abuse BITS jobs.",
            }
        ],
    )

    context = rag.build_context_block("test-engagement", "T1197")

    assert "T1197" in context
    assert "BITS Jobs" in context
    assert "MITRE ATT&CK Enterprise v20.2" in context
    assert "Adversaries may abuse BITS jobs." in context