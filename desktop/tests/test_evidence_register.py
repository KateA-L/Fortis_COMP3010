import pytest

from core import vectorstore


VALID_HASH = "a" * 64


class FakeCollection:
    def __init__(self, ids=None, metadatas=None):
        self.ids = ids or []
        self.metadatas = metadatas or []
        self.last_where = None

    def get(self, where=None, include=None):
        self.last_where = where
        return {
            "ids": self.ids,
            "metadatas": self.metadatas,
        }


@pytest.fixture
def fake_collection(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(vectorstore, "_user_docs", collection)
    return collection


def record(eid, filename="report.txt", sha256=VALID_HASH, index=0):
    metadata = {"engagement_id": "test", "chunk_index": index}

    if eid is not None:
        metadata["evidence_id"] = eid
    if filename is not None:
        metadata["filename"] = filename
    if sha256 is not None:
        metadata["sha256"] = sha256

    return metadata


def test_one_file_one_chunk(fake_collection):
    fake_collection.ids = ["chunk-1"]
    fake_collection.metadatas = [record("evidence-1")]

    result = vectorstore.generate_evidence_register("test")

    assert len(result) == 1
    assert result[0]["chunks_indexed"] == 1
    assert result[0]["validation_status"] == "VALID"


def test_one_file_multiple_chunks(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", index=0),
        record("evidence-1", index=1),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert len(result) == 1
    assert result[0]["chunks_indexed"] == 2
    assert result[0]["validation_status"] == "VALID"


def test_same_filename_different_evidence_ids(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", filename="same.txt"),
        record("evidence-2", filename="same.txt"),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert len(result) == 2
    assert {item["evidence_id"] for item in result} == {
        "evidence-1", "evidence-2"
    }


def test_missing_evidence_id_is_retained(fake_collection):
    fake_collection.ids = ["orphan-chunk"]
    fake_collection.metadatas = [record(None)]

    result = vectorstore.generate_evidence_register("test")

    assert len(result) == 1
    assert result[0]["evidence_id"] is None
    assert result[0]["validation_status"] == "INCOMPLETE"
    assert "orphan-chunk" in result[0]["validation_details"][1]


def test_missing_filename(fake_collection):
    fake_collection.ids = ["chunk-1"]
    fake_collection.metadatas = [
        record("evidence-1", filename=None)
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["validation_status"] == "INCOMPLETE"


def test_missing_hash(fake_collection):
    fake_collection.ids = ["chunk-1"]
    fake_collection.metadatas = [
        record("evidence-1", sha256=None)
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["validation_status"] == "INCOMPLETE"


def test_conflicting_hashes(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", index=0),
        record("evidence-1", sha256="b" * 64, index=1),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["validation_status"] == "INCONSISTENT"
    assert "Conflicting SHA-256 values for this evidence ID." in (
        result[0]["validation_details"]
    )


def test_conflicting_filenames(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", filename="first.txt", index=0),
        record("evidence-1", filename="second.txt", index=1),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["validation_status"] == "INCONSISTENT"
    assert result[0]["filename"] is None
    assert len(result[0]["filenames"]) == 2


def test_duplicate_chunk_indexes(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", index=0),
        record("evidence-1", index=0),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["chunks_indexed"] == 2
    assert result[0]["validation_status"] == "INCONSISTENT"


def test_non_contiguous_chunk_indexes(fake_collection):
    fake_collection.ids = ["chunk-1", "chunk-2"]
    fake_collection.metadatas = [
        record("evidence-1", index=0),
        record("evidence-1", index=2),
    ]

    result = vectorstore.generate_evidence_register("test")

    assert result[0]["validation_status"] == "INCONSISTENT"
    assert "Chunk indexes are not contiguous from zero." in (
        result[0]["validation_details"]
    )


def test_empty_engagement(fake_collection):
    result = vectorstore.generate_evidence_register("test")

    assert result == []
    assert fake_collection.last_where == {"engagement_id": "test"}