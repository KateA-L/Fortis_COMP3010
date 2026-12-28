
import uuid
from typing import Any, List, Dict, Optional
import chromadb
import re
from chromadb.config import Settings as ChromaSettings
from .config import settings
from . import bm25 as bm25_index
from .embeddings import embed_texts, embed_query


# Initialise the persistent ChromaDB client.
# The database is stored locally using the configured persistence directory.
_client = chromadb.PersistentClient(
    path=settings.chroma_persist_dir,
    settings=ChromaSettings(anonymized_telemetry=False),
)


# Define the collections used to store uploaded documents and security frameworks.
USER_DOCS_COLLECTION = "user_documents"
FRAMEWORKS_COLLECTION = "security_frameworks"


# Retrieve the existing collections or create them if they do not exist.
_user_docs = _client.get_or_create_collection(USER_DOCS_COLLECTION)
_frameworks = _client.get_or_create_collection(FRAMEWORKS_COLLECTION)


def add_user_document_chunks(
    engagement_id: str,
    filename: str,
    chunks: List[str],
    evidence_id: Optional[str] = None,
    sha256: Optional[str] = None,
) -> int:
    """
    Add uploaded document chunks to the user document collection.

    Each chunk is stored with its engagement and filename information,
    together with an evidence identifier and SHA-256 hash. This allows
    retrieved chunks to retain a reference to the original uploaded file.

    Args:
        engagement_id: Identifier of the engagement receiving the evidence.
        filename: Display filename of the uploaded document.
        chunks: Extracted and processed document text chunks.
        evidence_id: Unique identifier assigned to the uploaded evidence.
        sha256: SHA-256 digest calculated from the original uploaded file.

    Returns:
        Number of chunks successfully added to the collection.
    """
    # Do not attempt to index a document if no chunks were generated.
    if not chunks:
        return 0

    # Generate a unique database ID for each chunk.
    # The random suffix helps prevent collisions when the same file is
    # uploaded more than once within an engagement.
    ids = [
        f"{engagement_id}::{filename}::{i}::{uuid.uuid4().hex[:8]}"
        for i in range(len(chunks))
    ]

    # Store metadata alongside every document chunk.
    # The evidence ID identifies the original upload, while the SHA-256
    # digest provides an integrity reference for the uploaded file.
    metadatas = []

    for i in range(len(chunks)):
        metadata = {
            "engagement_id": engagement_id,
            "filename": filename,
            "chunk_index": i,
        }

        # Only add provenance fields when actual values are supplied.
        # ChromaDB does not accept None as a metadata value.
        if evidence_id is not None:
            metadata["evidence_id"] = evidence_id

        if sha256 is not None:
            metadata["sha256"] = sha256

        metadatas.append(metadata)

    # Generate vector embeddings for semantic document retrieval.
    embeddings = embed_texts(chunks)

    # Store the chunk text, embeddings and associated metadata in ChromaDB.
    _user_docs.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    # Mark the BM25 index as dirty so it can refresh its indexed documents.
    bm25_index.mark_dirty(USER_DOCS_COLLECTION)

    return len(chunks)


def query_user_documents(
    engagement_id: str,
    query: str,
    top_k: int
) -> List[Dict]:
    """
    Search uploaded document chunks using semantic similarity.

    Results are restricted to the specified engagement so that evidence
    from different investigations is not mixed together.
    """
    result = _user_docs.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where={"engagement_id": engagement_id},
    )

    # Convert the ChromaDB response into a consistent result structure.
    return _flatten(result)


def query_frameworks(
    query: str,
    top_k: int,
    framework: Optional[str] = None
) -> List[Dict]:
    """
    Search the stored security framework collection.

    An optional framework filter can restrict retrieval to a particular
    framework, such as NIST CSF or OWASP.
    """
    where = {"framework": framework} if framework else None

    result = _frameworks.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where=where,
    )

    return _flatten(result)


def seed_framework_chunks(
    framework: str,
    chunks: List[Dict[str, str]],
    force: bool = False
) -> None:
    """
    Seed the framework collection with built-in framework content.

    Chunks must contain at least an ID and text value.
    Optional metadata such as title, version and source URL is retained
    to support transparency and citation in generated reports.

    If force=True, existing entries for the framework are replaced.
    This is useful when loading verbatim official text over built-in
    paraphrased framework content.
    """
    if not chunks:
        return

    # Check whether content for this framework has already been loaded.
    existing = _frameworks.get(where={"framework": framework})

    if existing["ids"]:
        if not force:
            return  # already seeded, leave as-is

        # Remove existing entries before inserting replacement content.
        _frameworks.delete(ids=existing["ids"])

    # Create unique identifiers and extract the text to be embedded.
    ids = [f"{framework}::{c['id']}" for c in chunks]
    texts = [c["text"] for c in chunks]

    # Prepare metadata for each framework chunk.
    metadatas = []

    for c in chunks:
        meta = {
            "framework": framework,
            "control_id": c["id"],
            "source_type": "built_in",
        }

        # Preserve optional framework information where it is available.
        for optional_key in (
            "title",
            "version",
            "source_url",
            "function",
            "category",
        ):
            if c.get(optional_key):
                meta[optional_key] = c[optional_key]

        metadatas.append(meta)

    # Generate embeddings and store the framework content.
    embeddings = embed_texts(texts)

    _frameworks.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    # Refresh the BM25 index after adding framework content.
    bm25_index.mark_dirty(FRAMEWORKS_COLLECTION)


def load_verbatim_framework_document(
    framework: str,
    source_name: str,
    chunks: List[str]
) -> int:
    """
    Load an official security framework document into the framework collection.

    This supports ingestion of user-supplied official standards, such as
    NIST, OWASP or CIS documents, replacing built-in paraphrased content
    for the specified framework.

    See app/frameworks/loader.py for the framework loading process.
    """
    if not chunks:
        return 0

    # Remove existing entries for this framework before loading the
    # replacement verbatim content.
    existing = _frameworks.get(where={"framework": framework})

    if existing["ids"]:
        _frameworks.delete(ids=existing["ids"])

    # Generate unique IDs for each chunk of the official document.
    ids = [
        f"{framework}::verbatim::{i}::{uuid.uuid4().hex[:8]}"
        for i in range(len(chunks))
    ]

    # Identify the framework, source document and chunk position.
    metadatas = [
        {
            "framework": framework,
            "control_id": f"{source_name} chunk {i}",
            "source_type": "verbatim_official",
            "source_name": source_name,
        }
        for i in range(len(chunks))
    ]

    # Generate embeddings and store the official framework content.
    embeddings = embed_texts(chunks)

    _frameworks.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    # Mark the framework index for refresh.
    bm25_index.mark_dirty(FRAMEWORKS_COLLECTION)

    return len(chunks)


def get_document_chunks(
    engagement_id: str,
    filename: str
) -> List[str]:
    """
    Return all chunks for one uploaded file in their original order.

    This is used by the map-reduce analysis pass to process a full
    document rather than relying only on a similarity-search subset.
    """

    # Retrieve chunks belonging to the requested engagement and filename.
    result = _user_docs.get(where={"$and": [
        {"engagement_id": engagement_id},
        {"filename": filename}
    ]})

    # Restore the original chunk order using the stored chunk index.
    pairs = sorted(
        zip(result["metadatas"], result["documents"]),
        key=lambda p: p[0]["chunk_index"],
    )

    return [text for _, text in pairs]


def get_document_chunks_with_metadata(
    engagement_id: str,
    filename: str
) -> List[Dict[str, Any]]:
    """
    Return all chunks for one uploaded file in their original order,
    together with their metadata.
    """

    # Retrieve chunks belonging to the requested engagement and filename.
    result = _user_docs.get(where={"$and": [
        {"engagement_id": engagement_id},
        {"filename": filename}
    ]})

    # Sort by chunk index to restore original order.
    sorted_pairs = sorted(
        zip(result["metadatas"], result["documents"]),
        key=lambda p: p[0]["chunk_index"],
    )

    # Return both text and metadata for each chunk.
    return [
        {
            "text": text,
            "metadata": meta
        }
        for meta, text in sorted_pairs
    ]

def generate_evidence_register(engagement_id: str) -> List[Dict[str, Any]]:
    """
    Build a deterministic evidence register from stored ChromaDB metadata.

    Evidence IDs identify uploads. ChromaDB chunk IDs preserve the identity
    of records whose evidence ID is missing.
    """
    result = _user_docs.get(
        where={"engagement_id": engagement_id},
        include=["metadatas"],
    )

    chunk_ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []

    groups = {}
    unresolved = []

    for chunk_id, metadata in zip(chunk_ids, metadatas):
        metadata = metadata or {}
        evidence_id = metadata.get("evidence_id")

        if not isinstance(evidence_id, str) or not evidence_id.strip():
            unresolved.append({
                "evidence_id": None,
                "filename": metadata.get("filename"),
                "sha256": metadata.get("sha256"),
                "chunks_indexed": 1,
                "validation_status": "INCOMPLETE",
                "validation_details": [
                    "Evidence ID is missing.",
                    f"Unresolved ChromaDB chunk ID: {chunk_id}",
                ],
            })
            continue

        groups.setdefault(evidence_id, []).append({
            "chunk_id": chunk_id,
            "metadata": metadata,
        })

    register = []

    for evidence_id, records in groups.items():
        details = []
        filenames = {
            r["metadata"].get("filename")
            for r in records
            if isinstance(r["metadata"].get("filename"), str)
            and r["metadata"]["filename"].strip()
        }
        hashes = {
            r["metadata"].get("sha256")
            for r in records
            if isinstance(r["metadata"].get("sha256"), str)
            and r["metadata"]["sha256"].strip()
        }

        if any(
            not isinstance(r["metadata"].get("filename"), str)
            or not r["metadata"]["filename"].strip()
            for r in records
        ):
            details.append("Filename missing from one or more chunks.")

        if any(
            not isinstance(r["metadata"].get("sha256"), str)
            or not r["metadata"]["sha256"].strip()
            for r in records
        ):
            details.append("SHA-256 missing from one or more chunks.")

        if len(filenames) > 1:
            details.append("Conflicting filenames for this evidence ID.")

        if len(hashes) > 1:
            details.append("Conflicting SHA-256 values for this evidence ID.")

        if any(
            not isinstance(r["metadata"].get("sha256"), str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", r["metadata"]["sha256"])
            for r in records
        ):
            details.append("One or more SHA-256 values are not valid 64-character hexadecimal hashes.")

        indexes = [
            r["metadata"].get("chunk_index")
            for r in records
        ]

        valid_indexes = [
            i for i in indexes
            if isinstance(i, int) and not isinstance(i, bool) and i >= 0
        ]

        if len(valid_indexes) != len(indexes):
            details.append("Missing or invalid chunk indexes.")

        if len(set(valid_indexes)) != len(valid_indexes):
            details.append("Duplicate chunk indexes.")

        if (
            len(valid_indexes) == len(indexes)
            and len(set(valid_indexes)) == len(valid_indexes)
            and set(valid_indexes) != set(range(len(records)))
        ):
            details.append("Chunk indexes are not contiguous from zero.")

        if any("missing" in d.lower() for d in details):
            status = "INCOMPLETE"
        elif details:
            status = "INCONSISTENT"
        else:
            status = "VALID"

        register.append({
            "evidence_id": evidence_id,
            "filename": next(iter(filenames)) if len(filenames) == 1 else None,
            "sha256": next(iter(hashes)) if len(hashes) == 1 else None,
            "filenames": sorted(filenames),
            "sha256_values": sorted(hashes),
            "chunks_indexed": len(records),
            "validation_status": status,
            "validation_details": details,
        })

    register.extend(unresolved)

    return sorted(
        register,
        key=lambda item: (
            item["filename"] or "",
            item["evidence_id"] or "",
        ),
    )

def list_engagement_files(engagement_id: str) -> List[str]:
    """
    Return the distinct uploaded filenames associated with an engagement.

    This allows the application to display which documents have been
    uploaded for the selected investigation.
    """

    result = _user_docs.get(where={"engagement_id": engagement_id})

    # Multiple chunks can belong to the same file, so return unique names.
    return sorted({m["filename"] for m in result["metadatas"]})


def clear_engagement(engagement_id: str) -> None:
    """
    Remove all indexed user documents associated with an engagement.

    This clears the corresponding document chunks from ChromaDB and
    marks the BM25 index for refresh.
    """

    # Retrieve the IDs of all chunks belonging to this engagement.
    ids = _user_docs.get(where={"engagement_id": engagement_id})["ids"]

    if ids:
        # Delete the document chunks and invalidate the BM25 index.
        _user_docs.delete(ids=ids)
        bm25_index.mark_dirty(USER_DOCS_COLLECTION)


def _rrf_fuse(
    dense_hits: List[Dict],
    bm25_hits: List[Dict],
    top_k: int,
    k: int
) -> List[Dict]:
    """
    Combine dense and BM25 retrieval results using Reciprocal Rank Fusion.

    Results are matched using their text and metadata because dense
    retrieval results do not carry ChromaDB document IDs.
    """

    def _key(hit: Dict):
        # Build a stable identity from the text and associated metadata.
        return (
            hit["text"],
            tuple(sorted((hit["metadata"] or {}).items()))
        )

    fused = {}

    # Add dense retrieval results and their reciprocal rank scores.
    for rank, hit in enumerate(dense_hits, start=1):
        fused.setdefault(
            _key(hit),
            {"hit": hit, "score": 0.0}
        )
        fused[_key(hit)]["score"] += 1.0 / (k + rank)

    # Add BM25 results to the same ranking structure.
    for rank, hit in enumerate(bm25_hits, start=1):
        fused.setdefault(
            _key(hit),
            {"hit": hit, "score": 0.0}
        )
        fused[_key(hit)]["score"] += 1.0 / (k + rank)

    # Sort by combined score and return the highest-ranked results.
    ranked = sorted(
        fused.values(),
        key=lambda entry: entry["score"],
        reverse=True
    )

    return [entry["hit"] for entry in ranked[:top_k]]


def query_user_documents_hybrid(
    engagement_id: str,
    query: str,
    top_k: int,
    candidate_multiplier: int = 4
) -> List[Dict]:
    """
    Perform hybrid retrieval against uploaded engagement documents.

    Dense semantic search is combined with BM25 keyword search using
    Reciprocal Rank Fusion. Both retrieval methods are restricted to
    the same engagement.
    """

    # Retrieve a larger candidate set from dense semantic search.
    dense = query_user_documents(
        engagement_id,
        query,
        top_k * candidate_multiplier
    )

    # Provide BM25 with the engagement-specific document collection.
    def _getter():
        return _user_docs.get(where={"engagement_id": engagement_id})

    # Retrieve keyword-based results, applying the same engagement filter.
    bm25_hits = bm25_index.search(
        USER_DOCS_COLLECTION,
        engagement_id,
        _getter,
        query,
        top_k * candidate_multiplier,
        where_pred=lambda meta: (meta or {}).get("engagement_id") == engagement_id,
    )

    # Combine semantic and keyword results into one ranked list.
    return _rrf_fuse(dense, bm25_hits, top_k, settings.bm25_rrf_k)


def query_frameworks_hybrid(
    query: str,
    top_k: int,
    candidate_multiplier: int = 4,
    framework: Optional[str] = None
) -> List[Dict]:
    """
    Perform hybrid retrieval against the security framework collection.

    Dense semantic retrieval is combined with BM25 keyword retrieval.
    An optional framework filter is applied to both methods.
    """

    # Retrieve semantic matches from the framework collection.
    dense = query_frameworks(
        query,
        top_k * candidate_multiplier,
        framework=framework
    )

    # Apply the optional framework filter to BM25 results.
    def _pred(meta) -> bool:
        return framework is None or (meta or {}).get("framework") == framework

    # Retrieve all framework metadata for keyword-based search.
    def _getter():
        return _frameworks.get()

    bm25_hits = bm25_index.search(
        FRAMEWORKS_COLLECTION,
        framework or "_all",
        _getter,
        query,
        top_k * candidate_multiplier,
        where_pred=_pred,
    )

    # Fuse the two result lists and return the highest-ranked matches.
    return _rrf_fuse(dense, bm25_hits, top_k, settings.bm25_rrf_k)


def _flatten(result: Dict) -> List[Dict]:
    """
    Convert a ChromaDB query response into a consistent list of results.

    Each returned item contains the document text, its metadata and
    its distance score. This structure is used by the retrieval functions.
    """

    out = []

    # Extract the first query's documents and metadata.
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]

    # Distances may not be present in every ChromaDB response.
    # Use None when no distance values are supplied.
    dists = (
        result.get("distances", [[]])[0]
        if result.get("distances")
        else [None] * len(docs)
    )

    # Assemble each result into a consistent dictionary structure.
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({
            "text": doc,
            "metadata": meta,
            "distance": dist
        })

    return out
