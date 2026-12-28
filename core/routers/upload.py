
import os
import re
import uuid
import hashlib

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from ..config import settings
from ..ingestion import extract_text, chunk_text_enriched
from .. import vectorstore, store


# Create the upload router.
# All endpoints in this router use the /upload URL prefix.
router = APIRouter(prefix="/upload", tags=["upload"])

# Maximum permitted upload size, in megabytes.
MAX_FILE_SIZE_MB = 40

# Remove control characters from filenames to prevent unsafe filenames.
_FILENAME_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

# Limit filename length to avoid excessively long filesystem paths.
_MAX_FILENAME_LENGTH = 120


def _clean_filename(name: str) -> str:
    """
    Clean an uploaded filename using the existing store utility.

    This helps ensure that filenames are handled consistently
    throughout the application.
    """
    return store.clean(name or "")


def _safe_disk_filename(name: str) -> str:
    """
    Prepare a filename for safe storage on disk.

    Removes directory components, control characters and excessive
    filename length. A fallback name is used if the result is empty.
    """
    base = os.path.basename((name or "").replace("\\", "/"))
    base = _FILENAME_CONTROL_CHARS_RE.sub("", base).strip()
    return base[:_MAX_FILENAME_LENGTH] or "upload.bin"


@router.post("")
async def upload_file(
    file: UploadFile = File(...),
    engagement_id: str = Form(...)
):
    """
    Upload and process an evidence file for a specific engagement.

    The handler:
    1. Checks that the engagement exists.
    2. Reads the uploaded file and checks its size.
    3. Generates a unique evidence ID and SHA-256 hash.
    4. Saves the file to the upload directory.
    5. Extracts text and divides it into searchable chunks.
    6. Stores the chunks with their evidence provenance metadata.
    7. Returns upload and evidence identification details.
    """

    # Confirm that the engagement exists before accepting the upload.
    if not store.get_engagement(engagement_id):
        raise HTTPException(
            404,
            f"Engagement '{engagement_id}' not found."
        )

    # Read the original uploaded file into memory.
    contents = await file.read()

    # Calculate the upload size and reject files exceeding the limit.
    size_mb = len(contents) / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            413,
            f"File exceeds {MAX_FILE_SIZE_MB}MB limit ({size_mb:.1f}MB)."
        )

    # Generate a unique identifier for this uploaded evidence item.
    # Calculate SHA-256 from the original uploaded bytes so the digest
    # represents the file as received, before text extraction.
    evidence_id = str(uuid.uuid4())
    sha256_hash = hashlib.sha256(contents).hexdigest()

    # Create a safe disk filename using the evidence ID as a prefix.
    # This helps distinguish uploaded files with identical filenames.
    safe_name = (
        f"{evidence_id[:8]}_"
        f"{_safe_disk_filename(_clean_filename(file.filename))}"
    )

    # Construct the destination path and save the original file.
    save_path = os.path.join(settings.upload_dir, safe_name)

    with open(save_path, "wb") as f:
        f.write(contents)

    # Extract searchable text from the saved evidence file.
    # Different file formats are handled by the ingestion module.
    try:
        text = extract_text(save_path)

    except ValueError as e:
        raise HTTPException(400, str(e))

    except Exception as e:
        raise HTTPException(
            400,
            f"Could not parse file: {type(e).__name__}: {e}"
        )

    # Reject files that do not contain extractable text.
    # This can occur with scanned or image-only documents.
    if not text.strip():
        raise HTTPException(
            422,
            "No extractable text found in file. "
            "The file may be scanned or image-only."
        )

    # Keep the original filename as the display name.
    # This is used to identify the evidence in the application.
    display_name = (
        _safe_disk_filename(_clean_filename(file.filename))
        or file.filename
    )

    # Divide the extracted text into enriched chunks for indexing.
    # The filename and available page/slide/sheet information are
    # included in the chunk text by the ingestion helper.
    chunks = chunk_text_enriched(text, display_name)

    # Store the chunks in the vector database.
    # Each chunk receives the evidence ID and SHA-256 digest so that
    # retrieved material can be associated with its original file.
    n_added = vectorstore.add_user_document_chunks(
        engagement_id,
        display_name,
        chunks,
        evidence_id,
        sha256_hash,
    )

    # Return upload details and the evidence provenance identifiers.
    return {
        "filename": display_name,
        "chunks_indexed": n_added,
        "characters_extracted": len(text),
        "engagement_id": engagement_id,
        "evidence_id": evidence_id,
        "sha256": sha256_hash,
    }

@router.get("/engagement/{engagement_id}/evidence-register")
async def evidence_register(engagement_id: str):
    """Return a deterministic evidence register for an engagement."""

    if not store.get_engagement(engagement_id):
        raise HTTPException(
            404,
            f"Engagement '{store.clean(engagement_id)}' not found."
        )

    register = vectorstore.generate_evidence_register(engagement_id)

    summary = {
        "valid": sum(
            item["validation_status"] == "VALID" for item in register
        ),
        "incomplete": sum(
            item["validation_status"] == "INCOMPLETE" for item in register
        ),
        "inconsistent": sum(
            item["validation_status"] == "INCONSISTENT" for item in register
        ),
    }

    return {
        "engagement_id": engagement_id,
        "evidence_register": register,
        "total_evidence_items": len(register),
        "validation_summary": summary,
    }

@router.get("/engagement/{engagement_id}/files")
async def engagement_files(engagement_id: str):
    """
    List the uploaded document filenames for an engagement.

    The vectorstore provides the list of files associated with
    the requested engagement.
    """
    return {
        "engagement_id": engagement_id,
        "files": vectorstore.list_engagement_files(engagement_id)
    }


@router.delete("/engagement/{engagement_id}")
async def clear_engagement_documents(engagement_id: str):
    """
    Remove indexed documents associated with an engagement.

    This clears the engagement's documents from the vectorstore
    and returns a confirmation of the operation.
    """
    vectorstore.clear_engagement(engagement_id)

    return {
        "engagement_id": engagement_id,
        "status": "documents_cleared"
    }
