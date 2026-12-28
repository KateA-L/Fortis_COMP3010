
from core import vectorstore


def diagnostic_for_engagement(engagement_id):
    """
    Read-only diagnostic of Evidence Provenance and Traceability
    records stored for one Fortis engagement.
    """

    print("\nStarting EPT diagnostic...")
    print(f"Engagement ID: {engagement_id}")

    # Retrieve the distinct filenames stored for this engagement.
    filenames = vectorstore.list_engagement_files(engagement_id)

    evidence_id_counts = {}
    sha256_values = {}
    filename_to_evidence = {}
    evidence_to_filenames = {}
    all_chunks = []

    # Retrieve the chunks and metadata for each filename.
    for filename in filenames:
        chunks = vectorstore.get_document_chunks_with_metadata(
            engagement_id,
            filename
        )

        for item in chunks:
            metadata = item["metadata"]
            all_chunks.append(item)

            evidence_id = metadata.get("evidence_id")
            sha256 = metadata.get("sha256")

            # Count chunks belonging to each evidence ID.
            if evidence_id:
                evidence_id_counts[evidence_id] = (
                    evidence_id_counts.get(evidence_id, 0) + 1
                )

                # Track distinct hashes for each evidence ID.
                sha256_values.setdefault(evidence_id, set())

                if sha256:
                    sha256_values[evidence_id].add(sha256)

                # Track evidence IDs associated with each filename.
                filename_to_evidence.setdefault(
                    filename, set()
                ).add(evidence_id)

                # Track filenames associated with each evidence ID.
                evidence_to_filenames.setdefault(
                    evidence_id, set()
                ).add(filename)

    # Identify filenames associated with multiple evidence IDs.
    multiple_evidence_ids_per_filename = {
        filename: sorted(ids)
        for filename, ids in filename_to_evidence.items()
        if len(ids) > 1
    }

    # Identify evidence IDs associated with multiple filenames.
    multiple_filenames_per_evidence_id = {
        evidence_id: sorted(names)
        for evidence_id, names in evidence_to_filenames.items()
        if len(names) > 1
    }

    # Identify evidence IDs associated with multiple SHA-256 values.
    multiple_hashes_per_evidence_id = {
        evidence_id: sorted(hashes)
        for evidence_id, hashes in sha256_values.items()
        if len(hashes) > 1
    }

    # Count chunks with missing or empty provenance fields.
    missing_evidence_id = sum(
        not item["metadata"].get("evidence_id")
        for item in all_chunks
    )

    missing_sha256 = sum(
        not item["metadata"].get("sha256")
        for item in all_chunks
    )

    # Build the diagnostic report.
    report = {
        "engagement_id": engagement_id,
        "total_chunks": len(all_chunks),
        "distinct_filenames": len(filenames),
        "distinct_evidence_ids": len(evidence_id_counts),
        "chunks_per_evidence_id": evidence_id_counts,
        "sha256_values_per_evidence_id": {
            evidence_id: len(hashes)
            for evidence_id, hashes in sha256_values.items()
        },
        "filenames_with_multiple_evidence_ids":
            multiple_evidence_ids_per_filename,
        "evidence_ids_with_multiple_filenames":
            multiple_filenames_per_evidence_id,
        "evidence_ids_with_multiple_sha256_values":
            multiple_hashes_per_evidence_id,
        "chunks_missing_evidence_id": missing_evidence_id,
        "chunks_missing_sha256": missing_sha256,
    }

    return report


if __name__ == "__main__":
    print("=" * 60)
    print("FORTIS - EPT READ-ONLY DIAGNOSTIC")
    print("=" * 60)

    engagement_id = input(
        "\nEnter the Fortis engagement ID: "
    ).strip()

    if not engagement_id:
        print("No engagement ID entered. Diagnostic cancelled.")
    else:
        try:
            result = diagnostic_for_engagement(engagement_id)

            print("\n" + "=" * 60)
            print("EPT DIAGNOSTIC RESULTS")
            print("=" * 60)

            for key, value in result.items():
                print(f"\n{key}:")
                print(value)

            print("\n" + "=" * 60)
            print("Diagnostic completed.")
            print("=" * 60)

        except Exception as error:
            print("\nDiagnostic failed:")
            print(f"{type(error).__name__}: {error}")
