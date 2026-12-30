
import json
from pathlib import Path
from collections import Counter

# Official MITRE ATT&CK Enterprise dataset
SOURCE = Path(
    r"C:\Users\katea\Downloads\enterprise-attack-20.2.json"
)

# Keep the catalogue and backup alongside this script
SCRIPT_DIR = Path(__file__).resolve().parent

TARGET = SCRIPT_DIR / "mitre_attack.json"
BACKUP = SCRIPT_DIR / "mitre_attack.pre-v20.2.json"

VERSION = "MITRE ATT&CK Enterprise v20.2"


def main():
    # Check that the source dataset exists
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE}"
        )

    # Check that the existing Fortis catalogue exists
    if not TARGET.is_file():
        raise FileNotFoundError(
            f"Catalogue not found: {TARGET}"
        )

    # Prevent accidentally overwriting an existing backup
    if BACKUP.exists():
        raise FileExistsError(
            f"Backup already exists: {BACKUP}. "
            "Rename or move it before running this script."
        )

    print("Reading official MITRE ATT&CK dataset...")

    bundle = json.loads(
        SOURCE.read_text(encoding="utf-8")
    )

    if bundle.get("type") != "bundle":
        raise ValueError(
            "The source file is not a valid STIX bundle."
        )

    objects = bundle.get("objects", [])

    entries = []

    for obj in objects:
        obj_type = obj.get("type")

        # Import techniques and Enterprise tactics only
        if obj_type not in (
            "attack-pattern",
            "x-mitre-tactic"
        ):
            continue

        # Exclude revoked and deprecated records
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue

        # Restrict records to the Enterprise ATT&CK domain
        if "enterprise-attack" not in obj.get(
            "x_mitre_domains", []
        ):
            continue

        # Find the official MITRE ATT&CK identifier
        reference = next(
            (
                ref
                for ref in obj.get("external_references", [])
                if ref.get("source_name") == "mitre-attack"
                and ref.get("external_id")
            ),
            None
        )

        if not reference:
            continue

        title = obj.get("name")
        description = obj.get("description", "")

        if not isinstance(title, str) or not title.strip():
            continue

        entries.append({
            "id": reference["external_id"],
            "title": title,
            "text": description,
            "version": VERSION,
            "source_url": reference.get(
                "url",
                "https://attack.mitre.org/"
            )
        })

    if not entries:
        raise ValueError(
            "No Enterprise ATT&CK entries were extracted."
        )

    # Check for duplicate identifiers
    ids = [entry["id"] for entry in entries]

    duplicates = [
        identifier
        for identifier, count in Counter(ids).items()
        if count > 1
    ]

    if duplicates:
        raise ValueError(
            f"Duplicate ATT&CK IDs found: {duplicates}"
        )

    # Verify the known T1197 correction
    t1197 = next(
        (
            entry for entry in entries
            if entry["id"] == "T1197"
        ),
        None
    )

    if not t1197 or t1197["title"] != "BITS Jobs":
        raise ValueError(
            "T1197 verification failed."
        )

    # Verify that sub-techniques are included generally
    subtechniques = [
        entry for entry in entries
        if "." in entry["id"]
    ]

    if not subtechniques:
        raise ValueError(
            "No ATT&CK sub-techniques were extracted."
        )

    # Verify that Enterprise tactics are included
    tactics = [
        entry for entry in entries
        if entry["id"].startswith("TA")
    ]

    if not tactics:
        raise ValueError(
            "No Enterprise tactics were extracted."
        )

    # Prepare the converted catalogue before touching the original
    converted_json = (
        json.dumps(
            entries,
            indent=2,
            ensure_ascii=False
        ) + "\n"
    )

    # Validate the generated JSON
    json.loads(converted_json)

    print(f"Extracted entries: {len(entries)}")
    print(f"Sub-techniques: {len(subtechniques)}")
    print(f"Enterprise tactics: {len(tactics)}")
    print("Verified: T1197 = BITS Jobs")

    # Back up the existing catalogue
    BACKUP.write_bytes(TARGET.read_bytes())

    # Replace the catalogue with the converted official dataset
    try:
        TARGET.write_text(
            converted_json,
            encoding="utf-8"
        )
    except Exception:
        # Restore the original if writing fails
        TARGET.write_bytes(BACKUP.read_bytes())
        raise

    print()
    print("MITRE catalogue conversion successful.")
    print(f"Updated catalogue: {TARGET}")
    print(f"Original backup: {BACKUP}")


if __name__ == "__main__":
    main()
