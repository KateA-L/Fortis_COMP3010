"""Deterministic lookup helpers for the curated MITRE ATT&CK catalogue."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional


_CATALOGUE_PATH = Path(__file__).with_name("mitre_attack.json")


@lru_cache(maxsize=1)
def load_mitre_attack_catalogue() -> Dict[str, Dict]:
    """Load the local ATT&CK catalogue, indexed by identifier."""
    with _CATALOGUE_PATH.open("r", encoding="utf-8") as catalogue_file:
        entries = json.load(catalogue_file)

    if not isinstance(entries, list):
        raise ValueError("MITRE ATT&CK catalogue must contain a JSON list.")

    catalogue = {}

    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("MITRE ATT&CK catalogue contains an invalid entry.")

        technique_id = entry.get("id")
        title = entry.get("title")

        if not isinstance(technique_id, str) or not technique_id.strip():
            raise ValueError("MITRE ATT&CK catalogue contains an entry without an ID.")

        if not isinstance(title, str) or not title.strip():
            raise ValueError(
                f"MITRE ATT&CK catalogue entry {technique_id} has no title."
            )

        if technique_id in catalogue:
            raise ValueError(
                f"Duplicate MITRE ATT&CK catalogue ID: {technique_id}"
            )

        catalogue[technique_id] = entry

    return catalogue


def lookup_mitre_attack_technique(
    technique_id: str,
) -> Optional[Dict]:
    """Return the catalogue entry for an exact ATT&CK ID, or None."""
    if not isinstance(technique_id, str):
        return None

    return load_mitre_attack_catalogue().get(technique_id.strip())


def validate_mitre_attack_id(technique_id: str) -> bool:
    """Return True only when the ID is a valid ATT&CK technique."""
    if not isinstance(technique_id, str):
        return False

    technique_id = technique_id.strip()

    if not technique_id.startswith("T"):
        return False

    return lookup_mitre_attack_technique(technique_id) is not None
