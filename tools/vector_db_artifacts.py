"""Archive and release helpers shared by the vector index workflow and app."""

from __future__ import annotations

import re
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any

VECTOR_ARCHIVE = "vector_db.zip"
VECTOR_MANIFEST = "vector_db_manifest.json"
STAGING_ARCHIVE = "vector_db_staging.zip"
STAGING_MANIFEST = "vector_db_staging_manifest.json"
CHROMA_SQLITE_FILENAME = "chroma.sqlite3"
REQUIRED_COLLECTIONS = ("lisbon_pdf", "lisbon_places", "lisbon_events")
MAX_ARCHIVE_BYTES = 1_800_000_000
MAX_EXTRACTED_BYTES = 6_000_000_000
MAX_ARCHIVE_FILES = 20_000
VectorAsset = dict[str, Any]


def uploaded_assets(release: dict[str, Any]) -> dict[str, VectorAsset]:
    """Return assets available to download, excluding interrupted uploads."""
    return {
        asset["name"]: asset
        for asset in release.get("assets", [])
        if asset.get("name") and asset.get("state", "uploaded") == "uploaded"
    }


def vector_publications(
    assets: dict[str, VectorAsset], archive_name: str, manifest_name: str
) -> list[tuple[VectorAsset, VectorAsset]]:
    """Return complete versioned pairs, newest manifest first.

    The writer uploads the manifest only after it has verified the ZIP.
    A ZIP without its matching manifest is never selected.
    """
    zip_stem = Path(archive_name).stem
    manifest_stem = Path(manifest_name).stem
    pattern = re.compile(rf"{re.escape(manifest_stem)}-(?P<version>[0-9]+-[0-9]+)\.json")
    publications = []
    for name, manifest in assets.items():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        archive = assets.get(f"{zip_stem}-{match['version']}.zip")
        if archive and archive.get("size", 0) > 0 and archive.get("digest") and manifest.get("size", 0) > 0:
            publications.append((archive, manifest))
    return sorted(publications, key=lambda pair: pair[1]["id"], reverse=True)


def validate_vector_database(vector_db_dir: Path) -> dict[str, int]:
    """Check a candidate store without generating embeddings or calling a provider.

    Args:
        vector_db_dir: Disposable candidate directory containing the Chroma store.

    Returns:
        dict[str, int]: Counts of the required collections.

    Raises:
        ValueError: The SQLite store or required collection cannot serve a query.
    """
    if not (vector_db_dir / CHROMA_SQLITE_FILENAME).is_file():
        raise ValueError("Vector database is missing or empty.")
    sqlite_path = (vector_db_dir / CHROMA_SQLITE_FILENAME).resolve()
    try:
        with closing(sqlite3.connect(f"{sqlite_path.as_uri()}?mode=ro", uri=True)) as database:
            if database.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Vector database SQLite integrity check failed.")
    except sqlite3.DatabaseError as exc:
        raise ValueError("Vector database SQLite integrity check failed.") from exc

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(vector_db_dir), settings=Settings(anonymized_telemetry=False)
    )
    counts: dict[str, int] = {}
    try:
        for name in REQUIRED_COLLECTIONS:
            collection = client.get_collection(name=name, embedding_function=None)
            count = collection.count()
            counts[name] = count
            if count == 0:
                if name != "lisbon_events":
                    raise ValueError(f"Required vector collection is empty: {name}")
                continue
            sample = collection.get(limit=1, include=["embeddings"])
            embeddings = sample.get("embeddings")
            if embeddings is None or len(embeddings) != 1:
                raise ValueError(f"Vector collection has no usable embedding: {name}")
            result = collection.query(
                query_embeddings=[embeddings[0]], n_results=1, include=[]
            )
            if not result.get("ids") or not result["ids"][0]:
                raise ValueError(f"Vector collection cannot return a neighbor: {name}")
    except Exception as exc:
        raise ValueError("Required vector collections could not be validated.") from exc
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            close()
        else:
            # Chroma 1.4 (the legacy indexing environment) has no close API.
            # This validation owns its candidate client and removes only its
            # path-specific system, preserving unrelated stores in the process.
            client._system.stop()
            client._identifier_to_system.pop(client._identifier, None)
    return counts


def extract_vector_archive(zip_path: Path, destination: Path) -> None:
    """Extract a bounded vector archive into a scratch directory.

    Args:
        zip_path: Archive to validate and extract.
        destination: Target directory owned by the caller.
    """
    destination_resolved = destination.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_FILES or sum(member.file_size for member in members) > MAX_EXTRACTED_BYTES:
            raise ValueError("Vector database archive exceeds extraction limits.")
        for member in members:
            target = (destination / member.filename).resolve()
            if target != destination_resolved and destination_resolved not in target.parents:
                raise ValueError(f"Unsafe path in vector DB archive: {member.filename}")
        archive.extractall(destination)
