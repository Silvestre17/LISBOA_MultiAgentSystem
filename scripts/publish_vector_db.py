"""Reconcile and publish the index using the GitHub CLI in the vector workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from tools.vector_db_artifacts import (
    MAX_ARCHIVE_BYTES,
    MAX_ARCHIVE_FILES,
    MAX_EXTRACTED_BYTES,
    STAGING_ARCHIVE,
    STAGING_MANIFEST,
    VECTOR_ARCHIVE,
    VECTOR_MANIFEST,
    uploaded_assets,
    validate_vector_database,
    vector_publications,
)

DATABASE = Path("data/vector_db")
DATASETS = Path("data_collection/webscraping")
RETAIN_COMPLETED = 2


def _gh(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, encoding="utf-8"
    )


def _release() -> dict:
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/releases/tags/{os.environ['VECTOR_DB_RELEASE_TAG']}"
    try:
        return json.loads(_gh("api", endpoint).stdout)
    except subprocess.CalledProcessError as error:
        # A missing release is normal on the first run. Other API errors
        # must stop the job so it cannot mistake a failed lookup for a seed.
        if "(HTTP 404)" in error.stderr:
            return {}
        raise


def _assets(*args: str) -> subprocess.CompletedProcess[str]:
    return _gh("release", *args, "--repo", os.environ["GITHUB_REPOSITORY"])


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _source_hashes() -> dict[str, str]:
    return {name: _sha256(DATASETS / f"{name}.json") for name in ("events", "places")}


def _manifest(archive: dict, descriptor: dict, *, complete: bool) -> dict:
    if not archive or not descriptor:
        return {}
    payload = _assets(
        "download", os.environ["VECTOR_DB_RELEASE_TAG"], "--pattern", descriptor["name"], "--output", "-"
    ).stdout
    try:
        data = json.loads(payload)
    except ValueError:
        data = {}
    if (
        not isinstance(data, dict)
        or data.get("complete", complete) is not complete
        or data.get("asset") != archive["name"]
        or data.get("size_bytes") != archive.get("size")
        or f"sha256:{data.get('sha256')}" != archive.get("digest")
    ):
        # Older workflows replaced fixed-name assets separately and could leave
        # a mixed pair. Reconcile from the usable ZIP without trusting its metadata.
        print(f"::warning::Release manifest does not describe {archive['name']}.")
        return {}
    return data


def reconcile() -> None:
    """Compare the checked-out datasets with published and staged fingerprints."""
    assets = uploaded_assets(_release())
    completed = vector_publications(assets, VECTOR_ARCHIVE, VECTOR_MANIFEST)
    staged = vector_publications(assets, STAGING_ARCHIVE, STAGING_MANIFEST)
    archive, manifest = completed[0] if completed else (
        assets.get(VECTOR_ARCHIVE, {}), assets.get(VECTOR_MANIFEST, {})
    )
    staging, staging_manifest = staged[0] if staged else (
        assets.get(STAGING_ARCHIVE, {}), assets.get(STAGING_MANIFEST, {})
    )
    hashes = _source_hashes()
    published_hashes = _manifest(archive, manifest, complete=True).get("source_hashes", {})
    saved_hashes = _manifest(staging, staging_manifest, complete=False).get("source_hashes")
    # The indexer reconciles each collection with its current input and can
    # retain completed work even when the other dataset changes overnight.
    resume = staging.get("id", 0) > archive.get("id", 0) and isinstance(saved_hashes, dict)
    seed = staging if resume else archive
    forced = [name for name in hashes if os.environ.get(f"INPUT_REBUILD_{name.upper()}") == "true"]
    needs_sync = resume or hashes != published_hashes or bool(forced)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"changes_detected={str(needs_sync).lower()}\n")
        output.write(f"restore_asset={seed.get('name', '')}\n")
        output.write(f"restore_sha256={(seed.get('digest') or '').removeprefix('sha256:')}\n")
    for name, digest in hashes.items():
        published = published_hashes.get(name)
        status = "no published fingerprint" if not published else "unchanged" if published == digest else "changed"
        print(f"Dataset {name}: {status}.")
    if forced:
        print(f"⚠️ Requested rebuild: {', '.join(forced)}.")
    if resume:
        print(f"↪ Resuming checkpoint {seed['name']}.")
    elif needs_sync:
        print(f"📦 Index seed: {seed.get('name') or 'repository checkout'}.")
    else:
        print("ℹ️ Sync skipped: both datasets match the published index and no checkpoint is pending.")


def _archive_database(target: Path, *, complete: bool) -> None:
    if complete:
        state_dir = DATABASE / "_sync_state"
        if any(state_dir.glob("*.json")) or any(state_dir.glob("*.rebuild")):
            raise ValueError("A complete index cannot contain pending sync state.")
        counts = validate_vector_database(DATABASE)
        print("✅ Index validated. Collection counts: " + ", ".join(f"{name}={count}" for name, count in counts.items()))
    paths = sorted(path for path in DATABASE.rglob("*") if path.is_file())
    if not paths or len(paths) > MAX_ARCHIVE_FILES or sum(p.stat().st_size for p in paths) > MAX_EXTRACTED_BYTES:
        raise ValueError("The index is empty or exceeds archive extraction limits.")
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, path.relative_to(DATABASE).as_posix())
    if target.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"{target.name} is {target.stat().st_size:,} bytes, above the {MAX_ARCHIVE_BYTES:,}-byte limit.")
    print(f"📦 Prepared {target.name}: {len(paths):,} files, {target.stat().st_size:,} bytes compressed.")


def _upload(path: Path) -> None:
    print(f"⬆ Uploading {path.name} to {os.environ['VECTOR_DB_RELEASE_TAG']}.")
    _assets("upload", os.environ["VECTOR_DB_RELEASE_TAG"], str(path))
    uploaded = uploaded_assets(_release()).get(path.name, {})
    if uploaded.get("digest") != f"sha256:{_sha256(path)}" or uploaded.get("size") != path.stat().st_size:
        raise ValueError(f"Could not verify the uploaded asset {path.name}.")
    print(f"✅ Verified size and SHA-256 for {path.name}.")


def _prune(*, complete: bool, just_published: set[str]) -> None:
    release = _release()
    assets = uploaded_assets(release)
    completed = vector_publications(assets, VECTOR_ARCHIVE, VECTOR_MANIFEST)
    staged = vector_publications(assets, STAGING_ARCHIVE, STAGING_MANIFEST)
    keep = completed[:RETAIN_COMPLETED] + ([] if complete else staged[:1])
    keep_names = just_published | {asset["name"] for pair in keep for asset in pair}
    managed = re.compile(r"vector_db(?:_staging)?(?:_manifest)?-[0-9]+-[0-9]+\.(?:zip|json)")
    obsolete = [
        asset["name"] for asset in release.get("assets", [])
        if managed.fullmatch(asset["name"]) and asset["name"] not in keep_names
    ]
    # Delete each manifest before the corresponding ZIP so partial pairs
    # are removed from selection before removing their archive.
    for name in sorted(obsolete, key=lambda value: value.endswith(".zip")):
        try:
            _assets("delete-asset", os.environ["VECTOR_DB_RELEASE_TAG"], name, "--yes")
            print(f"Removed obsolete release asset {name}.")
        except subprocess.CalledProcessError:
            print(f"::warning::Could not remove obsolete asset {name}.")


def publish(*, complete: bool) -> None:
    """Upload a versioned archive and then its verified publication manifest."""
    tag = os.environ["VECTOR_DB_RELEASE_TAG"]
    version = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    archive = VECTOR_ARCHIVE if complete else STAGING_ARCHIVE
    manifest = VECTOR_MANIFEST if complete else STAGING_MANIFEST
    with TemporaryDirectory() as work:
        zip_path = Path(work) / f"{Path(archive).stem}-{version}.zip"
        manifest_path = Path(work) / f"{Path(manifest).stem}-{version}.json"
        _archive_database(zip_path, complete=complete)
        manifest_path.write_text(json.dumps({
            "asset": zip_path.name,
            "sha256": _sha256(zip_path),
            "size_bytes": zip_path.stat().st_size,
            "source_repository": os.environ["GITHUB_REPOSITORY"],
            "source_commit": os.environ["GITHUB_SHA"],
            "workflow_run_id": os.environ["GITHUB_RUN_ID"],
            "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complete": complete,
            "source_hashes": _source_hashes(),
        }, indent=2), encoding="utf-8")
        if not _release():
            print(f"Creating release {tag}.")
            _assets(
                "create", tag, "--title", "LISBOA Vector Database",
                "--notes", "Completed vector index versions and resumable checkpoints.", "--latest=false",
            )
        # The manifest is the publication marker. Readers can select this
        # version only after the verified ZIP and its matching manifest exist.
        _upload(zip_path)
        _upload(manifest_path)
        print(f"Published {'index' if complete else 'checkpoint'}: {zip_path.name}")
        try:
            _prune(complete=complete, just_published={zip_path.name, manifest_path.name})
        except subprocess.CalledProcessError:
            print("::warning::Publication succeeded, but release cleanup could not run.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("reconcile", "complete", "checkpoint"))
    operation = parser.parse_args().operation
    try:
        if operation == "reconcile":
            reconcile()
        else:
            publish(complete=operation == "complete")
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr.strip() or str(error)) from error
