import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def export_bundle(models: list[dict], output: Path, sources: list[dict], version: str | None = None) -> Path:
    staging = output.parent / f".{output.name}.staging"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        now = datetime.now(timezone.utc)
        manifest = {"schema_version": "1.0", "catalog_version": version or now.strftime("%Y.%m.%d.%H%M"),
                    "generated_at": now.isoformat(), "model_count": len(models), "sources": sources}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        (staging / "models.jsonl").write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in models) + "\n")
        checksums = []
        for name in ["manifest.json", "models.jsonl"]:
            checksums.append(f"{hashlib.sha256((staging/name).read_bytes()).hexdigest()}  {name}")
        (staging / "checksums.sha256").write_text("\n".join(checksums) + "\n")
        with tarfile.open(output, "w:gz") as archive:
            for path in staging.iterdir():
                archive.add(path, arcname=path.name)
        return output
    finally:
        for path in staging.glob("*"):
            path.unlink()
        staging.rmdir()


def sync_report(records: list[dict], recognized_orgs: set[str]) -> dict:
    unknown = sorted({item.get("organization", "unknown") for item in records if item.get("organization") not in recognized_orgs})
    mirrors = [item.get("repo_id") for item in records if not item.get("official", False) and item.get("base_model")]
    return {"models_seen": len(records), "unrecognized_organizations": unknown, "suspected_official_mirrors": mirrors}

