import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, selectinload

from .models import BenchmarkScore, CatalogVersion, GpuSpec, ModelArtifact, ModelFamily, ModelRelease

ROOT = Path(__file__).resolve().parents[2]
GIB = 1024**3


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _safe_extract(bundle: Path, target: Path) -> None:
    with tarfile.open(bundle, "r:*") as archive:
        root = target.resolve()
        for member in archive.getmembers():
            if not (root / member.name).resolve().is_relative_to(root):
                raise ValueError("catalog archive contains an unsafe path")
        archive.extractall(target, filter="data")


def verify_checksums(directory: Path) -> None:
    checksum_file = directory / "checksums.sha256"
    if not checksum_file.exists():
        raise ValueError("checksums.sha256 is missing")
    for line in checksum_file.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = directory / name.lstrip("* ")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {name}")


def import_catalog(session: Session, payload: dict, manifest_sha256: str | None = None, activate: bool = False) -> CatalogVersion:
    manifest = payload["manifest"]
    if manifest.get("schema_version") != "1.0":
        raise ValueError("unsupported catalog schema version")
    version_name = manifest["catalog_version"]
    if session.scalar(select(CatalogVersion).where(CatalogVersion.version == version_name)):
        raise ValueError("catalog version already exists")
    digest = manifest_sha256 or hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    version = CatalogVersion(
        version=version_name,
        schema_version="1.0",
        generated_at=_parse_time(manifest["generated_at"]),
        status="importing",
        source_summary_json={"sources": manifest.get("sources", [])},
        manifest_sha256=digest,
    )
    session.add(version)
    session.flush()
    try:
        for record in payload.get("models", []):
            release_data = record["release"]
            family = ModelFamily(
                catalog_version_id=version.id,
                canonical_name=record["canonical_name"], vendor=record["vendor"], organization=record["organization"],
                series=record["series"], generation=record.get("generation"), parameter_count_total=record["parameter_count_total"],
                parameter_count_active=record.get("parameter_count_active"), is_moe=record.get("is_moe", False),
                task_tags=record.get("task_tags", []), license=record.get("license", "unknown"),
                commercial_use=record.get("commercial_use", False), official=record.get("official", True),
            )
            release = ModelRelease(family=family, **release_data)
            session.add(family)
            session.flush()
            for artifact in record.get("artifacts", []):
                size = int(artifact["size_gib"] * GIB)
                session.add(ModelArtifact(
                    release=release, source=artifact.get("source", "manual"), source_repo_id=artifact.get("source_repo_id", release.canonical_repo_id),
                    format=artifact["format"], quantization=artifact["quantization"], dtype=artifact["dtype"],
                    filename=artifact.get("filename", release.display_name), file_size_bytes=size, total_download_size_bytes=size,
                    average_bits_per_weight=artifact["bpw"], download_url_internal=artifact.get("download_url_internal", f"/models/{release.canonical_repo_id}"),
                    official=artifact.get("official", True), converter_org=artifact.get("converter_org"),
                ))
            for task, score in record.get("quality", {}).items():
                session.add(BenchmarkScore(
                    release=release, benchmark_name="catalog-composite", task_category=task, score=score,
                    score_normalized=score, source="offline catalog", evidence_type="manual", notes="MVP normalized composite",
                ))
        for gpu in payload.get("gpus", []):
            existing = session.scalar(select(GpuSpec).where(GpuSpec.canonical_name == gpu["canonical_name"]))
            if not existing:
                session.add(GpuSpec(
                    canonical_name=gpu["canonical_name"], architecture=gpu["architecture"], compute_capability=gpu["compute_capability"],
                    vram_bytes=int(gpu["vram_gib"] * GIB), memory_bandwidth_gbps=gpu["memory_bandwidth_gbps"],
                    bf16_supported=gpu["bf16_supported"], fp8_supported=gpu["fp8_supported"], tdp_watts=gpu.get("tdp_watts"),
                    source="offline catalog", last_verified_at=version.generated_at,
                ))
        version.status = "ready"
        session.commit()
        if activate:
            activate_catalog(session, version.version)
        return version
    except Exception:
        session.rollback()
        raise


def import_bundle(session: Session, bundle: Path, workdir: Path) -> CatalogVersion:
    workdir.mkdir(parents=True, exist_ok=False)
    _safe_extract(bundle, workdir)
    verify_checksums(workdir)
    manifest_path = workdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    models = [json.loads(line) for line in (workdir / "models.jsonl").read_text().splitlines() if line]
    return import_catalog(session, {"manifest": manifest, "models": models}, hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def activate_catalog(session: Session, version_name: str) -> CatalogVersion:
    target = session.scalar(select(CatalogVersion).where(CatalogVersion.version == version_name, CatalogVersion.status == "ready"))
    if not target:
        raise ValueError("ready catalog version not found")
    session.execute(update(CatalogVersion).values(is_active=False))
    target.is_active = True
    session.commit()
    return target


def rollback_catalog(session: Session, version_name: str | None = None) -> CatalogVersion:
    if version_name:
        return activate_catalog(session, version_name)
    versions = session.scalars(select(CatalogVersion).where(CatalogVersion.status == "ready").order_by(CatalogVersion.imported_at.desc())).all()
    active_index = next((i for i, item in enumerate(versions) if item.is_active), -1)
    if active_index < 0 or active_index + 1 >= len(versions[:3]):
        raise ValueError("no retained catalog version available for rollback")
    return activate_catalog(session, versions[active_index + 1].version)


def active_catalog(session: Session) -> CatalogVersion | None:
    return session.scalar(select(CatalogVersion).where(CatalogVersion.is_active.is_(True)))


def active_families(session: Session) -> list[ModelFamily]:
    active = active_catalog(session)
    if not active:
        return []
    query = (select(ModelFamily).where(ModelFamily.catalog_version_id == active.id, ModelFamily.enabled.is_(True))
             .options(selectinload(ModelFamily.releases).selectinload(ModelRelease.artifacts),
                      selectinload(ModelFamily.releases).selectinload(ModelRelease.benchmarks)))
    return list(session.scalars(query).unique())


def _active_family(session: Session, family_id: int) -> ModelFamily | None:
    active = active_catalog(session)
    if not active:
        return None
    return session.scalar(
        select(ModelFamily).where(ModelFamily.id == family_id, ModelFamily.catalog_version_id == active.id)
        .options(selectinload(ModelFamily.releases).selectinload(ModelRelease.artifacts))
    )


def create_active_model(session: Session, data: dict, source: str = "manual") -> ModelFamily:
    active = active_catalog(session)
    if not active:
        raise ValueError("no active local catalog")
    duplicate = session.scalar(
        select(ModelRelease).join(ModelFamily).where(
            ModelFamily.catalog_version_id == active.id,
            ModelRelease.canonical_repo_id == data["repo_id"],
        ).options(selectinload(ModelRelease.artifacts), selectinload(ModelRelease.family))
    )
    if duplicate:
        if source != "modelscope":
            raise ValueError("model already exists in active catalog")
        _add_artifacts(duplicate, data, source)
        session.commit()
        return duplicate.family
    # ponytail: active-catalog edits are in place; clone versions if per-edit rollback becomes required.
    family = ModelFamily(
        catalog_version_id=active.id, canonical_name=data["name"], vendor=data["vendor"],
        organization=data["organization"], series=data["name"].split("-", 1)[0],
        parameter_count_total=data["parameter_count_total"], parameter_count_active=data.get("parameter_count_active"),
        is_moe=bool(data.get("num_experts")),
        task_tags=data["task_tags"], license=data["license"], commercial_use=data["commercial_use"], official=source != "manual",
    )
    release = ModelRelease(
        family=family, canonical_repo_id=data["repo_id"], display_name=data["name"], architecture=data["architecture"],
        model_type="instruct", revision="master", max_context_length=data["max_context_length"],
        num_hidden_layers=data["num_hidden_layers"], hidden_size=data["hidden_size"],
        num_attention_heads=data["num_attention_heads"], num_key_value_heads=data["num_key_value_heads"],
        head_dim=data["head_dim"], intermediate_size=data.get("intermediate_size"), num_experts=data.get("num_experts"),
        num_experts_per_token=data.get("num_experts_per_token"), reasoning_supported="reasoning" in data["task_tags"],
        chat_template_available=data.get("chat_template_available", True),
        metadata_confidence="modelscope_api_high" if source == "modelscope" else "manual",
    )
    _add_artifacts(release, data, source)
    session.add(family)
    session.commit()
    return family


def _add_artifacts(release: ModelRelease, data: dict, source: str) -> None:
    records = data.get("artifacts") or [{"repo_id": data["repo_id"], "artifact_format": data["artifact_format"],
                                          "quantization": data["quantization"], "artifact_size_gib": data["artifact_size_gib"],
                                          "artifact_filename": data["artifact_filename"]}]
    existing = {(item.source_repo_id, item.quantization, item.filename) for item in release.artifacts}
    bpw = {"BF16": 16, "FP16": 16, "FP8": 8, "FP4": 4, "AWQ": 4.5, "GPTQ": 4.5,
           "Q4_K_M": 4.5, "Q5_K_M": 5.5, "Q6_K": 6.5, "Q8_0": 8.5}
    for item in records:
        key = (item["repo_id"], item["quantization"], item["artifact_filename"])
        if key in existing:
            continue
        size = int(item["artifact_size_gib"] * GIB)
        release.artifacts.append(ModelArtifact(
            source=source, source_repo_id=item["repo_id"], format=item["artifact_format"],
            quantization=item["quantization"], dtype=item["quantization"].lower(), filename=item["artifact_filename"],
            file_size_bytes=size, total_download_size_bytes=size, average_bits_per_weight=bpw[item["quantization"]],
            download_url_internal=f"/models/{item['repo_id']}", official=source != "manual",
        ))
        existing.add(key)


def update_active_model(session: Session, family_id: int, data: dict) -> ModelFamily:
    family = _active_family(session, family_id)
    if not family or not family.releases or not family.releases[0].artifacts:
        raise ValueError("model not found in active catalog")
    release, artifact = family.releases[0], family.releases[0].artifacts[0]
    duplicate = session.scalar(
        select(ModelRelease.id).join(ModelFamily).where(
            ModelFamily.catalog_version_id == family.catalog_version_id,
            ModelRelease.canonical_repo_id == data["repo_id"], ModelRelease.id != release.id,
        )
    )
    if duplicate:
        raise ValueError("model already exists in active catalog")
    for key in ("vendor", "organization", "parameter_count_total", "license", "commercial_use", "task_tags"):
        setattr(family, key, data[key])
    family.parameter_count_active = data.get("parameter_count_active")
    family.canonical_name = data["name"]
    family.series = data["name"].split("-", 1)[0]
    family.is_moe = bool(data.get("num_experts"))
    release.canonical_repo_id = data["repo_id"]
    release.display_name = data["name"]
    for key in ("architecture", "max_context_length", "num_hidden_layers", "hidden_size", "num_attention_heads",
                "num_key_value_heads", "head_dim", "intermediate_size", "num_experts", "num_experts_per_token"):
        setattr(release, key, data.get(key))
    release.reasoning_supported = "reasoning" in data["task_tags"]
    release.chat_template_available = data.get("chat_template_available", True)
    size = int(data["artifact_size_gib"] * GIB)
    artifact.source_repo_id = data["repo_id"]
    artifact.format = data["artifact_format"]
    artifact.quantization = data["quantization"]
    artifact.dtype = data["quantization"].lower()
    artifact.filename = data["artifact_filename"]
    artifact.file_size_bytes = artifact.total_download_size_bytes = size
    artifact.average_bits_per_weight = {"BF16": 16, "FP16": 16, "FP8": 8, "FP4": 4, "AWQ": 4.5, "GPTQ": 4.5,
                                        "Q4_K_M": 4.5, "Q5_K_M": 5.5, "Q6_K": 6.5, "Q8_0": 8.5}[data["quantization"]]
    artifact.download_url_internal = f"/models/{data['repo_id']}"
    session.commit()
    return family


def delete_active_model(session: Session, family_id: int) -> None:
    family = _active_family(session, family_id)
    if not family:
        raise ValueError("model not found in active catalog")
    session.delete(family)
    session.commit()


def seed_if_empty(session: Session) -> None:
    if not session.scalar(select(CatalogVersion.id).limit(1)):
        import_catalog(session, json.loads((ROOT / "data/seed_catalog.json").read_text()), activate=True)


def sync_gpu_specs(session: Session) -> None:
    records = json.loads((ROOT / "data/gpu_specs.json").read_text())
    if len({item["name"] for item in records}) != len(records):
        raise ValueError("duplicate GPU name in local specification catalog")
    session.execute(delete(GpuSpec).where(GpuSpec.canonical_name.in_(["NVIDIA A100 80GB", "NVIDIA H100 80GB"])))
    verified_at = datetime(2026, 8, 4, tzinfo=timezone.utc)
    for item in records:
        spec = session.scalar(select(GpuSpec).where(GpuSpec.canonical_name == item["name"]))
        values = {
            "vendor": "NVIDIA", "architecture": item["architecture"], "compute_capability": item["compute_capability"],
            "vram_bytes": int(item["vram_gib"] * GIB), "memory_bandwidth_gbps": item["memory_bandwidth_gbps"],
            "bf16_supported": item["bf16_supported"], "fp8_supported": item["fp8_supported"],
            "fp4_supported": item["fp4_supported"], "tdp_watts": item["tdp_watts"], "source": item["source"],
            "last_verified_at": verified_at,
        }
        if spec:
            for key, value in values.items():
                setattr(spec, key, value)
        else:
            session.add(GpuSpec(canonical_name=item["name"], **values))
    session.commit()
