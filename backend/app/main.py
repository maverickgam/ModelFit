import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .catalog import (active_catalog, active_families, activate_catalog, create_active_model, delete_active_model,
                      import_bundle, rollback_catalog, seed_if_empty, sync_gpu_specs, update_active_model)
from .db import get_db, init_db, session as new_session
from .engine import ALGORITHM, complete_gpus, recommend
from .models import BenchmarkScore, CatalogVersion, GpuSpec, ModelRelease, RecommendationRun
from .modelscope import fetch_model as fetch_modelscope_model, search_models as search_modelscope_models
from .schemas import CatalogModelInput, ModelScopeImportRequest, RecommendationRequest


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    with new_session() as db:
        seed_if_empty(db)
        sync_gpu_specs(db)
    yield


app = FastAPI(title="ModelFit", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("MODELFIT_FRONTEND_ORIGIN", "http://localhost:5173"), "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def log_validation_error(request: Request, exc: RequestValidationError):
    body = (await request.body()).decode(errors="replace") if request.method == "POST" else ""
    print(f"[422 BODY] {request.method} {request.url.path} :: {body} :: {exc.errors()}", flush=True)
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


GPU_SPECS = json.loads((Path(__file__).resolve().parents[2] / "data/gpu_specs.json").read_text())
GPU_CATEGORIES = {item["name"]: item["category"] for item in GPU_SPECS}
HF_FILE_INDEX_PATH = Path(__file__).resolve().parents[2] / "data/huggingface_file_index.json"


def require_admin(x_admin_token: str | None = Header(None)) -> None:
    expected = os.getenv("MODELFIT_ADMIN_TOKEN", "change-me-local")
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(403, "admin token required")


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "offline_recommendation": True}


@app.post("/api/v1/recommendations")
def recommendations(request: RecommendationRequest, db: Session = Depends(get_db)) -> dict:
    started = time.perf_counter()
    try:
        result = recommend(db, request)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    active = active_catalog(db)
    run = RecommendationRun(catalog_version_id=active.id, request_json=request.model_dump(), result_json=result,
                            duration_ms=int((time.perf_counter() - started) * 1000), algorithm_version=ALGORITHM["algorithm_version"])
    db.add(run)
    db.commit()
    result["run_id"] = run.id
    return result


@app.post("/api/v1/hardware/validate")
def validate_hardware(request: RecommendationRequest, db: Session = Depends(get_db)) -> dict:
    gpus = complete_gpus(db, request.gpus)
    warnings = []
    if any(g["compute_capability"] == 0 for g in gpus):
        warnings.append("部分 GPU 型号未命中本地规格库，请手工填写 Compute Capability")
    return {"valid": True, "normalized_gpus": gpus, "warnings": warnings}


@app.get("/api/v1/models")
def models(db: Session = Depends(get_db)) -> list[dict]:
    return [{"id": f.id, "name": f.canonical_name, "organization": f.organization, "tasks": f.task_tags,
             "vendor": f.vendor, "parameters": f.parameter_count_total, "is_moe": f.is_moe,
             "license": f.license, "commercial_use": f.commercial_use,
             "releases": [{"id": r.id, "name": r.display_name, "max_context_length": r.max_context_length,
                           "artifact_count": len(r.artifacts)} for r in f.releases]} for f in active_families(db)]


@app.get("/api/v1/models/{family_id}")
def model(family_id: int, db: Session = Depends(get_db)) -> dict:
    family = next((item for item in active_families(db) if item.id == family_id), None)
    if not family:
        raise HTTPException(404, "model not found in active catalog")
    file_index = json.loads(HF_FILE_INDEX_PATH.read_text()) if HF_FILE_INDEX_PATH.exists() else {}
    return {"id": family.id, "name": family.canonical_name, "organization": family.organization, "vendor": family.vendor,
            "parameters": family.parameter_count_total, "active_parameters": family.parameter_count_active,
            "is_moe": family.is_moe, "tasks": family.task_tags, "license": family.license, "commercial_use": family.commercial_use,
            "releases": [{"id": r.id, "name": r.display_name, "repo_id": r.canonical_repo_id,
                          "architecture": r.architecture, "max_context_length": r.max_context_length,
                          "num_hidden_layers": r.num_hidden_layers, "hidden_size": r.hidden_size,
                          "num_attention_heads": r.num_attention_heads, "num_key_value_heads": r.num_key_value_heads,
                          "head_dim": r.head_dim, "intermediate_size": r.intermediate_size,
                          "num_experts": r.num_experts, "num_experts_per_token": r.num_experts_per_token,
                          "metadata_confidence": r.metadata_confidence, "tool_calling": r.tool_calling_supported,
                          "reasoning": r.reasoning_supported, "chat_template": r.chat_template_available,
                          "files": file_index.get(r.canonical_repo_id, []),
                          "artifacts": [{"id": a.id, "format": a.format, "quantization": a.quantization,
                                         "dtype": a.dtype, "source": a.source, "official": a.official,
                                         "size_gib": round(a.total_download_size_bytes/1024**3, 2),
                                         "filename": a.filename, "internal_path": a.download_url_internal} for a in r.artifacts]} for r in family.releases]}


@app.post("/api/v1/admin/models", dependencies=[Depends(require_admin)])
def model_create(payload: CatalogModelInput, db: Session = Depends(get_db)) -> dict:
    try:
        family = create_active_model(db, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"id": family.id, "name": family.canonical_name}


@app.put("/api/v1/admin/models/{family_id}", dependencies=[Depends(require_admin)])
def model_update(family_id: int, payload: CatalogModelInput, db: Session = Depends(get_db)) -> dict:
    try:
        family = update_active_model(db, family_id, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"id": family.id, "name": family.canonical_name}


@app.delete("/api/v1/admin/models/{family_id}", dependencies=[Depends(require_admin)])
def model_delete(family_id: int, db: Session = Depends(get_db)) -> dict:
    try:
        delete_active_model(db, family_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": family_id}


@app.get("/api/v1/modelscope/search")
def modelscope_search(query: str = "", limit: int = 10) -> list[dict]:
    try:
        return search_modelscope_models(query=query, limit=limit)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(502, f"ModelScope request failed: {exc}") from exc


@app.post("/api/v1/admin/modelscope/import", dependencies=[Depends(require_admin)])
def modelscope_import(payload: ModelScopeImportRequest, db: Session = Depends(get_db)) -> dict:
    try:
        data = CatalogModelInput.model_validate(fetch_modelscope_model(payload.repo_id)).model_dump()
        family = create_active_model(db, data, source="modelscope")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(502, f"ModelScope request failed: {exc}") from exc
    return {"id": family.id, "name": family.canonical_name, "repo_id": data["repo_id"]}


@app.post("/api/v1/admin/modelscope/sync", dependencies=[Depends(require_admin)])
def modelscope_sync(limit: int = 8, db: Session = Depends(get_db)) -> dict:
    try:
        remote = search_modelscope_models(sort="downloads", limit=limit) + search_modelscope_models(sort="last_modified", limit=limit)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(502, f"ModelScope request failed: {exc}") from exc
    added, skipped, seen = [], {}, set()
    for item in remote:
        repo_id = item.get("id")
        if not repo_id or repo_id in seen:
            continue
        seen.add(repo_id)
        try:
            data = CatalogModelInput.model_validate(fetch_modelscope_model(repo_id)).model_dump()
            family = create_active_model(db, data, source="modelscope")
            added.append({"id": family.id, "name": family.canonical_name, "repo_id": repo_id})
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            db.rollback()
            skipped[repo_id] = str(exc)
    return {"added": added, "skipped": skipped, "checked": len(seen)}


@app.get("/api/v1/gpus")
def gpus(db: Session = Depends(get_db)) -> list[dict]:
    return [{"name": item.canonical_name, "vram_gib": round(item.vram_bytes / 1024**3), "compute_capability": item.compute_capability,
             "bandwidth_gbps": item.memory_bandwidth_gbps, "architecture": item.architecture,
             "bf16_supported": item.bf16_supported, "fp8_supported": item.fp8_supported, "fp4_supported": item.fp4_supported,
             "tdp_watts": item.tdp_watts, "category": GPU_CATEGORIES.get(item.canonical_name, "其他本地规格"),
             "source": item.source, "last_verified_at": item.last_verified_at.isoformat()}
            for item in db.scalars(select(GpuSpec).order_by(GpuSpec.canonical_name))]


@app.get("/api/v1/catalog/status")
def catalog_status(db: Session = Depends(get_db)) -> dict:
    item = active_catalog(db)
    if not item:
        return {"active": False}
    age_days = max(0, (time.time() - item.generated_at.timestamp()) / 86400)
    return {"active": True, "version": item.version, "schema_version": item.schema_version,
            "generated_at": item.generated_at.isoformat(), "age_days": round(age_days, 1), "stale": age_days > 30,
            "sources": item.source_summary_json, "signature_verified": item.signature_verified}


@app.get("/api/v1/catalog/versions")
def catalog_versions(db: Session = Depends(get_db)) -> list[dict]:
    return [{"version": item.version, "status": item.status, "generated_at": item.generated_at.isoformat(), "imported_at": item.imported_at.isoformat(),
             "is_active": item.is_active, "signature_verified": item.signature_verified} for item in db.scalars(select(CatalogVersion).order_by(CatalogVersion.imported_at.desc()))]


@app.post("/api/v1/admin/catalog/import", dependencies=[Depends(require_admin)])
async def catalog_import(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict:
    if not file.filename or not file.filename.endswith((".tar", ".tar.gz", ".tgz")):
        raise HTTPException(400, "MVP accepts .tar, .tar.gz or .tgz bundles")
    with tempfile.TemporaryDirectory(prefix="modelfit-import-") as directory:
        bundle = Path(directory) / Path(file.filename).name
        size = 0
        with bundle.open("wb") as stream:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > 100 * 1024 * 1024:
                    raise HTTPException(413, "catalog bundle exceeds 100 MiB")
                stream.write(chunk)
        try:
            version = import_bundle(db, bundle, Path(directory) / "content")
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            raise HTTPException(422, str(exc)) from exc
    return {"version": version.version, "status": version.status, "activated": False}


@app.post("/api/v1/admin/catalog/{version}/activate", dependencies=[Depends(require_admin)])
def catalog_activate(version: str, db: Session = Depends(get_db)) -> dict:
    try:
        item = activate_catalog(db, version)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"version": item.version, "active": True}


@app.post("/api/v1/admin/benchmarks/import", dependencies=[Depends(require_admin)])
def benchmark_import(records: list[dict], db: Session = Depends(get_db)) -> dict:
    imported = 0
    for record in records:
        release = db.scalar(select(ModelRelease).where(ModelRelease.canonical_repo_id == record.get("repo_id")))
        if not release or record.get("evidence_type") not in {"official_doc", "official_model_card", "measured", "community_report", "estimated", "manual"}:
            continue
        db.add(BenchmarkScore(model_release_id=release.id, benchmark_name=str(record["benchmark_name"]), task_category=str(record["task_category"]),
                              score=float(record["score"]), score_normalized=float(record["score_normalized"]), source=str(record["source"]),
                              evidence_type=str(record["evidence_type"]), evaluation_date=record.get("evaluation_date"), notes=str(record.get("notes", ""))))
        imported += 1
    db.commit()
    return {"imported": imported, "evidence_required": True}


@app.post("/api/v1/admin/catalog/{version}/rollback", dependencies=[Depends(require_admin)])
def catalog_rollback(version: str, db: Session = Depends(get_db)) -> dict:
    try:
        item = rollback_catalog(db, None if version == "previous" else version)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"version": item.version, "active": True, "rolled_back": True}
