# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ModelFit is an **offline, GPU-only LLM deployment recommender**. Given only a GPU list (model, count, VRAM, free VRAM, Compute Capability, bandwidth) and a `top_n`, it generates ranked, explainable deployment recommendations from a pre-loaded local catalog of Chinese/domestic open-source models. All recommendation logic runs offline - no public internet access required.

RAM and disk are **not** user inputs and never participate in candidate filtering or ranking. They are computed deployment-requirement estimates shown alongside each recommendation. There is no CPU-only or CPU-offload path.

## Commands

```bash
# Backend (requires .venv)
.venv/bin/pip install -e '.[dev]'
.venv/bin/uvicorn backend.app.main:app --reload    # dev server on :8000

# Frontend (requires Node 20+ and pnpm)
cd frontend && pnpm install
pnpm dev               # dev server on :5173
pnpm build             # typecheck + production build

# Tests
.venv/bin/pytest -q                # all backend + sync tests
.venv/bin/pytest backend/tests/    # backend only
.venv/bin/pytest sync/tests/       # sync layer only

# Docker
MODELFIT_ADMIN_TOKEN=... docker compose up --build   # :8080

# Hardware detection (only the gpus[] array is consumed by the frontend)
python scripts/detect_hardware.py --output hardware.json

# Sync model catalog from HuggingFace
python scripts/sync_huggingface_catalog.py
```

## Architecture

### Backend (`backend/`)

FastAPI application with SQLAlchemy ORM over SQLite.

- **`backend/app/main.py`** - API routes: `/api/v1/recommendations`, `/api/v1/hardware/validate`, `/api/v1/models`, `/api/v1/gpus`, `/api/v1/catalog/*`, `/api/v1/admin/*`. CORS configured for `MODELFIT_FRONTEND_ORIGIN` (default `localhost:5173`). Admin endpoints require `X-Admin-Token` matching `MODELFIT_ADMIN_TOKEN`. The `/api/v1/cpus` endpoint has been removed.
- **`backend/app/engine.py`** - Core recommendation logic. `recommend()` iterates every model in the active catalog, checks GPU-only compatibility, estimates resources (exact GQA KV cache + weights + activation + workspace over a **fixed baseline**), computes a deterministic GPU-match score, and returns top-N. Key helpers: `kv_bytes()`, `resource_estimate()`, `compatibility()`, `performance()`, `deployment_command()`, `gpu_match_score()`, `vram_budget()`.
- **`backend/app/catalog.py`** - Catalog lifecycle: `import_catalog()`, `import_bundle()`, `activate_catalog()`, `rollback_catalog()`. Catalogs are versioned and support atomic activation. `active_families()` eagerly loads releases + artifacts + benchmarks via `selectinload`.
- **`backend/app/models.py`** - SQLAlchemy models: `CatalogVersion`, `ModelFamily`, `ModelRelease`, `ModelArtifact`, `ModelSource`, `RuntimeCompatibility`, `BenchmarkScore`, `GpuSpec`, `RecommendationRun`.
- **`backend/app/schemas.py`** - Pydantic models: `GPUInput`, `RecommendationRequest`. The request is GPU-only: `gpus` (min 1) + `top_n`. All CPU/RAM/disk/software/workload/preference fields have been removed.
- **`backend/app/db.py`** - SQLite via SQLAlchemy engine. Defaults to `sqlite:///modelfit.db`.

### Recommendation Algorithm (`config/algorithm.yaml`)

Estimation uses a **fixed baseline** (`baseline_context_tokens: 8192`, `baseline_concurrency: 1`) rather than user-supplied workload. Scoring is a single GPU-only weight set (`vram_fit`, `speed`, `parallel`) - the five old preference weight profiles are gone. `algorithm_version` is `gpu-only-2.1`.

**GPU-match score (0-100):**
- `vram_fit` (0.60): triangular on `per_gpu_required / budget`, peaking at `target_utilization` (0.85); rewards filling the GPU safely, penalizes sitting at the VRAM ceiling via `oversub_penalty`.
- `speed` (0.25): decode bandwidth/parameter heuristic, normalized against `speed_ref_tokens`.
- `parallel` (0.15): single GPU or tensor-parallel = 100, layer-split = 75.

Deterministic tiebreakers: score desc, parameter count desc, artifact_id asc. Each model family keeps only its best variant.

**Resource estimate (per candidate):** `per_gpu_required_gib` = (sharded weights + KV/budget + activation + workspace + communication) × (1 + safety_margin). `system_ram_required_gib` = weights × `ram_loading_ratio` (1.15) + `ram_reserve_gib`. `disk_required_gib` = artifact size × (1 + `disk_overhead_ratio`). RAM and disk are **never** used to exclude candidates.

### Filtering (GPU-only)

A candidate is kept iff: ≥1 GPU; artifact format/quantization compatible with the runtime; GPU Compute Capability meets the runtime minimum; `per_gpu_required_gib` ≤ per-GPU budget (min free VRAM across cards, minus reserves); multi-GPU obeys homogeneous-GPU / tensor-parallel / attention-head-divisibility rules. Removed filters: task tags, tool-calling, reasoning, commercial-use, user context length, user concurrency, RAM, disk, CPU-only/GGUF, CPU offload, user framework list.

### Frontend (`frontend/`)

Single-page Vue 3 + Vite + TypeScript app.
- **`frontend/src/App.vue`** - Single-page GPU recommendation form (no wizard), results display with prominent per-card VRAM / system RAM / disk / parallel / GPU-match-score stats, model catalog browser, admin console.
- **`frontend/src/api.ts`** - Typed API client with explicit `Resources` / `Performance` / `Recommendation` / `Result` types. Base URL from `VITE_API_BASE`.

### Sync Layer (`sync/`)

Async Python scripts for fetching and normalizing model metadata from multiple sources (unchanged by the GPU-only refactor):
- **`sync/adapters.py`** - `HuggingFaceAdapter`, `HFMirrorAdapter`, `ModelScopeAdapter`, `ManualAdapter`.
- **`sync/normalize.py`** - Organization policy resolution, artifact detection, family key deduplication.
- **`sync/bundle.py`** - `export_bundle()` creates a portable tar.gz catalog with manifest, models.jsonl, checksums.sha256.

### Config Files (`config/`)

- `algorithm.yaml` - Fixed baseline, scoring weights, calibration factors, RAM/disk ratios.
- `runtime_compatibility.yaml` - Per-framework format/quantization/compute-capability rules.
- `domestic_model_orgs.yaml` - Allowed/denied organizations and name aliases.

### Data Files (`data/`)

Static JSON: GPU specs, seed catalog, HuggingFace catalog and file index. The seed catalog is loaded automatically when the database is empty (`seed_if_empty()`).

## Key Design Decisions

- **GPU-only**: The only user inputs that affect results are the GPU list and `top_n`. Same GPU input always yields the same recommendation order.
- **Fixed baseline**: Context (8192 tokens) and concurrency (1) are fixed algorithm constants, not user requirements.
- **Offline-first**: All recommendation logic runs against a local database. The sync layer is a separate offline pipeline.
- **Catalog versioning**: Catalogs are versioned snapshots with atomic activation and rollback. Only one catalog is active at a time.
- **RAM/disk are hints, not gates**: They are always shown but never filter or rank candidates.
- **Chinese-first**: UI and error messages are in Chinese. Model catalog focuses on domestic Chinese model vendors.
- **Performance intervals**: All performance estimates are returned as [low, high] ranges; everything is an estimate, never a measured benchmark.
