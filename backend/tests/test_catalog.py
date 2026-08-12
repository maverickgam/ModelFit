import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app.catalog import (activate_catalog, create_active_model, delete_active_model, import_catalog, rollback_catalog,
                                 update_active_model, verify_checksums)
from backend.app.models import Base, CatalogVersion, ModelFamily, ModelRelease
from backend.app import modelscope
from backend.app.modelscope import normalize_repo_id


def db_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)()


def payload(version: str, generated: str) -> dict:
    return {"manifest": {"schema_version": "1.0", "catalog_version": version, "generated_at": generated, "sources": []}, "models": []}


def test_activate_and_rollback_are_atomic():
    session = db_session()
    import_catalog(session, payload("v1", "2026-01-01T00:00:00Z"), activate=True)
    import_catalog(session, payload("v2", "2026-02-01T00:00:00Z"), activate=True)
    assert session.scalar(select(CatalogVersion).where(CatalogVersion.is_active)).version == "v2"
    rollback_catalog(session)
    assert session.scalar(select(CatalogVersion).where(CatalogVersion.is_active)).version == "v1"


def test_sha256_verification(tmp_path: Path):
    data = b"safe catalog"
    (tmp_path / "models.jsonl").write_bytes(data)
    (tmp_path / "checksums.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  models.jsonl\n")
    verify_checksums(tmp_path)
    (tmp_path / "models.jsonl").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_checksums(tmp_path)


def test_active_catalog_model_crud():
    session = db_session()
    import_catalog(session, payload("v1", "2026-01-01T00:00:00Z"), activate=True)
    model = {
        "name": "Test-1B", "repo_id": "Test/Test-1B", "organization": "Test", "vendor": "Test",
        "parameter_count_total": 1_000_000_000, "license": "apache-2.0", "commercial_use": True,
        "task_tags": ["chat"], "architecture": "TestForCausalLM", "max_context_length": 8192,
        "num_hidden_layers": 12, "hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 128, "intermediate_size": 4096, "num_experts": None, "num_experts_per_token": None,
        "chat_template_available": True, "artifact_format": "safetensors", "quantization": "BF16",
        "artifact_size_gib": 2, "artifact_filename": "model.safetensors",
    }
    family = create_active_model(session, model)
    model["name"] = "Test-1B-Edited"
    update_active_model(session, family.id, model)
    assert session.get(ModelFamily, family.id).canonical_name == "Test-1B-Edited"
    delete_active_model(session, family.id)
    assert session.get(ModelFamily, family.id) is None


def test_modelscope_import_merges_quantized_artifacts():
    session = db_session()
    import_catalog(session, payload("v1", "2026-01-01T00:00:00Z"), activate=True)
    model = {
        "name": "Test-1B", "repo_id": "Test/Test-1B", "organization": "Test", "vendor": "Test",
        "parameter_count_total": 1_000_000_000, "license": "apache-2.0", "commercial_use": True,
        "task_tags": ["chat"], "architecture": "TestForCausalLM", "max_context_length": 8192,
        "num_hidden_layers": 12, "hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 128, "intermediate_size": 4096, "num_experts": None, "num_experts_per_token": None,
        "chat_template_available": True, "artifact_format": "safetensors", "quantization": "BF16",
        "artifact_size_gib": 2, "artifact_filename": "model.safetensors",
        "artifacts": [
            {"repo_id": "Test/Test-1B", "artifact_format": "safetensors", "quantization": "BF16", "artifact_size_gib": 2, "artifact_filename": "model.safetensors"},
            {"repo_id": "Test/Test-1B-AWQ", "artifact_format": "safetensors", "quantization": "AWQ", "artifact_size_gib": .6, "artifact_filename": "model.safetensors"},
        ],
    }
    first = create_active_model(session, model, source="modelscope")
    second = create_active_model(session, model, source="modelscope")
    assert first.id == second.id
    release = session.query(ModelRelease).filter_by(canonical_repo_id="Test/Test-1B").one()
    assert {item.quantization for item in release.artifacts} == {"BF16", "AWQ"}
    assert len(release.artifacts) == 2


def test_modelscope_repo_id_accepts_only_modelscope_urls():
    assert normalize_repo_id("https://modelscope.cn/models/Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert normalize_repo_id("Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    with pytest.raises(ValueError):
        normalize_repo_id("https://example.com/models/Qwen/Qwen3-8B")


def test_modelscope_search_exact_and_has_no_task_filter(monkeypatch):
    urls = []
    item = {"id": "moonshotai/Kimi-K3", "tasks": ["image-text-to-text"]}

    def get_json(url, optional=False):
        urls.append(url)
        return {"data": item if "/models/moonshotai/Kimi-K3" in url else {"models": [item]}}

    monkeypatch.setattr(modelscope, "_get_json", get_json)
    monkeypatch.setattr(modelscope, "_allowed_organizations", lambda: {"moonshotai"})
    assert modelscope.search_models("https://modelscope.cn/models/moonshotai/Kimi-K3") == [item]
    assert modelscope.search_models("Kimi") == [item]
    assert "filter.task" not in urls[-1]


def test_modelscope_extracts_active_parameter_count_from_model_card():
    assert modelscope._active_parameter_count(
        "<strong>Activated Parameters</strong></td><td>104B</td>"
    ) == 104_000_000_000
    assert modelscope._active_parameter_count("总参数 2.8T，激活参数量 104B") == 104_000_000_000
    assert modelscope._active_parameter_count("Total Parameters: 8B") is None


def test_modelscope_groups_official_quantized_repositories(monkeypatch):
    monkeypatch.setattr(modelscope, "_get_json", lambda url, optional=False: {"data": {"models": [
        {"id": "Qwen/Qwen3-8B"}, {"id": "Qwen/Qwen3-8B-AWQ"}, {"id": "Qwen/Qwen3-8B-FP8"},
        {"id": "someone/Qwen3-8B-GPTQ"}, {"id": "Qwen/Qwen3-VL-8B"},
    ]}})
    assert modelscope._variant_repos("Qwen", "Qwen3-8B") == ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-FP8"]
