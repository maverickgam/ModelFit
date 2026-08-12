import json
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.catalog import import_catalog
from backend.app.engine import ALGORITHM, _decode_parameter_count, _speed_score, _utilization_tier, compatibility, kv_bytes, recommend, resource_estimate
from backend.app.models import Base, ModelRelease
from backend.app.schemas import RecommendationRequest

ROOT = Path(__file__).resolve().parents[2]


def db_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(engine, expire_on_commit=False)()
    import_catalog(session, json.loads((ROOT / "data/seed_catalog.json").read_text()), activate=True)
    return session


def req(gpus: list[dict]) -> RecommendationRequest:
    return RecommendationRequest.model_validate({"gpus": gpus})


RTX4090 = {"model": "NVIDIA GeForce RTX 4090", "count": 1, "vram_gib": 24, "free_vram_gib": 22,
           "compute_capability": 8.9, "memory_bandwidth_gbps": 1008}
H100 = {"model": "NVIDIA H100 80GB", "count": 1, "vram_gib": 80, "free_vram_gib": 78,
        "compute_capability": 9.0, "memory_bandwidth_gbps": 3350}


def budget_for(vram: float, free: float) -> float:
    return free - ALGORITHM["framework_reserve_gib"] - ALGORITHM["user_reserved_vram_gib"]


def test_exact_kv_cache_scales_with_tokens():
    session = db_session()
    release = session.query(ModelRelease).filter_by(canonical_repo_id="Qwen/Qwen3-8B").one()
    assert kv_bytes(release, 2048) == 2 * 36 * 8 * 128 * 2 * 2048
    assert kv_bytes(release, 4096) == 2 * kv_bytes(release, 2048)


def test_multi_gpu_runtime_overhead_uses_local_weight_shard():
    session = db_session()
    release = session.query(ModelRelease).filter_by(canonical_repo_id="Qwen/Qwen3-8B").one()
    artifact = release.artifacts[0]
    single = resource_estimate(release, artifact, 1)
    eight = resource_estimate(release, artifact, 8)
    assert eight["per_gpu_weights_gib"] < single["per_gpu_weights_gib"]
    assert eight["per_gpu_kv_cache_gib"] < single["per_gpu_kv_cache_gib"]
    assert eight["activation_gib"] < single["activation_gib"]
    assert eight["workspace_gib"] < single["workspace_gib"]


def test_utilization_tier_prefers_reasonable_then_tight_then_low():
    resources = [{"per_gpu_required_gib": value} for value in (20, 98, 60)]
    assert sorted(resources, key=lambda item: _utilization_tier(item, 100)) == [resources[2], resources[1], resources[0]]


def test_speed_score_has_diminishing_returns():
    assert _speed_score(ALGORITHM["speed_ref_tokens"]) == 50
    assert _speed_score(2) - _speed_score(1) > _speed_score(20) - _speed_score(19)
    assert _speed_score(1000) < 100


def test_decode_parameter_count_uses_active_moe_parameters():
    session = db_session()
    moe = session.query(ModelRelease).filter_by(canonical_repo_id="Qwen/Qwen3-8B").one()
    moe.family.is_moe = True
    moe.num_experts = 128
    moe.num_experts_per_token = 8
    moe.family.parameter_count_active = 3_000_000_000
    assert _decode_parameter_count(moe) == (3_000_000_000, "catalog active parameters")

    moe.family.parameter_count_active = None
    expected = round(moe.family.parameter_count_total * moe.num_experts_per_token / moe.num_experts)
    assert _decode_parameter_count(moe) == (expected, "active-expert ratio estimate")

    moe.family.is_moe = False
    assert _decode_parameter_count(moe) == (moe.family.parameter_count_total, "total parameters")


def test_single_gpu_returns_recommendations_with_baseline_fields():
    session = db_session()
    result = recommend(session, req([RTX4090]))
    assert result["offline"] is True
    assert result["recommendations"]
    rec = result["recommendations"][0]
    assert rec["deployment_command"].startswith(("docker run", "llama-server"))
    assert "estimated" in rec["performance"]["confidence"]
    resources = rec["resources"]
    for key in ("per_gpu_required_gib", "system_ram_required_gib", "disk_required_gib",
                "baseline_context_tokens", "baseline_concurrency", "kv_cache_gib",
                "activation_gib", "workspace_gib", "weights_gib"):
        assert key in resources
    assert resources["system_ram_required_gib"] > 0
    assert resources["disk_required_gib"] > 0
    assert resources["baseline_context_tokens"] == ALGORITHM["baseline_context_tokens"]
    assert resources["baseline_concurrency"] == ALGORITHM["baseline_concurrency"]
    breakdown = rec["score_breakdown"]
    assert breakdown["weights"] == {"vram_fit": 0.7, "speed": 0.15, "parallel": 0.15}
    assert rec["score"] == round(sum(breakdown[key] * breakdown["weights"][key] for key in breakdown["weights"]), 1)


def test_different_vram_changes_candidates():
    session = db_session()
    big = recommend(session, req([H100]))
    small = recommend(session, req([{"model": "NVIDIA RTX 3060", "count": 1, "vram_gib": 12,
                                     "free_vram_gib": 11, "compute_capability": 8.6, "memory_bandwidth_gbps": 360}]))
    assert big["recommendations"]
    assert small["recommendations"]
    big_params = max(r["parameters"] for r in big["recommendations"])
    small_params = max(r["parameters"] for r in small["recommendations"])
    # 80GB 显存可容纳更大的模型家族
    assert big_params > small_params


def test_vram_insufficient_excludes():
    session = db_session()
    result = recommend(session, req([{"model": "NVIDIA RTX 3060", "count": 1, "vram_gib": 12,
                                      "free_vram_gib": 11, "compute_capability": 8.6, "memory_bandwidth_gbps": 360}]))
    budget = budget_for(12, 11)
    for rec in result["recommendations"]:
        assert rec["resources"]["per_gpu_required_gib"] <= budget
    flat = [reason for item in result["excluded"] for reason in item["reasons"]]
    assert any("预算" in r or "显存" in r for r in flat)


def test_heterogeneous_gpus_are_not_summed_for_tensor_parallel():
    session = db_session()
    result = recommend(session, req([
        {"model": "NVIDIA GeForce RTX 4090", "count": 1, "vram_gib": 24, "free_vram_gib": 22,
         "compute_capability": 8.9, "memory_bandwidth_gbps": 1008},
        {"model": "NVIDIA RTX 3060", "count": 1, "vram_gib": 12, "free_vram_gib": 11,
         "compute_capability": 8.6, "memory_bandwidth_gbps": 360},
    ]))
    assert result["hardware"]["topology"] == "HETEROGENEOUS"
    # 异构多卡不能走 vLLM/SGLang 的 Tensor Parallel
    assert all(rec["framework"] not in {"vllm", "sglang"} for rec in result["recommendations"])
    assert all(rec["parallel"]["strategy"] != "tensor_parallel" for rec in result["recommendations"])
    # 预算取最紧的一张卡，候选不会超过该预算
    budget = budget_for(24, 11)
    for rec in result["recommendations"]:
        assert rec["resources"]["per_gpu_required_gib"] <= budget


def test_ram_and_disk_do_not_filter():
    session = db_session()
    base = recommend(session, req([RTX4090]))
    # 旧字段不再被接受，且不影响结果顺序
    with_extra = recommend(session, RecommendationRequest.model_validate(
        {"gpus": [RTX4090], "top_n": 5, "ram_total_gib": 1, "disk_available_gib": 1, "workload": {"task": "reasoning"}}))
    base_ids = [r["artifact_id"] for r in base["recommendations"]]
    extra_ids = [r["artifact_id"] for r in with_extra["recommendations"]]
    assert base_ids == extra_ids


def test_deterministic_order():
    session = db_session()
    first = recommend(session, req([RTX4090]))
    second = recommend(session, req([RTX4090]))
    assert [r["artifact_id"] for r in first["recommendations"]] == [r["artifact_id"] for r in second["recommendations"]]
    assert [r["score"] for r in first["recommendations"]] == [r["score"] for r in second["recommendations"]]


def test_quantization_requires_gpu_precision_support():
    session = db_session()
    release = session.query(ModelRelease).filter_by(canonical_repo_id="Qwen/Qwen3-8B").one()
    artifact = release.artifacts[0]
    artifact.quantization = "FP8"
    gpu = {"model": "NVIDIA A100", "vram_gib": 80, "compute_capability": 8.0, "mig_profile": None,
           "bf16_supported": True, "fp8_supported": False, "fp4_supported": False}
    assert ("quant", "GPU 不支持 FP8 精度") in compatibility(release, artifact, "vllm", [gpu])
    gpu["fp8_supported"] = True
    assert not any(kind == "quant" for kind, _ in compatibility(release, artifact, "vllm", [gpu]))
