import math
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from .catalog import GIB, active_catalog, active_families
from .models import GpuSpec, ModelArtifact, ModelRelease
from .schemas import GPUInput, RecommendationRequest

ROOT = Path(__file__).resolve().parents[2]
ALGORITHM = yaml.safe_load((ROOT / "config/algorithm.yaml").read_text())
RUNTIMES = yaml.safe_load((ROOT / "config/runtime_compatibility.yaml").read_text())["runtimes"]
FRAMEWORKS = ["vllm", "sglang", "llama.cpp", "transformers"]


def complete_gpus(session: Session, inputs: list[GPUInput]) -> list[dict]:
    specs = {s.canonical_name.lower(): s for s in session.scalars(select(GpuSpec)).all()}
    result = []
    for item in inputs:
        spec = specs.get(item.model.lower())
        compute_capability = item.compute_capability if item.compute_capability is not None else (spec.compute_capability if spec else 0)
        for _ in range(item.count):
            result.append({
                "model": item.model,
                "vram_gib": item.vram_gib,
                "free_vram_gib": item.free_vram_gib or item.vram_gib,
                "compute_capability": compute_capability,
                "memory_bandwidth_gbps": item.memory_bandwidth_gbps or (spec.memory_bandwidth_gbps if spec else 500),
                "bf16_supported": spec.bf16_supported if spec else compute_capability >= 8.0,
                "fp8_supported": spec.fp8_supported if spec else compute_capability >= 8.9,
                "fp4_supported": spec.fp4_supported if spec else compute_capability >= 10.0,
                "mig_profile": item.mig_profile,
                "spec_confidence": "catalog_high" if spec else "user_or_default_low",
            })
    return result


def topology(gpus: list[dict]) -> tuple[str, str]:
    if len(gpus) <= 1:
        return "SINGLE_GPU", "high"
    homogeneous = len({(g["model"].lower(), round(g["vram_gib"], 1), g["compute_capability"], g["mig_profile"]) for g in gpus}) == 1
    return ("UNKNOWN", "medium") if homogeneous else ("HETEROGENEOUS", "low")


def vram_budget(gpus: list[dict]) -> float:
    """每张参与 GPU 的可用显存预算，取所有卡中最紧的一张。"""
    usable = [min(g["vram_gib"], g["free_vram_gib"]) - ALGORITHM["framework_reserve_gib"] - ALGORITHM["user_reserved_vram_gib"] for g in gpus]
    return min(usable)


def kv_bytes(release: ModelRelease, tokens: int, kv_dtype_bytes: int = 2) -> int:
    layers = release.num_hidden_layers
    if release.sliding_window and release.sliding_window < tokens:
        ratio = release.sliding_window_global_ratio or 0.0
        effective_tokens = release.sliding_window * (1 - ratio) + tokens * ratio
    else:
        effective_tokens = tokens
    return int(2 * layers * release.num_key_value_heads * release.head_dim * kv_dtype_bytes * effective_tokens)


def resource_estimate(release: ModelRelease, artifact: ModelArtifact, gpu_count: int) -> dict:
    """估算显存、最小系统内存与最小磁盘空间需求。

    显存基于固定 baseline_context_tokens * baseline_concurrency 的精确 GQA KV Cache，
    叠加权重分片、activation、workspace、多卡通信开销与安全余量。
    最小系统内存覆盖模型加载/映射开销（ram_loading_ratio）与运行时保留量，仅作部署提示。
    最小磁盘空间按 Artifact 下载大小加配置化余量计算。
    RAM 与磁盘均不参与候选过滤。
    """
    baseline_ctx = ALGORITHM["baseline_context_tokens"]
    baseline_conc = ALGORITHM["baseline_concurrency"]
    tokens = baseline_conc * baseline_ctx
    kv = kv_bytes(release, tokens)

    estimated_size = not artifact.total_download_size_bytes
    weights = artifact.total_download_size_bytes or int(release.family.parameter_count_total * artifact.average_bits_per_weight / 8)
    gpu_count = max(gpu_count, 1)
    replicated = int(weights * ALGORITHM["replicated_weight_ratio"])
    per_gpu_weights = math.ceil((weights - replicated) / gpu_count) + replicated
    activation = int(per_gpu_weights * ALGORITHM["activation_ratio"])
    workspace = int(per_gpu_weights * ALGORITHM["workspace_ratio"])
    communication = int(per_gpu_weights * ALGORITHM["communication_ratio"]) if gpu_count > 1 else 0
    per_gpu_kv = math.ceil(kv / gpu_count)
    base_per_gpu = per_gpu_weights + per_gpu_kv + activation + workspace + communication
    per_gpu_required = int(base_per_gpu * (1 + ALGORITHM["safety_margin_ratio"]))

    # 系统内存：模型权重映射加载开销 + 运行时/OS 保留量
    ram_required = int(weights * ALGORITHM["ram_loading_ratio"]) + int(ALGORITHM["ram_reserve_gib"] * GIB)
    disk_required = int((artifact.total_download_size_bytes or weights) * (1 + ALGORITHM["disk_overhead_ratio"]))

    return {
        "method": "artifact_size+tp_sharded_runtime_overhead+exact_gqa_kv" if not estimated_size else "param_bpw_estimate+tp_sharded_runtime_overhead+exact_gqa_kv",
        "confidence": "estimated_medium" if not estimated_size else "estimated_low",
        "weights_gib": round(weights / GIB, 2),
        "per_gpu_weights_gib": round(per_gpu_weights / GIB, 2),
        "replicated_weights_gib": round(replicated / GIB, 2),
        "kv_cache_gib": round(kv / GIB, 2),
        "per_gpu_kv_cache_gib": round(per_gpu_kv / GIB, 2),
        "activation_gib": round(activation / GIB, 2),
        "workspace_gib": round(workspace / GIB, 2),
        "communication_gib": round(communication / GIB, 2),
        "per_gpu_required_gib": round(per_gpu_required / GIB, 2),
        "system_ram_required_gib": round(ram_required / GIB, 2),
        "disk_required_gib": round(disk_required / GIB, 2),
        "baseline_context_tokens": baseline_ctx,
        "baseline_concurrency": baseline_conc,
    }


def compatibility(release: ModelRelease, artifact: ModelArtifact, framework: str, gpus: list[dict]) -> list[tuple[str, str]]:
    """GPU-only 兼容性检查，返回 (类别, 原因) 列表。空列表表示兼容。"""
    rule = RUNTIMES[framework]
    errors: list[tuple[str, str]] = []
    if artifact.format not in rule["formats"]:
        errors.append(("format", f"{framework} 不支持 {artifact.format} 格式"))
    if artifact.quantization not in rule["quantizations"]:
        errors.append(("quant", f"{framework} 未配置 {artifact.quantization} 量化支持"))
    min_cc = min(g["compute_capability"] for g in gpus)
    capability = {"BF16": "bf16_supported", "FP8": "fp8_supported", "FP4": "fp4_supported"}.get(artifact.quantization)
    if capability and not all(g[capability] for g in gpus):
        errors.append(("quant", f"GPU 不支持 {artifact.quantization} 精度"))
    if artifact.quantization == "AWQ" and min_cc < 7.5:
        errors.append(("quant", "AWQ 需要 Turing（Compute Capability 7.5）或更新 GPU"))
    if min_cc < rule["min_compute_capability"]:
        errors.append(("compute", f"GPU Compute Capability {min_cc} 低于 {framework} 要求 {rule['min_compute_capability']}"))
    if len(gpus) > 1 and framework in {"vllm", "sglang"}:
        if len({(g["model"].lower(), round(g["vram_gib"], 1), g["compute_capability"], g["mig_profile"]) for g in gpus}) > 1:
            errors.append(("hetero", "vLLM/SGLang Tensor Parallel 不支持异构 GPU"))
        if not rule["tensor_parallel"] or release.num_attention_heads % len(gpus):
            errors.append(("tp", f"Attention Heads {release.num_attention_heads} 不能按 TP={len(gpus)} 切分"))
    return errors


def _decode_parameter_count(release: ModelRelease) -> tuple[int, str]:
    """Return parameters activated by one decoded token, falling back safely for dense models."""
    family = release.family
    total = family.parameter_count_total
    if family.parameter_count_active and 0 < family.parameter_count_active <= total:
        return family.parameter_count_active, "catalog active parameters"
    if family.is_moe and release.num_experts and release.num_experts_per_token:
        active_experts = min(release.num_experts_per_token, release.num_experts)
        return max(1, round(total * active_experts / release.num_experts)), "active-expert ratio estimate"
    return total, "total parameters"


def performance(release: ModelRelease, artifact: ModelArtifact, gpus: list[dict]) -> dict:
    parameter_count, parameter_source = _decode_parameter_count(release)
    params_b = parameter_count / 1e9
    bandwidth = sum(g["memory_bandwidth_gbps"] for g in gpus)
    quant_factor = 1.5 if artifact.average_bits_per_weight <= 5 else 1.0
    decode = max(0.5, bandwidth / max(params_b * 18, 1) * quant_factor)
    if len(gpus) > 1:
        decode *= 0.85
    prefill_factor = ALGORITHM["prefill_calibration"].get(release.architecture, ALGORITHM["prefill_calibration"]["default"])
    prefill = decode * prefill_factor
    uncertainty = ALGORITHM["performance_uncertainty"]
    baseline_ctx = ALGORITHM["baseline_context_tokens"]
    return {
        "decode_tokens_per_second": [round(decode * (1 - uncertainty), 1), round(decode * (1 + uncertainty), 1)],
        "prefill_tokens_per_second": [round(prefill * (1 - uncertainty), 1), round(prefill * (1 + uncertainty), 1)],
        "ttft_seconds": [round(baseline_ctx / (prefill * (1 + uncertainty)), 2), round(baseline_ctx / (prefill * (1 - uncertainty)), 2)],
        "confidence": "estimated_low",
        "evidence": f"MVP bandwidth/{parameter_source} heuristic using {params_b:.1f}B parameters with {release.architecture} prefill calibration; fixed baseline context {baseline_ctx}, not a measured benchmark",
    }


def deployment_command(release: ModelRelease, artifact: ModelArtifact, framework: str, gpu_count: int) -> str:
    path = f"/models/{release.canonical_repo_id}"
    ctx = ALGORITHM["baseline_context_tokens"]
    if framework == "llama.cpp":
        split = " --split-mode layer" if gpu_count > 1 else ""
        return f"llama-server -m {path}/{artifact.filename} -c {ctx} -ngl 999{split}"
    if framework == "transformers":
        return f"python -m transformers.commands.chat --model_name_or_path {path} --local_files_only"
    tp = f" --tensor-parallel-size {gpu_count}" if gpu_count > 1 else ""
    quant = f" --quantization {artifact.quantization.lower()}" if artifact.quantization not in {"BF16", "FP16"} else ""
    image = "registry.internal/sglang:stable" if framework == "sglang" else "registry.internal/vllm:stable"
    return f"docker run --gpus all --rm -v /models:/models {image} --model {path}{tp}{quant} --max-model-len {ctx}"


def _speed_score(decode_tokens_per_second: float) -> float:
    decode = max(0.0, decode_tokens_per_second)
    return 100 * decode / (decode + ALGORITHM["speed_ref_tokens"])


def gpu_match_score(resource: dict, perf: dict, framework: str, gpus: list[dict], budget: float) -> tuple[float, int, dict]:
    """确定性 GPU 匹配分（0-100）、显存利用率百分比与分数组成。

    显存适配度：奖励在安全余量内充分利用显存（向 target_utilization 逼近），
    贴近上限时按 oversub_penalty 降权，避免推荐贴着显存上限的不稳定方案。
    """
    utilization = resource["per_gpu_required_gib"] / budget if budget > 0 else 1.0
    target = ALGORITHM["target_utilization"]
    if utilization <= target:
        vram_fit = (utilization / target) * 100
    else:
        vram_fit = 100 - (utilization - target) / (1 - target) * ALGORITHM["oversub_penalty"]
    vram_fit = max(0.0, min(100.0, vram_fit))

    decode_mid = (perf["decode_tokens_per_second"][0] + perf["decode_tokens_per_second"][1]) / 2
    speed = _speed_score(decode_mid)

    if len(gpus) == 1 or framework in {"vllm", "sglang"}:
        parallel = 100.0
    else:
        parallel = 75.0

    w = ALGORITHM["weights"]
    breakdown = {"vram_fit": round(vram_fit, 1), "speed": round(speed, 1), "parallel": round(parallel, 1)}
    score = sum(breakdown[key] * w[key] for key in breakdown)
    breakdown["weights"] = w
    return round(score, 1), round(utilization * 100), breakdown


def _parallel_strategy(framework: str, gpu_count: int) -> str:
    if gpu_count > 1 and framework in {"vllm", "sglang"}:
        return "tensor_parallel"
    if gpu_count > 1:
        return "layer_split"
    return "single"


def _utilization_tier(resource: dict, budget: float) -> int:
    utilization = resource["per_gpu_required_gib"] / budget
    if ALGORITHM["preferred_utilization_min"] <= utilization <= ALGORITHM["preferred_utilization_max"]:
        return 0
    return 1 if utilization > ALGORITHM["preferred_utilization_max"] else 2


def recommend(session: Session, request: RecommendationRequest) -> dict:
    catalog = active_catalog(session)
    if not catalog:
        raise ValueError("no active local catalog")
    gpus = complete_gpus(session, request.gpus)
    topology_level, topology_confidence = topology(gpus)
    budget = vram_budget(gpus)
    gpu_names = ", ".join(sorted({g["model"] for g in gpus}))
    candidates, excluded = [], []

    for family in active_families(session):
        release = family.releases[0] if family.releases else None
        if not release or not release.artifacts:
            excluded.append({"model": family.canonical_name, "status": "excluded", "reasons": ["没有可用的 Artifact"]})
            continue
        family_had_candidate = False
        family_fail_reasons: list[str] = []
        for artifact in release.artifacts:
            for framework in FRAMEWORKS:
                errors = compatibility(release, artifact, framework, gpus)
                if errors:
                    family_fail_reasons.extend(msg for _, msg in errors)
                    continue
                resource = resource_estimate(release, artifact, max(1, len(gpus)))
                if resource["per_gpu_required_gib"] > budget:
                    family_fail_reasons.append(f"逐卡需要约 {resource['per_gpu_required_gib']} GiB，超过可用预算 {round(budget, 1)} GiB")
                    continue
                perf = performance(release, artifact, gpus)
                score, util_pct, score_breakdown = gpu_match_score(resource, perf, framework, gpus, budget)
                reasons = [
                    f"逐卡预计占用 {resource['per_gpu_required_gib']} GiB，可用预算 {round(budget, 1)} GiB",
                    f"兼容 {gpu_names} / {framework} / {artifact.quantization}",
                    f"预计显存利用率 {util_pct}%",
                ]
                candidates.append({
                    "family_id": family.id, "release_id": release.id, "artifact_id": artifact.id,
                    "model": release.display_name, "repo_id": release.canonical_repo_id, "task_tags": family.task_tags,
                    "license": family.license, "status": "fits", "score": score, "score_breakdown": score_breakdown,
                    "framework": framework,
                    "quantization": artifact.quantization, "format": artifact.format,
                    "parameters": family.parameter_count_total,
                    "parallel": {"strategy": _parallel_strategy(framework, len(gpus)), "size": max(1, len(gpus)),
                                 "topology": topology_level, "confidence": topology_confidence, "nccl_measured": None},
                    "resources": resource, "performance": perf, "reasons": reasons, "warnings": [],
                    "deployment_command": deployment_command(release, artifact, framework, len(gpus)),
                })
                family_had_candidate = True
        if not family_had_candidate:
            uniq = list(dict.fromkeys(family_fail_reasons)) or ["没有同时满足框架、Compute Capability 与显存要求的 Artifact"]
            excluded.append({"model": family.canonical_name, "status": "excluded", "reasons": uniq[:4]})

    candidates.sort(key=lambda c: (_utilization_tier(c["resources"], budget), -c["score"],
                                   -c["parameters"], c["artifact_id"]))
    deduped: list[dict] = []
    for candidate in candidates:
        if not any(item["family_id"] == candidate["family_id"] for item in deduped):
            deduped.append(candidate)
    recommendations = deduped[: request.top_n]
    if recommendations:
        recommendations[0]["status"] = "recommended"

    baseline_ctx = ALGORITHM["baseline_context_tokens"]
    baseline_conc = ALGORITHM["baseline_concurrency"]
    return {
        "catalog_version": catalog.version,
        "catalog_generated_at": catalog.generated_at.isoformat(),
        "algorithm_version": ALGORITHM["algorithm_version"],
        "offline": True,
        "baseline_context_tokens": baseline_ctx,
        "baseline_concurrency": baseline_conc,
        "hardware": {"gpus": gpus, "topology": topology_level, "topology_confidence": topology_confidence},
        "recommendations": recommendations,
        "excluded": excluded,
        "estimation_notice": f"显存按 {baseline_ctx} Token、{baseline_conc} 并发估算；RAM 与磁盘为部署所需的估算最小容量，不参与推荐筛选。所有性能与开销均为估算区间，不代表真实实测。",
    }
