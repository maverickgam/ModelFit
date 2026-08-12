import json
import html
import os
import re
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = os.getenv("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
COMMERCIAL_LICENSES = {"apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0"}
VENDORS = {"Qwen": "Alibaba", "deepseek-ai": "DeepSeek", "ZhipuAI": "ZhipuAI", "zai-org": "ZhipuAI",
           "moonshotai": "Moonshot AI", "MiniMaxAI": "MiniMax", "XiaomiMiMo": "Xiaomi", "Tencent-Hunyuan": "Tencent"}


def _get_json(url: str, optional: bool = False) -> dict:
    headers = {"User-Agent": "ModelFit-sync/0.1"}
    if token := os.getenv("MODELSCOPE_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            return json.load(response)
    except Exception:
        if optional:
            return {}
        raise


def _get_text(url: str, optional: bool = False) -> str:
    headers = {"User-Agent": "ModelFit-sync/0.1"}
    if token := os.getenv("MODELSCOPE_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            return response.read().decode(errors="replace")
    except Exception:
        if optional:
            return ""
        raise


def normalize_repo_id(value: str) -> str:
    value = value.strip()
    if "://" in value:
        parsed = urlparse(value)
        if parsed.hostname not in {"modelscope.cn", "www.modelscope.cn"}:
            raise ValueError("only modelscope.cn model URLs are accepted")
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 3 or parts[0] != "models":
            raise ValueError("invalid ModelScope model URL")
        value = "/".join(parts[1:3])
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", value):
        raise ValueError("use owner/model or a modelscope.cn model URL")
    return value


def search_models(query: str = "", sort: str = "downloads", limit: int = 10) -> list[dict]:
    query = query.strip()
    if "://" in query or re.fullmatch(r"[^/\s]+/[^/\s]+", query):
        owner, name = normalize_repo_id(query).split("/", 1)
        item = _get_json(f"{ENDPOINT}/openapi/v1/models/{quote(owner)}/{quote(name)}").get("data", {})
        models = [item] if item and not item.get("private") and not item.get("gated") else []
    else:
        params = {"search": query, "sort": sort, "page_size": min(max(limit, 1), 20),
                  "filter.library": "safetensors"}
        models = _get_json(f"{ENDPOINT}/openapi/v1/models?{urlencode(params)}").get("data", {}).get("models", [])
    allowed = _allowed_organizations()
    return [item for item in models
            if str(item.get("id", "")).split("/", 1)[0].lower() in allowed]


def _allowed_organizations() -> set[str]:
    policy = yaml.safe_load((ROOT / "config/domestic_model_orgs.yaml").read_text())
    allowed = set(policy.get("allow", []))
    allowed.update(alias for aliases in policy.get("aliases", {}).values() for alias in aliases)
    return {item.lower() for item in allowed}


def _first(data: dict, *names: str, default=None):
    return next((data[name] for name in names if data.get(name) is not None), default)


def _active_parameter_count(model_card: str) -> int | None:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(model_card)))
    value = r"([\d,]+(?:\.\d+)?)\s*([TMB])"
    labels = r"(?:(?:activated|active)\s+parameters?|激活参数(?:量)?)"
    match = re.search(rf"{labels}.{{0,80}}?{value}", text, re.IGNORECASE)
    if not match:
        match = re.search(rf"{value}.{{0,40}}?{labels}", text, re.IGNORECASE)
        if not match:
            return None
        number, unit = match.group(1), match.group(2)
    else:
        number, unit = match.group(1), match.group(2)
    return round(float(number.replace(",", "")) * {"T": 1e12, "B": 1e9, "M": 1e6}[unit.upper()])


def _task_tags(name: str, source_tasks: list[str]) -> list[str]:
    text = f"{name} {' '.join(source_tasks)}".lower()
    tags = ["chat"]
    if any(x in text for x in ("reason", "thinking", "r1", "qwen3", "glm")):
        tags.append("reasoning")
    if any(x in text for x in ("coder", "code", "deepseek", "glm", "mimo")):
        tags.append("coding")
    if any(x in text for x in ("instruct", "chat", "qwen", "glm", "kimi")):
        tags.append("agent")
    tags.append("long_context")
    return tags


def _base_name(name: str) -> str:
    return re.sub(r"-(?:fp8|fp4|awq(?:-int\d+)?|gptq(?:-int\d+)?)$", "", name, flags=re.IGNORECASE)


def _quantization(name: str, config: dict) -> str:
    text_config = config.get("text_config", config)
    text = f"{name} {text_config.get('quantization_config') or config.get('quantization_config') or {}}".lower()
    return "FP4" if "fp4" in text else "FP8" if "fp8" in text else "AWQ" if "awq" in text else "GPTQ" if "gptq" in text else "BF16"


def _artifact(repo_id: str, config: dict | None = None, files: list[dict] | None = None) -> dict:
    owner, name = repo_id.split("/", 1)
    config = config or _get_json(f"{ENDPOINT}/models/{quote(owner)}/{quote(name)}/resolve/master/config.json")
    if files is None:
        payload = _get_json(f"{ENDPOINT}/api/v1/models/{quote(owner)}/{quote(name)}/repo/files?Revision=master&Recursive=true")
        files = payload.get("Data", {}).get("Files", [])
    weights = [f for f in files if str(f.get("Path", f.get("Name", ""))).lower().endswith(".safetensors")
               and "optimizer" not in str(f.get("Path", f.get("Name", ""))).lower()]
    if not weights:
        raise ValueError("no safetensors weights found")
    quantization = _quantization(name, config)
    return {"repo_id": repo_id, "artifact_format": "safetensors", "quantization": quantization,
            "artifact_size_gib": sum(int(f.get("Size", 0)) for f in weights) / 1024**3,
            "artifact_filename": next((f.get("Path") for f in files if str(f.get("Path", "")).endswith(".safetensors.index.json")),
                                      weights[0].get("Path", weights[0].get("Name")))}


def _variant_repos(owner: str, name: str) -> list[str]:
    base = _base_name(name)
    repos = {f"{owner}/{name}"}
    for query in (base, *(f"{base} {quant}" for quant in ("AWQ", "GPTQ", "FP8", "FP4"))):
        params = {"search": query, "sort": "downloads", "page_size": 20, "filter.library": "safetensors"}
        models = _get_json(f"{ENDPOINT}/openapi/v1/models?{urlencode(params)}").get("data", {}).get("models", [])
        for item in models:
            repo_id = str(item.get("id", ""))
            if "/" not in repo_id:
                continue
            candidate_owner, candidate_name = repo_id.split("/", 1)
            if candidate_owner.lower() == owner.lower() and _base_name(candidate_name).lower() == base.lower():
                repos.add(repo_id)
    return sorted(repos, key=lambda repo: (_quantization(repo.split("/", 1)[1], {}) != "BF16", repo))


def fetch_model(repo_or_url: str) -> dict:
    repo_id = normalize_repo_id(repo_or_url)
    selected_owner, selected_name = repo_id.split("/", 1)
    variants = _variant_repos(selected_owner, selected_name)
    base_name = _base_name(selected_name)
    repo_id = next((item for item in variants if item.split("/", 1)[1].lower() == base_name.lower()), repo_id)
    owner, name = repo_id.split("/", 1)
    if owner.lower() not in _allowed_organizations():
        raise ValueError(f"organization {owner} is not in the domestic-model allowlist")
    detail = _get_json(f"{ENDPOINT}/openapi/v1/models/{quote(owner)}/{quote(name)}").get("data", {})
    if not detail or detail.get("private") or detail.get("gated"):
        raise ValueError("model is missing, private, or gated")
    config = _get_json(f"{ENDPOINT}/models/{quote(owner)}/{quote(name)}/resolve/master/config.json")
    tokenizer = _get_json(f"{ENDPOINT}/models/{quote(owner)}/{quote(name)}/resolve/master/tokenizer_config.json", optional=True)
    file_payload = _get_json(f"{ENDPOINT}/api/v1/models/{quote(owner)}/{quote(name)}/repo/files?Revision=master&Recursive=true")
    files = file_payload.get("Data", {}).get("Files", [])
    weights = [f for f in files if str(f.get("Path", f.get("Name", ""))).lower().endswith(".safetensors")
               and "optimizer" not in str(f.get("Path", f.get("Name", ""))).lower()]
    if not weights:
        raise ValueError("no safetensors weights found")
    text_config = config.get("text_config", config)
    heads = int(_first(text_config, "num_attention_heads", "n_head", default=0))
    hidden = int(_first(text_config, "hidden_size", "n_embd", "dim", default=0))
    layers = int(_first(text_config, "num_hidden_layers", "n_layer", "num_layers", default=0))
    if not heads or not hidden or not layers:
        raise ValueError("config.json lacks layers, hidden size, or attention heads")
    primary = _artifact(repo_id, config, files)
    artifacts = [primary]
    for variant in variants:
        if variant == repo_id:
            continue
        try:
            artifacts.append(_artifact(variant))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    total_size = int(primary["artifact_size_gib"] * 1024**3)
    bpw = {"FP4": 4, "FP8": 8, "AWQ": 4.5, "GPTQ": 4.5, "BF16": 16}[primary["quantization"]]
    parameters = int(detail.get("params") or total_size * 8 / bpw)
    active_parameters = _active_parameter_count(
        _get_text(f"{ENDPOINT}/models/{quote(owner)}/{quote(name)}/resolve/master/README.md", optional=True)
    )
    architectures = text_config.get("architectures") or config.get("architectures") or [str(config.get("model_type", "unknown"))]
    license_name = str(detail.get("license") or "unknown").lower()
    return {
        "name": name, "repo_id": repo_id, "organization": owner, "vendor": VENDORS.get(owner, owner),
        "parameter_count_total": parameters, "parameter_count_active": active_parameters,
        "license": license_name, "commercial_use": license_name in COMMERCIAL_LICENSES,
        "task_tags": _task_tags(name, detail.get("tasks", [])), "architecture": architectures[0],
        "max_context_length": int(_first(text_config, "max_position_embeddings", "model_max_length", "seq_length", default=8192)),
        "num_hidden_layers": layers, "hidden_size": hidden, "num_attention_heads": heads,
        "num_key_value_heads": int(_first(text_config, "num_key_value_heads", "n_head_kv", default=heads)),
        "head_dim": int(_first(text_config, "head_dim", default=hidden // heads)),
        "intermediate_size": _first(text_config, "intermediate_size", default=None),
        "num_experts": _first(text_config, "num_experts", "n_routed_experts", "num_local_experts", default=None),
        "num_experts_per_token": _first(text_config, "num_experts_per_tok", "num_experts_per_token", "num_selected_experts", default=None),
        "artifact_format": primary["artifact_format"], "quantization": primary["quantization"],
        "artifact_size_gib": primary["artifact_size_gib"], "artifact_filename": primary["artifact_filename"],
        "artifacts": artifacts,
        "chat_template_available": bool(tokenizer.get("chat_template")),
    }
