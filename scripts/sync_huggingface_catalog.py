#!/usr/bin/env python3
"""Build and activate the offline catalog from official Hugging Face API metadata."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from backend.app.catalog import import_catalog
from backend.app.db import init_db, session

ROOT = Path(__file__).resolve().parents[1]
API = "https://huggingface.co"
VENDORS = {"Qwen": "Alibaba", "deepseek-ai": "DeepSeek", "zai-org": "ZhipuAI", "moonshotai": "Moonshot AI",
           "MiniMaxAI": "MiniMax", "XiaomiMiMo": "Xiaomi", "Tencent-Hunyuan": "Tencent"}
COMMERCIAL_LICENSES = {"apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0"}


def get_json(url: str) -> dict | list:
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ModelFit-sync/0.1"}), timeout=45) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("unreachable")


def first(data: dict, *names: str, default=None):
    return next((data[name] for name in names if data.get(name) is not None), default)


def tasks(name: str, tags: list[str]) -> list[str]:
    text = (name + " " + " ".join(tags)).lower()
    result = ["chat"]
    if any(word in text for word in ("reason", "thinking", "r1", "qwen3", "glm-5", "glm-4.7", "m2")):
        result.append("reasoning")
    if any(word in text for word in ("coder", "code", "deepseek", "kimi", "glm", "mimo")):
        result.append("coding")
    if any(word in text for word in ("instruct", "chat", "qwen3", "kimi", "glm", "m2")):
        result.append("agent")
    result.append("long_context")
    return result


def normalize(repo_id: str) -> tuple[dict, list[dict]]:
    detail = get_json(f"{API}/api/models/{repo_id}")
    config = get_json(f"{API}/{repo_id}/resolve/main/config.json")
    tree = get_json(f"{API}/api/models/{repo_id}/tree/main?recursive=true&expand=true")
    text_config = config.get("text_config", config)
    files = [{"path": item["path"], "size_bytes": item.get("size", 0), "sha": item.get("oid"),
              "source_url": f"{API}/{repo_id}/resolve/main/{item['path']}"}
             for item in tree if item.get("type") == "file"]
    weights = [item for item in files if item["path"].lower().endswith(".safetensors") and "optimizer" not in item["path"].lower()]
    if not weights:
        raise ValueError("no safetensors weights")

    name = repo_id.split("/", 1)[1]
    organization = repo_id.split("/", 1)[0]
    card = detail.get("cardData") or {}
    license_name = str(card.get("license") or "unknown").lower()
    quant_config = text_config.get("quantization_config") or config.get("quantization_config") or {}
    quant_text = (name + " " + str(quant_config)).lower()
    quantization = "FP8" if "fp8" in quant_text else "AWQ" if "awq" in quant_text else "GPTQ" if "gptq" in quant_text else "BF16"
    bpw = {"FP8": 8.0, "AWQ": 4.5, "GPTQ": 4.5, "BF16": 16.0}[quantization]
    parameters = int((detail.get("safetensors") or {}).get("total") or sum(item["size_bytes"] for item in weights) * 8 / bpw)
    heads = int(first(text_config, "num_attention_heads", "n_head", default=1))
    hidden = int(first(text_config, "hidden_size", "n_embd", "dim", default=heads * 128))
    layers = int(first(text_config, "num_hidden_layers", "n_layer", "num_layers", default=1))
    kv_heads = int(first(text_config, "num_key_value_heads", "n_head_kv", default=heads))
    context = int(first(text_config, "max_position_embeddings", "model_max_length", "seq_length", default=32768))
    architectures = text_config.get("architectures") or config.get("architectures") or [str(config.get("model_type", "unknown"))]
    template = ((detail.get("config") or {}).get("tokenizer_config") or {}).get("chat_template")
    total_size = sum(item["size_bytes"] for item in weights)
    series = name.split("-")[0] if organization != "deepseek-ai" else "DeepSeek"
    model = {
        "canonical_name": name, "vendor": VENDORS.get(organization, organization), "organization": organization, "series": series,
        "parameter_count_total": parameters, "parameter_count_active": first(text_config, "num_active_parameters", default=None),
        "is_moe": bool(first(text_config, "num_experts", "n_routed_experts", "num_local_experts", default=0)),
        "task_tags": tasks(name, detail.get("tags", [])), "license": license_name, "commercial_use": license_name in COMMERCIAL_LICENSES,
        "official": True,
        "release": {"canonical_repo_id": repo_id, "display_name": name, "architecture": architectures[0],
                    "release_date": str(detail.get("createdAt", ""))[:10] or None, "revision": detail.get("sha", "main"),
                    "max_context_length": context, "num_hidden_layers": layers, "hidden_size": hidden,
                    "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": int(first(text_config, "head_dim", default=hidden // heads)),
                    "intermediate_size": first(text_config, "intermediate_size", default=None),
                    "num_experts": first(text_config, "num_experts", "n_routed_experts", "num_local_experts", default=None),
                    "num_experts_per_token": first(text_config, "num_experts_per_tok", "num_experts_per_token", "num_selected_experts", default=None),
                    "vocab_size": int(first(text_config, "vocab_size", default=151936)), "chat_template_available": bool(template),
                    "tool_calling_supported": bool(template and "tool" in template.lower()), "reasoning_supported": "reasoning" in tasks(name, detail.get("tags", [])),
                    "metadata_confidence": "huggingface_api_high"},
        "artifacts": [{"format": "safetensors", "quantization": quantization, "dtype": quantization.lower(),
                       "size_gib": total_size / 1024**3, "bpw": bpw, "filename": next((f["path"] for f in files if f["path"].endswith(".safetensors.index.json")), weights[0]["path"]),
                       "source": "huggingface_api", "official": True, "download_url_internal": f"/models/{repo_id}"}],
    }
    return model, files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()
    repos = json.loads((ROOT / "data/huggingface_models.json").read_text())
    models, file_index, skipped = [], {}, {}
    for index, repo_id in enumerate(repos, 1):
        try:
            model, files = normalize(repo_id)
            models.append(model)
            file_index[repo_id] = files
            print(f"[{index}/{len(repos)}] {repo_id}: {len(files)} files")
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            skipped[repo_id] = str(exc)
            print(f"[{index}/{len(repos)}] skipped {repo_id}: {exc}")
    if not models:
        raise SystemExit("no models fetched")
    now = datetime.now(timezone.utc)
    manifest = {"schema_version": "1.0", "catalog_version": now.strftime("hf-%Y.%m.%d.%H%M%S"), "generated_at": now.isoformat(),
                "sources": [{"name": "huggingface_api", "status": "partial" if skipped else "success", "fetched_at": now.isoformat(), "skipped": skipped}]}
    payload = {"manifest": manifest, "models": models, "gpus": []}
    (ROOT / "data/huggingface_catalog.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    (ROOT / "data/huggingface_file_index.json").write_text(json.dumps(file_index, ensure_ascii=False, indent=2))
    init_db()
    with session() as db:
        import_catalog(db, payload, activate=not args.no_activate)
    print(f"activated {manifest['catalog_version']}: {len(models)} models, {sum(map(len, file_index.values()))} files, {len(skipped)} skipped")


if __name__ == "__main__":
    main()
