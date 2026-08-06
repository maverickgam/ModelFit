import re
from pathlib import Path

import yaml


def load_org_policy(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    aliases = {alias.lower(): canonical for canonical, values in data.get("aliases", {}).items() for alias in values}
    aliases.update({name.lower(): name for name in data.get("allow", [])})
    return {"allow": set(data.get("allow", [])), "aliases": aliases, "deny": {x.lower() for x in data.get("deny", [])}}


def canonical_org(name: str, policy: dict) -> str | None:
    lowered = name.lower()
    if lowered in policy["deny"]:
        return None
    return policy["aliases"].get(lowered)


def artifact_from_file(name: str, size: int) -> dict | None:
    lower = name.lower()
    if lower.endswith(".gguf"):
        quant = next((q for q in ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"] if q.lower() in lower), "unknown")
        return {"format": "gguf", "quantization": quant, "size": size}
    if lower.endswith(".safetensors"):
        quant = next((q for q in ["AWQ", "GPTQ", "FP8", "BF16", "FP16"] if q.lower() in lower), "BF16")
        return {"format": "safetensors", "quantization": quant, "size": size}
    return None


def family_key(vendor: str, series: str, release_name: str) -> str:
    normalized = re.sub(r"(?:-instruct|-chat|-awq|-gptq|-gguf)$", "", release_name, flags=re.I)
    return f"{vendor.lower()}:{series.lower()}:{normalized.lower()}"

