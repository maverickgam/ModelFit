from sync.bundle import sync_report
from sync.normalize import artifact_from_file, canonical_org, family_key


def test_normalization_and_artifacts():
    policy = {"allow": {"Qwen"}, "aliases": {"qwen": "Qwen"}, "deny": {"openai"}}
    assert canonical_org("qwen", policy) == "Qwen"
    assert canonical_org("openai", policy) is None
    assert artifact_from_file("model-Q4_K_M.gguf", 10)["quantization"] == "Q4_K_M"
    assert artifact_from_file("model.awq.safetensors", 10)["quantization"] == "AWQ"
    assert family_key("Alibaba", "Qwen3", "Qwen3-8B-Instruct") == "alibaba:qwen3:qwen3-8b"


def test_sync_report_flags_unknown_and_mirrors():
    report = sync_report([{"organization": "unknown", "repo_id": "x/y"}, {"organization": "Qwen", "repo_id": "mirror/q", "base_model": "Qwen/q", "official": False}], {"Qwen"})
    assert report["unrecognized_organizations"] == ["unknown"]
    assert report["suspected_official_mirrors"] == ["mirror/q"]
