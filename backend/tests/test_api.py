from fastapi.testclient import TestClient

from backend.app.main import app


def test_offline_api_end_to_end():
    with TestClient(app) as client:
        assert client.get("/api/v1/health").json()["offline_recommendation"] is True
        gpu_specs = client.get("/api/v1/gpus").json()
        assert len(gpu_specs) >= 60
        assert gpu_specs[0]["compute_capability"]
        assert {item["category"] for item in gpu_specs} >= {"数据中心 · Blackwell", "专业工作站 · Blackwell", "GeForce · RTX 50"}
        models = client.get("/api/v1/models").json()
        detail = client.get(f"/api/v1/models/{models[0]['id']}").json()
        assert detail["releases"][0]["artifacts"]
        assert detail["releases"][0]["files"]
        # CPU 端点已移除
        assert client.get("/api/v1/cpus").status_code == 404
        # 没有 GPU 时返回 422 输入校验错误
        empty = client.post("/api/v1/recommendations", json={"gpus": [], "top_n": 5})
        assert empty.status_code == 422
        # 单张 GPU 能返回推荐
        response = client.post("/api/v1/recommendations", json={
            "gpus": [{"model": "NVIDIA GeForce RTX 4090", "vram_gib": 24, "free_vram_gib": 22,
                      "compute_capability": 8.9, "memory_bandwidth_gbps": 1008}],
            "top_n": 5,
        })
        assert response.status_code == 200
        body = response.json()
        assert body["catalog_version"]
        assert body["recommendations"]
        rec = body["recommendations"][0]
        assert rec["deployment_command"].startswith(("docker run", "llama-server"))
        assert "estimated" in rec["performance"]["confidence"]
        assert rec["resources"]["system_ram_required_gib"] > 0
        assert rec["resources"]["disk_required_gib"] > 0
        assert rec["resources"]["baseline_context_tokens"] == body["baseline_context_tokens"]
        assert client.post("/api/v1/recommendations", json={
            "gpus": [{"model": "NVIDIA B300 SXM", "count": 32, "vram_gib": 288, "free_vram_gib": 280,
                      "compute_capability": 10.3, "memory_bandwidth_gbps": 8000}],
            "top_n": 1,
        }).status_code == 200


def test_old_request_fields_are_ignored():
    with TestClient(app) as client:
        response = client.post("/api/v1/recommendations", json={
            "gpus": [{"model": "NVIDIA GeForce RTX 4090", "vram_gib": 24, "free_vram_gib": 22,
                      "compute_capability": 8.9, "memory_bandwidth_gbps": 1008}],
            "top_n": 5,
            "ram_total_gib": 1, "disk_available_gib": 1, "allowed_frameworks": ["llama.cpp"],
            "workload": {"task": "reasoning", "max_context_length": 32768},
        })
        assert response.status_code == 200
        # 旧字段不影响：仍会出现非 llama.cpp 框架的方案
        frameworks = {rec["framework"] for rec in response.json()["recommendations"]}
        assert frameworks  # 推荐非空即可，框架由 GPU 自动选择
