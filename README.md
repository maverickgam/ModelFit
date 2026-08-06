# ModelFit

根据 GPU 型号、数量、显存与算力，从本地国内开源模型目录生成可解释的部署推荐。推荐请求不访问公网，性能结果始终以区间和置信度展示。

ModelFit 是 **GPU-only 推荐器**：用户只需填写 GPU 信息，推荐、过滤、排序仅依据 GPU 条件和模型部署元数据。RAM 与磁盘不再由用户填写，也绝不参与候选过滤或排序，仅作为每个推荐方案的部署需求估算展示。不支持 CPU-only 推荐和 CPU Offload。

## Docker Compose 一键部署

安装 Docker 后，在项目目录执行：

```bash
docker compose up -d --build
```

访问 `http://localhost:8080`。默认管理员令牌为 `change-me-local`；对外部署时请设置强令牌：

```bash
MODELFIT_ADMIN_TOKEN='替换为随机强令牌' docker compose up -d --build
```

可通过 `MODELFIT_PORT=9000` 修改访问端口。SQLite 数据保存在 Compose 的 `modelfit-data` 卷中，普通重启和重新构建不会丢失；停止并删除数据可执行 `docker compose down -v`。

## 本地开发

要求 Python 3.11+、Node.js 20+ 与 pnpm。

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/uvicorn backend.app.main:app --reload
```

另一个终端：

```bash
cd frontend
pnpm install
pnpm dev
```

访问 `http://localhost:5173`；API 文档为 `http://localhost:8000/docs`。默认管理员令牌仅供本机演示：`change-me-local`，生产必须设置 `MODELFIT_ADMIN_TOKEN`。

## 验证

```bash
.venv/bin/pytest -q
cd frontend && pnpm run build
```

硬件采集（前端仅消费其中的 `gpus` 数组）：

```bash
python scripts/detect_hardware.py --output hardware.json
```

从 Hugging Face 官方 API 刷新并激活离线模型元数据目录（不下载权重内容）：

```bash
.venv/bin/python scripts/sync_huggingface_catalog.py
```

“模型目录”页面支持当前活动目录的模型新增、编辑和删除；输入管理员令牌后，也可从 ModelScope
同步最新/热门公开文本模型，或按模型名称搜索并添加。ModelScope 导入只读取元数据、配置与文件清单，
不下载模型权重；推荐请求本身仍不访问公网。

## API 示例

### 请求

`POST /api/v1/recommendations`

```json
{
  "gpus": [
    {"model": "NVIDIA GeForce RTX 4090", "count": 1, "vram_gib": 24, "free_vram_gib": 22,
     "compute_capability": 8.9, "memory_bandwidth_gbps": 1008}
  ],
  "top_n": 5
}
```

请求只接受 `gpus` 与 `top_n`。`gpus` 至少一项；CPU、RAM、磁盘、操作系统、任务、上下文、并发、偏好、`allowed_frameworks` 等字段均已移除（即便传入也会被忽略，不影响结果）。未提供 GPU 时返回 422。

### 响应（节选）

```json
{
  "catalog_version": "demo-2026.08.04.1",
  "algorithm_version": "gpu-only-2.1",
  "offline": true,
  "baseline_context_tokens": 8192,
  "baseline_concurrency": 1,
  "estimation_notice": "显存按 8192 Token、1 并发估算；RAM 与磁盘为部署所需容量，不参与推荐筛选。所有性能与开销均为估算区间，不代表真实实测。",
  "hardware": {"gpus": [...], "topology": "SINGLE_GPU", "topology_confidence": "high"},
  "recommendations": [
    {
      "model": "Qwen2.5-Coder-14B-Instruct", "framework": "vllm", "quantization": "AWQ",
      "score": 76.0, "status": "recommended",
      "parallel": {"strategy": "single", "size": 1, "topology": "SINGLE_GPU", "confidence": "high"},
      "resources": {
        "per_gpu_required_gib": 13.2, "system_ram_required_gib": 14.7, "disk_required_gib": 12.1,
        "weights_gib": 9.3, "kv_cache_gib": 1.5, "activation_gib": 0.47, "workspace_gib": 0.74,
        "baseline_context_tokens": 8192, "baseline_concurrency": 1,
        "method": "artifact_size+exact_gqa_kv+configurable_overhead", "confidence": "estimated_medium"
      },
      "performance": {"decode_tokens_per_second": [3.7, 7.7], "prefill_tokens_per_second": [...], "ttft_seconds": [...], "confidence": "estimated_low", "evidence": "..."},
      "reasons": ["逐卡预计占用 13.2 GiB，可用预算 20.5 GiB", "兼容 NVIDIA GeForce RTX 4090 / vllm / AWQ", "预计显存利用率 64%"],
      "deployment_command": "docker run --gpus all --rm -v /models:/models registry.internal/vllm:stable --model /models/Qwen/Qwen2.5-Coder-14B-Instruct --quantization awq --max-model-len 8192"
    }
  ],
  "excluded": [{"model": "Qwen2.5-32B-Instruct", "status": "excluded", "reasons": ["逐卡需要约 26.4 GiB，超过可用预算 20.5 GiB"]}]
}
```

## 算法说明

- 显存按固定基准（8192 Token、单并发）的精确 GQA KV Cache + 权重分片 + activation + workspace + 通信开销 + 安全余量估算。
- 所需最小系统内存 = 权重 × 1.15（加载/映射开销）+ 运行时保留量；所需最小磁盘空间 = Artifact 下载大小 × 1.30。二者仅作部署提示。
- GPU 匹配分 = 显存适配度 × 60% + 带宽性能估算 × 25% + 并行方案利用率 × 15%；确定性次级排序键为分数降序、参数量降序、Artifact ID 升序。
- 当前算法仍是估算，不是实测 Benchmark。

历史开发计划见 `domestic_llm_recommendation_development_plan.md`（当前实现已演进为 GPU-only 推荐）。阶段 8 的无公网生产压测、损坏包演练和正式备份流程尚未执行。
