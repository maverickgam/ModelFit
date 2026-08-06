# 国内开源大语言模型服务器适配与推荐网站开发计划

> 注：本文档为历史规划。当前实现已演进为 GPU-only 推荐——用户只需填写 GPU，推荐/过滤/排序仅依据 GPU 条件与模型部署元数据；RAM 与磁盘改为部署需求估算；CPU-only 与 CPU Offload 已移除。以下章节保留为原始规划记录。

> 用途：指导 Codex 在当前工作区中开发一个“用户输入服务器配置后，推荐可稳定运行的最佳国内开源大语言模型，并给出部署方案”的网站。  
> 目标环境：公司生产服务器无法访问公网；模型范围以国内开源模型为主；模型元数据、评测数据和兼容数据必须支持离线导入。  
> 建议技术栈：Vue 3 + TypeScript + Vite；FastAPI + Pydantic + SQLAlchemy；PostgreSQL；Redis 可选；Python 3.11+。

---

## 0. Codex 执行规则

Codex 开始开发前必须先执行以下步骤：

1. 检查当前工作区目录、已有代码、依赖、数据库配置和前后端启动方式。
2. 不要凭空重建已有模块；优先复用当前项目的 Vue、FastAPI、用户系统、管理后台和部署方式。
3. 先输出本轮准备修改的文件、数据结构和接口，再开始编码。
4. 每个阶段完成后运行测试、类型检查和构建命令，不要只生成代码。
5. 所有估算结果必须标注来源和置信度，禁止把理论估算显示成真实实测。
6. 用户推荐请求的主流程不得依赖公网。生产环境只读取本地数据库和内部文件。
7. 不在生产服务器执行来自模型仓库的任意 Python 代码，元数据同步时禁止使用 `trust_remote_code=True`。
8. 所有模型源、兼容规则、评分权重和国内组织名单必须可配置，不要散落硬编码在业务逻辑中。
9. 第一版只完成本文档定义的 MVP；高级拓扑、NCCL 实测和多节点能力通过模块接口预留。
10. 每完成一个任务，将本文档对应的 Markdown 任务项勾选。

---

# 1. 产品目标

网站需要回答以下问题：

1. 用户的服务器能加载哪些国内开源大语言模型？
2. 在指定上下文长度、并发量和运行框架下，哪些模型可以稳定运行？
3. 在可运行模型中，哪些模型最适合用户的任务？
4. 推荐使用哪个模型版本、量化格式、推理框架和多 GPU 策略？
5. 推荐结果需要多少 GPU 显存、系统内存和磁盘？
6. 预计生成速度、首 Token 延迟和服务并发能力如何？
7. 为什么推荐这个模型，为什么没有推荐更大的模型？
8. 用户应该使用什么部署命令或 Docker 配置？

产品不能只返回 `can_run=true/false`，至少要区分：

- `unsupported`：模型架构、量化格式或软件环境不支持。
- `insufficient_resources`：显存、内存或磁盘不足。
- `full_gpu`：权重、KV Cache 和运行缓冲均可放入 GPU。
- `partial_offload`：需要 CPU 内存卸载。
- `cpu_only`：只能使用 CPU。
- `runnable_but_slow`：技术上可运行，但速度不适合实际服务。
- `recommended`：能够稳定运行，速度、质量和余量满足用户目标。

---

# 2. 项目范围

## 2.1 MVP 范围

第一版限制为：

- 操作系统：Linux。
- GPU：NVIDIA。
- 模型：国内公开权重的文本生成模型，优先 Instruct、Chat、Reasoning、Coder。
- 推理框架：
  - vLLM
  - SGLang
  - llama.cpp / GGUF
  - Transformers 作为兼容或验证路径
- 模型格式：
  - BF16 / FP16 Safetensors
  - FP8
  - AWQ
  - GPTQ
  - GGUF 常见量化
- 并行方式：
  - 单 GPU
  - 同型号多 GPU Tensor Parallel
  - llama.cpp 层切分
- 输入方式：
  - 用户手动填写服务器配置
- 数据运行方式：
  - 外网同步机采集数据
  - 生成离线数据包
  - 公司生产服务器导入数据包
  - 推荐 API 全程只访问本地数据库

## 2.2 暂不纳入 MVP

以下能力仅预留接口：

- AMD ROCm、华为昇腾、沐曦、壁仞、寒武纪等非 NVIDIA 加速卡。
- Apple Silicon。
- 多节点推理。
- Expert Parallel。
- Pipeline Parallel 的精确性能模型。
- NCCL 自动压测。
- NVLink/NVSwitch 实测带宽。
- 多模态图片、视频 Token 的精确容量计算。
- 自动下载数百 GB 模型到生产服务器。
- 一键远程部署到用户服务器。

---

# 3. 国内模型范围

## 3.1 国内模型组织白名单

将组织名单放在配置文件中，例如：

```yaml
# config/domestic_model_orgs.yaml
allow:
  - Qwen
  - deepseek-ai
  - ZhipuAI
  - zai-org
  - moonshotai
  - MiniMaxAI
  - baichuan-inc
  - 01-ai
  - InternLM
  - Tencent-Hunyuan
  - stepfun-ai
  - XiaomiMiMo
  - OpenBMB
  - THUDM
  - BAAI
  - TeleAI
  - FlagRelease

aliases:
  ZhipuAI:
    - zai-org
    - THUDM
  Qwen:
    - qwen

deny:
  - openai
  - meta-llama
  - google
  - mistralai
  - microsoft
```

注意：

- 上述名单是初始配置，不应写死。
- 同一家公司在 ModelScope、Hugging Face 和官方仓库中的组织名可能不同。
- 每次同步后要生成“未识别组织”和“疑似官方镜像”报告，供管理员审核。
- 社区量化仓库不能直接当作官方仓库，必须保存 `base_model` 和 `converter_org`。

## 3.2 模型类型过滤

默认纳入：

- 通用聊天
- 中文问答
- 推理
- 编程
- Agent / 工具调用
- 长上下文

默认排除，除非用户选择对应任务：

- Embedding
- Reranker
- OCR
- ASR / TTS
- 文生图
- 视频生成
- 分类器
- 测试模型、Tiny Random、CI Fixture
- 只有 Base 权重且无对话模板的模型

模型推荐优先级：

1. 官方 Instruct / Chat / Reasoning 版本。
2. 官方量化版本。
3. 可信转换组织的量化版本。
4. 普通社区量化版本。
5. Base 模型仅在研究或微调模式中显示。

---

# 4. 无公网环境的数据架构

## 4.1 核心原则

生产服务器不能在用户请求期间访问：

- Hugging Face
- HF-Mirror
- ModelScope
- GitHub
- Benchmark 网站
- 模型厂商官网

生产环境的推荐流程必须是：

```text
用户请求
  -> FastAPI
  -> 本地 PostgreSQL
  -> 本地兼容规则
  -> 本地计算引擎
  -> 返回结果
```

数据采集与生产推荐彻底分离。

## 4.2 推荐数据源优先级

### 主源：ModelScope

原因：

- 国内网络可用性通常优于 Hugging Face。
- 国内模型覆盖较完整。
- 提供官方 Python SDK 和 CLI。
- 支持断点续传、并行下载、重试、SHA256 校验、离线模式和缓存。
- 适合作为国内模型元数据与文件的第一来源。

建议使用当前官方客户端：

```bash
pip install modelscope-hub
```

示例：

```bash
ms-hub download Qwen/Qwen3-0.6B \
  --include "config.json" "generation_config.json" "tokenizer_config.json" \
  --local-dir ./metadata/Qwen3-0.6B
```

Python 适配器使用：

```python
from modelscope_hub import HubApi

api = HubApi(
    token=settings.modelscope_token,
    endpoint=settings.modelscope_endpoint,
)

repo = api.get_repo("Qwen/Qwen3-0.6B", "model")
```

不要让业务层直接依赖 SDK 返回结构；统一通过 `ModelSourceAdapter` 转换。

### 备用源：HF-Mirror

HF-Mirror 用于：

- ModelScope 缺少某个国内模型时补充。
- 获取 Hugging Face 风格的 `config.json`、Safetensors 索引或 GGUF 文件信息。
- 与原 Hugging Face repo ID 对齐。
- 获取 ModelScope 中未同步的量化仓库。

环境配置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/huggingface-cache
export HF_HUB_CACHE=/data/huggingface-cache/hub
```

下载示例：

```bash
HF_ENDPOINT=https://hf-mirror.com \
huggingface-cli download Qwen/Qwen3-32B \
  config.json \
  generation_config.json \
  tokenizer_config.json \
  model.safetensors.index.json \
  --local-dir ./metadata/Qwen3-32B
```

注意：

- HF-Mirror 是公益镜像，不应作为唯一生产数据源。
- 不在用户请求链路实时调用 HF-Mirror。
- 所有请求必须有超时、重试、限速和失败降级。
- Gated Repo 仍可能需要 Hugging Face Token；本项目默认排除需要海外账号授权的模型。
- 需要锁定并测试 `huggingface_hub` 版本，避免环境变量行为变化。
- 自建 HTTP 适配器必须显式读取 `HF_ENDPOINT`，不要依赖隐式默认值。

### 第三源：OpenXLab

用于个别国内模型或权重的补充下载。第一版只实现手工映射和 Git LFS 下载，不把它作为主要自动发现源。

```bash
git lfs install
git clone https://code.openxlab.org.cn/<org>/<repo>.git
```

### 第四源：人工维护目录

必须保留人工覆盖能力：

```yaml
# data/manual_models.yaml
models:
  - canonical_id: Qwen/Qwen3.5-35B-A3B
    enabled: true
    source_priority:
      - modelscope
      - hf_mirror
    official_org: Qwen
    task_tags: [chat, reasoning, coding, agent]
    notes: "人工审核"
```

人工配置优先级高于自动抓取，但每一项必须记录修改人、时间和原因。

## 4.3 推荐同步部署模式

### 模式 A：独立外网同步机

```text
外网同步机
  -> ModelScope / HF-Mirror / 官方页面
  -> 数据清洗与校验
  -> 生成 catalog-YYYYMMDD.tar.zst
  -> 上传公司内部对象存储、SFTP 或 U 盘
  -> 生产服务器管理后台导入
```

这是首选模式。

### 模式 B：办公电脑手工同步

当公司没有 DMZ 同步机时：

```bash
python -m catalog_sync sync \
  --sources modelscope,hf_mirror \
  --domestic-only \
  --output catalog-2026-08-04.tar.zst
```

管理员将数据包传入内网后：

```bash
python -m catalog_import import \
  catalog-2026-08-04.tar.zst \
  --verify-signature \
  --activate
```

## 4.4 离线数据包格式

```text
catalog-YYYYMMDD-HHMM.tar.zst
├── manifest.json
├── models.jsonl
├── model_releases.jsonl
├── artifacts.jsonl
├── model_sources.jsonl
├── runtime_compatibility.jsonl
├── benchmark_scores.jsonl
├── gpu_specs.jsonl
├── manual_overrides.jsonl
├── source_snapshots/
│   ├── modelscope/
│   └── hf_mirror/
├── checksums.sha256
└── signature.sig
```

`manifest.json` 至少包含：

```json
{
  "schema_version": "1.0",
  "catalog_version": "2026.08.04.1",
  "generated_at": "2026-08-04T12:00:00+08:00",
  "model_count": 120,
  "sources": [
    {
      "name": "modelscope",
      "status": "success",
      "fetched_at": "2026-08-04T11:00:00+08:00"
    },
    {
      "name": "hf_mirror",
      "status": "partial",
      "fetched_at": "2026-08-04T11:15:00+08:00"
    }
  ],
  "sha256_manifest": "..."
}
```

导入要求：

- 先验证 Schema Version。
- 验证每个文件 SHA256。
- 可选验证 Ed25519 签名。
- 全部导入临时表。
- 运行完整性检查。
- 使用数据库事务一次性切换活动版本。
- 导入失败时保留旧版本，不影响线上推荐。
- 支持回滚到最近三个目录版本。

---

# 5. 系统架构

```text
frontend/
  Vue 3 + TypeScript + Vite

backend/
  FastAPI
  ├── Hardware Input
  ├── Model Catalog
  ├── Runtime Compatibility
  ├── Memory Estimator
  ├── Parallel Planner
  ├── Performance Estimator
  ├── Benchmark Engine
  ├── Recommendation Engine
  └── Deployment Generator

sync/
  ├── ModelScope Adapter
  ├── HF-Mirror Adapter
  ├── OpenXLab Adapter
  ├── Manual Adapter
  ├── Normalizer
  ├── Validator
  └── Bundle Exporter

storage/
  PostgreSQL
  Redis（可选）
  本地离线数据包目录
```

建议目录：

```text
project/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── db/
│   │   ├── hardware/
│   │   ├── catalog/
│   │   ├── runtimes/
│   │   ├── estimators/
│   │   ├── parallel/
│   │   ├── benchmarks/
│   │   ├── ranking/
│   │   ├── deployment/
│   │   └── admin/
│   ├── tests/
│   └── alembic/
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── stores/
│   │   ├── types/
│   │   └── utils/
│   └── tests/
├── sync/
│   ├── adapters/
│   ├── normalizers/
│   ├── validators/
│   ├── exporters/
│   └── tests/
├── config/
├── scripts/
├── docs/
└── docker/
```

---

# 6. 数据库设计

## 6.1 `catalog_versions`

```text
id
version
schema_version
generated_at
imported_at
status
source_summary_json
manifest_sha256
signature_verified
is_active
```

## 6.2 `model_families`

```text
id
canonical_name
vendor
organization
series
generation
parameter_count_total
parameter_count_active
is_moe
modalities
task_tags
license
commercial_use
official
enabled
```

## 6.3 `model_releases`

```text
id
family_id
canonical_repo_id
display_name
architecture
model_type
release_date
revision
base_model_id
max_context_length
sliding_window
sliding_window_global_ratio
num_hidden_layers
hidden_size
num_attention_heads
num_key_value_heads
head_dim
intermediate_size
num_experts
num_experts_per_token
vocab_size
tie_word_embeddings
chat_template_available
tool_calling_supported
reasoning_supported
multimodal_supported
metadata_confidence
```

## 6.4 `model_artifacts`

```text
id
model_release_id
source
source_repo_id
source_revision
format
quantization
dtype
filename
file_size_bytes
total_download_size_bytes
average_bits_per_weight
sha256
download_url_internal
official
converter_org
base_artifact_id
enabled
```

`format` 示例：

- `safetensors`
- `gguf`
- `pytorch_bin`

`quantization` 示例：

- `BF16`
- `FP16`
- `FP8`
- `AWQ`
- `GPTQ`
- `Q4_K_M`
- `Q5_K_M`
- `Q6_K`
- `Q8_0`

## 6.5 `model_sources`

```text
id
model_release_id
source_name
source_repo_id
source_url
raw_metadata_json
fetched_at
content_sha256
priority
```

## 6.6 `runtime_compatibility`

```text
id
runtime
runtime_version_min
runtime_version_max
architecture
format
quantization
gpu_vendor
min_compute_capability
supports_single_gpu
supports_tensor_parallel
supports_pipeline_parallel
supports_expert_parallel
supports_cpu_offload
supports_kv_cache_quant
status
evidence_type
evidence_source
last_verified_at
notes
```

`evidence_type`：

- `official_doc`
- `official_model_card`
- `measured`
- `community_report`
- `estimated`
- `manual`

## 6.7 `benchmark_scores`

```text
id
model_release_id
benchmark_name
task_category
score
score_normalized
source
evidence_type
evaluation_date
quantization
precision
context_length
notes
```

## 6.8 `gpu_specs`

```text
id
vendor
canonical_name
architecture
compute_capability
vram_bytes
memory_bandwidth_gbps
bf16_supported
fp8_supported
fp4_supported
tdp_watts
source
last_verified_at
```

## 6.9 `recommendation_runs`

```text
id
catalog_version_id
request_json
result_json
created_at
duration_ms
algorithm_version
```

---

# 7. 数据同步模块

## 7.1 统一适配器接口

```python
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

class ModelSourceAdapter(ABC):
    name: str

    @abstractmethod
    async def discover_models(self) -> AsyncIterator["RawModelRecord"]:
        ...

    @abstractmethod
    async def fetch_model_detail(self, source_repo_id: str) -> "RawModelRecord":
        ...

    @abstractmethod
    async def list_files(self, source_repo_id: str) -> list["RawFileRecord"]:
        ...
```

业务层不能直接使用 ModelScope 或 Hugging Face 的字段。

## 7.2 ModelScope 发现策略

只同步白名单组织：

```text
Qwen
deepseek-ai
ZhipuAI
moonshotai
MiniMaxAI
...
```

每个组织：

1. 分页读取模型列表。
2. 获取模型详情。
3. 读取仓库文件列表。
4. 下载以下小文件，不下载大权重：
   - `config.json`
   - `generation_config.json`
   - `tokenizer_config.json`
   - `tokenizer.json` 的元数据或大小
   - `model.safetensors.index.json`
   - `README.md`，设置最大大小限制
5. 将配置解析成统一模型结构。
6. 权重总大小优先从文件列表和 Safetensors Index 汇总。

不要在同步阶段下载完整权重，除非管理员显式指定。

## 7.3 HF-Mirror 发现策略

由于项目只比较国内模型，不需要抓取热门全球模型。

采用“组织白名单 + 明确模型 ID”策略：

```text
/api/models?author=Qwen
/api/models?author=deepseek-ai
...
```

如果镜像不支持完整筛选，则使用：

1. 人工模型 ID 列表。
2. ModelScope 中发现的 Hugging Face 映射 ID。
3. 官方模型卡中的 Hugging Face repo ID。
4. 单模型详情 API。

不要使用“全站下载量 Top 300”作为核心发现方式，否则会混入大量国外模型。

## 7.4 数据合并规则

模型唯一标识：

```text
canonical_vendor + canonical_series + normalized_release_name
```

来源优先级：

1. 官方 ModelScope 仓库。
2. 官方 Hugging Face repo 经 HF-Mirror 获取。
3. 官方 GitHub 或模型卡。
4. 可信量化组织。
5. 普通社区仓库。
6. 名称推断。

字段级合并：

- 参数量：官方配置或 Safetensors metadata 优先。
- 上下文：官方 config 优先，模型卡为补充。
- 文件大小：实际文件列表优先。
- 许可证：官方模型卡优先。
- Benchmark：独立评测优先，作者自报仅作为低权重证据。
- 运行框架：官方部署文档优先。
- 量化版本：实际文件存在优先，禁止默认把“预计会有 GGUF”当作可下载文件。

每个字段保存：

```text
value
source
confidence
verified_at
```

---

# 8. 用户硬件输入

## 8.1 手动输入字段

### GPU

```text
型号
数量
每张卡总显存
每张卡当前可用显存（可选）
显存带宽（可选）
Compute Capability（自动补全）
是否同型号
NVLink/NVSwitch（可选）
PCIe 代际（可选）
```

### CPU

```text
型号
物理核心数
Socket 数
AVX2
AVX-512
内存带宽（可选）
NUMA Node 数（可选）
```

### RAM 和磁盘

```text
总 RAM
当前可用 RAM
允许用于模型的 RAM
可用磁盘
磁盘类型
```

### 软件环境

```text
操作系统
NVIDIA Driver
CUDA Driver API 版本
PyTorch CUDA 版本（可选）
目标推理框架
框架版本
Docker 是否可用
```

### 工作负载

```text
任务类型
质量/速度偏好
最大上下文
典型 Prompt 长度
最大输出长度
目标并发
最大 Batch Token
是否需要工具调用
是否需要 Reasoning
是否要求商业使用
是否允许 CPU Offload
```

## 8.2 可选硬件检测 Agent

提供一个只采集硬件、不上传敏感文件的脚本：

```bash
python detect_hardware.py --output hardware.json
```

采集：

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,pci.bus_id --format=csv,noheader,nounits
nvidia-smi topo -m
lscpu -J
numactl --hardware
free -b
df -B1
```

安全要求：

- 不采集主机名、用户名、IP、MAC、进程列表和文件内容。
- 前端导入 JSON 前展示采集字段。
- 后端严格校验 Schema。
- 不执行用户上传的脚本。

---

# 9. 推理框架兼容引擎

## 9.1 硬过滤顺序

```text
模型架构支持
  -> 模型格式支持
  -> 量化 Kernel 支持
  -> GPU 架构支持
  -> Driver / CUDA 支持
  -> 单卡或多卡并行支持
  -> 上下文支持
  -> 资源容量支持
```

任何硬条件失败，返回结构化原因。

## 9.2 MVP 运行框架

### vLLM

检查：

- 架构是否在兼容矩阵中。
- 格式和量化是否支持。
- Compute Capability。
- Tensor Parallel Size。
- Attention Heads 是否可整除。
- KV Heads 的切分或复制策略。
- 模型卡要求的最小 vLLM 版本。
- 特殊解析器、工具调用或 Reasoning 参数。

### SGLang

与 vLLM 分开维护版本兼容，不假设两者完全一致。

### llama.cpp

检查：

- 是否存在真实 GGUF Artifact。
- 量化类型。
- CUDA、Vulkan 或 CPU 后端。
- 多卡使用层切分或 Row Split。
- 异构 GPU 时标记低置信度。

### Transformers

仅作为：

- 新架构临时验证路径。
- 单机研究使用。
- `device_map="auto"` 层切分。

不要把 `device_map="auto"` 标记为 Tensor Parallel。

---

# 10. 模型内存计算

## 10.1 权重内存

优先级：

```text
真实文件总大小
  > Safetensors Index 汇总
  > 实际平均 BPW
  > 参数量 × 经验字节数
```

```python
weight_bytes = artifact.total_download_size_bytes or (
    parameter_count * average_bits_per_weight / 8
)
```

返回计算方法与置信度。

## 10.2 精确 KV Cache

```text
单 Token KV 字节
=
2
× num_hidden_layers
× num_key_value_heads
× head_dim
× kv_dtype_bytes
```

总 KV：

```text
KV Cache
=
单 Token KV 字节
× total_cached_tokens
```

保守值：

```text
total_cached_tokens
=
target_concurrency
× max_context_length
```

建议值：

```text
total_cached_tokens
=
target_concurrency
× (p95_prompt_tokens + p95_output_tokens)
```

必须同时返回保守上界、典型估算、KV 类型和置信度。

## 10.3 激活、Workspace 与框架开销

MVP 使用可配置经验模型。所有经验参数必须可配置，并保存算法版本。

## 10.4 GPU 显存预算

```text
usable_vram
=
min(total_vram, current_free_vram or total_vram)
- user_reserved_vram
- framework_reserve
```

不要用原始总显存直接判断。

## 10.5 RAM

分别计算：

- CPU Offload 权重。
- CPU KV Cache。
- 模型加载峰值。
- 系统和其他服务预留。

## 10.6 磁盘

至少要求：

```text
直接下载：model_download_size × 1.3
需要格式转换：source_size + target_size + 临时空间
```

---

# 11. 并发与 Batch 容量

输入：

```text
target_concurrency
p95_prompt_tokens
p95_output_tokens
max_context_length
max_num_batched_tokens
max_num_seqs
```

输出：

```text
理论最大并发
建议稳定并发
不同上下文下的建议并发
典型负载 KV 占用
最坏情况 KV 占用
```

稳定系数第一版默认 `0.8`，可配置。

---

# 12. 多 GPU 规划

## 12.1 同构判断

同构 GPU 条件：

- 厂商相同。
- 标准化型号相同。
- Compute Capability 相同。
- 显存容量差异不超过 2%。
- MIG 配置一致。

## 12.2 Tensor Parallel 检查

至少检查：

```python
num_attention_heads % tp_size == 0
```

根据运行框架规则进一步检查 KV Heads、量化 Kernel、模型架构、GPU 数和逐卡显存。

## 12.3 多 GPU 显存

不能简单相加。必须逐卡计算：

```text
per_gpu_required
=
sharded_weights
+ replicated_weights
+ per_gpu_kv
+ activation
+ workspace
+ communication_buffer
+ safety_margin
```

## 12.4 拓扑分级

- `NVSWITCH`
- `NVLINK`
- `PCIE_SAME_SWITCH`
- `PCIE_SAME_ROOT`
- `PCIE_CROSS_NUMA`
- `UNKNOWN`

第一版可以只用于置信度和惩罚，不必精确预测 NCCL 带宽。

## 12.5 异构 GPU

第一版规则：

- vLLM / SGLang Tensor Parallel 默认不支持异构 GPU。
- llama.cpp Layer Split 允许，但标记低置信度。
- 优先使用同构子集，不强行加入所有 GPU。

---

# 13. 性能估算

输出：

- Decode Token/s
- Prefill Token/s
- TTFT
- 单请求延迟
- 总吞吐
- 置信区间

置信度：

- `measured_high`
- `calibrated_medium`
- `estimated_low`
- `unknown`

前端必须显示区间，禁止只显示一个看似精确的数字。

---

# 14. 模型质量与推荐评分

## 14.1 硬过滤

以下任一失败则淘汰：

- 非国内白名单模型。
- 许可证不满足。
- 架构或量化不受目标框架支持。
- Driver / CUDA 不兼容。
- 上下文不足。
- 显存、内存或磁盘不足。
- TP 约束不满足。
- 预计速度低于用户硬门槛。

## 14.2 推荐评分

```text
总分
=
任务能力
+ 通用质量
+ 运行速度
+ 并发能力
+ 显存余量
+ 兼容可信度
+ 来源可信度
+ 许可证适配
- Offload 惩罚
- 低置信度惩罚
- 异构多卡惩罚
```

支持：

- `quality_first`
- `balanced`
- `speed_first`
- `max_concurrency`
- `long_context`

## 14.3 家族去重

同一模型家族主列表只保留最佳部署方案，详情显示 BF16、FP8、AWQ、GPTQ、GGUF 等替代方案。

---

# 15. 推荐 API

## 15.1 `POST /api/v1/recommendations`

请求应包含：

- GPU 列表与显存。
- CPU、RAM、磁盘。
- OS、Driver、CUDA。
- 任务、上下文、输出长度、并发。
- 允许的框架。
- 是否允许 CPU Offload。
- 商业许可要求。

响应应包含：

- 目录版本与算法版本。
- Top N 推荐。
- 最佳模型 Artifact。
- 运行框架与并行方式。
- 逐卡显存、RAM、磁盘。
- 目标并发与建议并发。
- 速度范围与置信度。
- 推荐原因、警告和排除原因。
- 内网部署命令。

## 15.2 其他接口

```text
GET  /api/v1/models
GET  /api/v1/models/{id}
GET  /api/v1/gpus
POST /api/v1/hardware/validate
GET  /api/v1/catalog/status
GET  /api/v1/catalog/versions
POST /api/v1/admin/catalog/import
POST /api/v1/admin/catalog/{version}/activate
POST /api/v1/admin/catalog/{version}/rollback
```

---

# 16. 前端页面

## 16.1 配置向导

步骤：

1. GPU。
2. CPU、RAM 和磁盘。
3. 软件环境。
4. 使用场景。
5. 上下文和并发。
6. 推荐偏好。

支持手工填写、上传 `hardware.json`、保存常用服务器配置。

## 16.2 推荐结果页

显示：

- 模型名称与任务标签。
- 推荐量化和框架。
- 单卡或多卡方案。
- 总分。
- 显存、RAM、磁盘。
- 并发能力。
- 预计速度与区间。
- 许可证。
- 数据更新时间。
- 推荐与排除原因。
- 部署命令。

## 16.3 管理后台

- 当前目录版本。
- 数据源同步状态。
- 离线包上传、导入、激活和回滚。
- 国内组织白名单。
- 模型人工覆盖。
- Runtime 兼容规则。
- Benchmark 导入。
- 推荐权重编辑。
- 导入日志。

---

# 17. 内部模型仓库

生产服务器不能直接下载公网模型。建议使用：

- MinIO
- Nexus Repository
- Artifactory
- 内部 HTTP 文件服务
- 内部 Git LFS

模型同步流程：

1. 外网同步机下载经过批准的模型。
2. 校验 SHA256。
3. 上传内部仓库。
4. 更新 `download_url_internal`。
5. 生产部署只使用内部地址。
6. 禁止用户输入任意外部 URL 让服务器下载。

---

# 18. 安全与合规

- 结构化保存模型许可证和商业使用限制。
- Token 使用环境变量或 Secret Manager。
- 不保存明文 ModelScope/Hugging Face Token。
- 不执行模型仓库 Python 代码。
- 不自动启用 `trust_remote_code=True`。
- README 只按文本解析并限制大小。
- 防止压缩包路径穿越。
- 离线包校验哈希，可选签名。
- 管理后台导入需要管理员权限。
- 用户硬件信息默认不长期保存。
- 日志不得记录 Token、签名 URL 和敏感硬件文件。

---

# 19. 测试计划

## 19.1 单元测试

- ModelScope 和 HF-Mirror 数据解析。
- 参数量、MoE、GGUF、AWQ、GPTQ、FP8 识别。
- 权重与 KV Cache。
- Sliding Window。
- GPU、RAM、磁盘预算。
- TP 约束。
- 异构 GPU。
- 许可证过滤。
- 模型家族去重。
- 推荐评分。

## 19.2 集成测试

- 离线包生成、校验、导入和回滚。
- 断网环境推荐。
- 数据源部分失败。
- ModelScope 与 HF-Mirror 合并。
- 管理后台版本切换。
- 部署命令生成。

## 19.3 关键场景

- 单张 24GB GPU：上下文和并发变化必须影响结果。
- 两张同型号 GPU：检查 TP 和逐卡显存。
- 24GB + 12GB：不能当作 36GB 同构显存。
- CPU-only：只推荐合适的 GGUF，并标记低速。
- 完全断网：网站和推荐 API 正常。

---

# 20. 分阶段开发任务

## 阶段 0：项目检查与设计

- [x] 检查工作区结构和已有功能。
- [x] 确认前后端、数据库和部署方式。
- [x] 创建离线目录 ADR。
- [x] 创建数据源 ADR。
- [x] 创建 ER 图和 OpenAPI 草案。
- [x] 创建算法版本规则。

## 阶段 1：数据库和目录版本

- [x] 建立 SQLAlchemy Models。
- [x] 创建 Alembic Migration。
- [x] 实现目录版本表。
- [x] 实现临时表导入。
- [x] 实现事务激活和回滚。
- [x] 实现 SHA256 校验。
- [x] 实现管理接口。

## 阶段 2：国内模型同步

- [x] 实现 `ModelSourceAdapter`。
- [x] 实现 ModelScope Adapter。
- [x] 实现 HF-Mirror Adapter。
- [x] 实现 Manual Adapter。
- [x] 实现国内组织白名单。
- [x] 实现模型归一化和家族分组。
- [x] 实现配置文件解析和 Artifact 汇总。
- [x] 实现同步报告和离线包导出。

## 阶段 3：硬件和工作负载

- [x] 创建硬件和工作负载 Schema。
- [x] 实现 GPU 规格补全。
- [x] 实现手工输入页面。
- [x] 实现 `hardware.json` 导入。
- [x] 实现硬件检测 Agent。
- [x] 实现输入安全校验。

## 阶段 4：资源计算引擎

- [x] 实现权重计算。
- [x] 实现精确 KV Cache。
- [x] 实现 Sliding Window。
- [x] 实现激活和 Workspace。
- [x] 实现 GPU、RAM、磁盘预算。
- [x] 实现并发容量。
- [x] 返回计算明细和置信度。

## 阶段 5：框架兼容和多 GPU

- [x] 实现 Runtime Compatibility Engine。
- [x] 实现 vLLM、SGLang、llama.cpp、Transformers 规则。
- [x] 实现 TP Head 约束。
- [x] 实现逐卡显存检查。
- [x] 实现异构 GPU 策略。
- [x] 实现拓扑置信度。
- [x] 预留 NCCL 实测字段。

## 阶段 6：性能和评分

- [x] 实现 Decode 估算。
- [x] 实现 Prefill 校准接口。
- [x] 实现置信区间。
- [x] 实现 Benchmark 导入和证据等级。
- [x] 实现任务评分和推荐模式。
- [x] 实现家族去重和解释生成。

## 阶段 7：前端与部署方案

- [x] 实现配置向导。
- [x] 实现推荐列表和模型对比。
- [x] 实现计算明细和排除原因。
- [x] 实现部署命令生成。
- [x] 实现目录新鲜度提示。
- [x] 实现管理后台导入和回滚。

## 阶段 8：离线生产验证

- [ ] 无公网 E2E 测试。
- [ ] 模拟目录过期和数据包损坏。
- [ ] 模拟部分模型缺少 config。
- [ ] 进行性能压测。
- [ ] 完成生产部署、备份和回滚文档。

---

# 21. MVP 完成标准

1. 用户输入 NVIDIA 服务器硬件、上下文和并发。
2. 系统只从本地数据库读取国内模型目录。
3. ModelScope 与 HF-Mirror 可在外网同步机生成离线目录。
4. 生产环境可校验并导入离线包。
5. 能计算权重、KV Cache、激活、Workspace、RAM 和磁盘。
6. 能判断单卡和同型号多卡。
7. 能检查基础 Tensor Parallel 约束。
8. 能区分 vLLM、SGLang、llama.cpp 和 Transformers。
9. 能返回 Top 5 国内模型及最佳部署版本。
10. 能解释推荐原因和排除原因。
11. 能生成只使用内部路径的部署命令。
12. 所有估算显示置信度和数据版本。
13. 完全断网时网站仍能正常运行。

---

# 22. 后续增强

- KTransformers CPU+GPU 混合部署。
- 大型国内 MoE 的 Expert Parallel。
- NVLink/NVSwitch 自动检测。
- NCCL Tests 自动压测。
- NUMA 和 GPU 亲和性规划。
- 多节点推理。
- 国产 AI 加速卡。
- 多模态模型容量。
- 实际部署 Benchmark 回传。
- 成本、功耗和机房预算。
- 内部模型自动下载审批。
- Kubernetes、Slurm 和 Docker Compose 配置生成。

---

# 23. 参考资料

- HF-Mirror 使用说明：`https://hf-mirror.com/`
- Hugging Face Hub 文档：`https://huggingface.co/docs/huggingface_hub/`
- ModelScope Hub 官方客户端：`https://github.com/modelscope/modelscope_hub`
- ModelScope 文档：`https://modelscope.cn/docs`
- OpenXLab 模型下载：`https://openxlab.org.cn/docs/models/下载模型.html`
- whichllm：`https://github.com/Andyyyy64/whichllm`

> 外部接口、SDK 方法和模型框架兼容性会变化。同步端必须锁定依赖版本，并在升级前运行集成测试；生产推荐规则必须携带版本号和验证时间。
