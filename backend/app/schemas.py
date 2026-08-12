from typing import Literal

from pydantic import BaseModel, Field, model_validator


class GPUInput(BaseModel):
    model: str
    count: int = Field(1, ge=1, le=256)
    vram_gib: float = Field(gt=0, le=2048)
    free_vram_gib: float | None = Field(None, gt=0, le=2048)
    compute_capability: float | None = Field(None, ge=0, le=20)
    memory_bandwidth_gbps: float | None = Field(None, gt=0)
    mig_profile: str | None = None

    @model_validator(mode="after")
    def free_not_above_total(self):
        if self.free_vram_gib is not None and self.free_vram_gib > self.vram_gib:
            raise ValueError("free_vram_gib cannot exceed vram_gib")
        return self


class RecommendationRequest(BaseModel):
    """GPU-only 推荐请求：只接受 GPU 列表与返回数量。

    RAM、磁盘、CPU、操作系统、任务、上下文、并发、偏好等字段已移除，
    不再参与候选过滤或排序；RAM 与磁盘仅作为推荐结果中的部署需求估算展示。
    """

    gpus: list[GPUInput] = Field(min_length=1, max_length=64)
    top_n: int = Field(5, ge=1, le=20)


class CatalogArtifactInput(BaseModel):
    repo_id: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    artifact_format: Literal["safetensors", "gguf"] = "safetensors"
    quantization: Literal["BF16", "FP16", "FP8", "FP4", "AWQ", "GPTQ", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    artifact_size_gib: float = Field(gt=0)
    artifact_filename: str = Field(min_length=1, max_length=240)


class CatalogModelInput(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    repo_id: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    organization: str = Field(min_length=1, max_length=80)
    vendor: str = Field(min_length=1, max_length=80)
    parameter_count_total: int = Field(gt=0)
    parameter_count_active: int | None = Field(None, gt=0)
    license: str = Field("unknown", max_length=100)
    commercial_use: bool = False
    task_tags: list[str] = Field(default_factory=lambda: ["chat"])
    architecture: str = Field(min_length=1, max_length=100)
    max_context_length: int = Field(8192, gt=0)
    num_hidden_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    intermediate_size: int | None = Field(None, gt=0)
    num_experts: int | None = Field(None, gt=0)
    num_experts_per_token: int | None = Field(None, gt=0)
    chat_template_available: bool = True
    artifact_format: Literal["safetensors", "gguf"] = "safetensors"
    quantization: Literal["BF16", "FP16", "FP8", "FP4", "AWQ", "GPTQ", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"] = "BF16"
    artifact_size_gib: float = Field(gt=0)
    artifact_filename: str = Field("model.safetensors", min_length=1, max_length=240)
    artifacts: list[CatalogArtifactInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def artifact_pair_supported(self):
        if self.parameter_count_active and self.parameter_count_active > self.parameter_count_total:
            raise ValueError("parameter_count_active cannot exceed parameter_count_total")
        safetensors = {"BF16", "FP16", "FP8", "FP4", "AWQ", "GPTQ"}
        gguf = {"Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}
        if self.quantization not in (safetensors if self.artifact_format == "safetensors" else gguf):
            raise ValueError("quantization is incompatible with artifact_format")
        if any(item.quantization not in (safetensors if item.artifact_format == "safetensors" else gguf) for item in self.artifacts):
            raise ValueError("artifact quantization is incompatible with artifact_format")
        return self


class ModelScopeImportRequest(BaseModel):
    repo_id: str = Field(min_length=1, max_length=500)
