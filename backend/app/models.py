from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class CatalogVersion(Base):
    __tablename__ = "catalog_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String(80), unique=True)
    schema_version: Mapped[str] = mapped_column(String(16), default="1.0")
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    status: Mapped[str] = mapped_column(String(24), default="ready")
    source_summary_json: Mapped[dict] = mapped_column(JSON, default=dict)
    manifest_sha256: Mapped[str] = mapped_column(String(64))
    signature_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)


class ModelFamily(Base):
    __tablename__ = "model_families"
    id: Mapped[int] = mapped_column(primary_key=True)
    catalog_version_id: Mapped[int] = mapped_column(ForeignKey("catalog_versions.id", ondelete="CASCADE"), index=True)
    canonical_name: Mapped[str] = mapped_column(String(160))
    vendor: Mapped[str] = mapped_column(String(80))
    organization: Mapped[str] = mapped_column(String(80))
    series: Mapped[str] = mapped_column(String(80))
    generation: Mapped[str | None] = mapped_column(String(40), nullable=True)
    parameter_count_total: Mapped[int] = mapped_column(Integer)
    parameter_count_active: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_moe: Mapped[bool] = mapped_column(Boolean, default=False)
    modalities: Mapped[list] = mapped_column(JSON, default=lambda: ["text"])
    task_tags: Mapped[list] = mapped_column(JSON, default=list)
    license: Mapped[str] = mapped_column(String(100), default="unknown")
    commercial_use: Mapped[bool] = mapped_column(Boolean, default=False)
    official: Mapped[bool] = mapped_column(Boolean, default=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    releases: Mapped[list["ModelRelease"]] = relationship(back_populates="family", cascade="all, delete-orphan")


class ModelRelease(Base):
    __tablename__ = "model_releases"
    id: Mapped[int] = mapped_column(primary_key=True)
    family_id: Mapped[int] = mapped_column(ForeignKey("model_families.id", ondelete="CASCADE"), index=True)
    canonical_repo_id: Mapped[str] = mapped_column(String(200))
    display_name: Mapped[str] = mapped_column(String(200))
    architecture: Mapped[str] = mapped_column(String(100))
    model_type: Mapped[str] = mapped_column(String(50), default="instruct")
    release_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    revision: Mapped[str] = mapped_column(String(100), default="main")
    base_model_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    max_context_length: Mapped[int] = mapped_column(Integer)
    sliding_window: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sliding_window_global_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    num_hidden_layers: Mapped[int] = mapped_column(Integer)
    hidden_size: Mapped[int] = mapped_column(Integer)
    num_attention_heads: Mapped[int] = mapped_column(Integer)
    num_key_value_heads: Mapped[int] = mapped_column(Integer)
    head_dim: Mapped[int] = mapped_column(Integer)
    intermediate_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_experts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_experts_per_token: Mapped[int | None] = mapped_column(Integer, nullable=True)
    vocab_size: Mapped[int] = mapped_column(Integer, default=151936)
    tie_word_embeddings: Mapped[bool] = mapped_column(Boolean, default=False)
    chat_template_available: Mapped[bool] = mapped_column(Boolean, default=True)
    tool_calling_supported: Mapped[bool] = mapped_column(Boolean, default=False)
    reasoning_supported: Mapped[bool] = mapped_column(Boolean, default=False)
    multimodal_supported: Mapped[bool] = mapped_column(Boolean, default=False)
    metadata_confidence: Mapped[str] = mapped_column(String(30), default="official_high")
    family: Mapped[ModelFamily] = relationship(back_populates="releases")
    artifacts: Mapped[list["ModelArtifact"]] = relationship(back_populates="release", cascade="all, delete-orphan")
    benchmarks: Mapped[list["BenchmarkScore"]] = relationship(back_populates="release", cascade="all, delete-orphan")


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_release_id: Mapped[int] = mapped_column(ForeignKey("model_releases.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(40))
    source_repo_id: Mapped[str] = mapped_column(String(200))
    source_revision: Mapped[str] = mapped_column(String(100), default="main")
    format: Mapped[str] = mapped_column(String(30))
    quantization: Mapped[str] = mapped_column(String(30))
    dtype: Mapped[str] = mapped_column(String(30))
    filename: Mapped[str] = mapped_column(String(240))
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    total_download_size_bytes: Mapped[int] = mapped_column(BigInteger)
    average_bits_per_weight: Mapped[float] = mapped_column(Float)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    download_url_internal: Mapped[str] = mapped_column(String(500))
    official: Mapped[bool] = mapped_column(Boolean, default=True)
    converter_org: Mapped[str | None] = mapped_column(String(80), nullable=True)
    base_artifact_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    release: Mapped[ModelRelease] = relationship(back_populates="artifacts")


class ModelSource(Base):
    __tablename__ = "model_sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_release_id: Mapped[int] = mapped_column(ForeignKey("model_releases.id", ondelete="CASCADE"))
    source_name: Mapped[str] = mapped_column(String(40))
    source_repo_id: Mapped[str] = mapped_column(String(200))
    source_url: Mapped[str] = mapped_column(String(500))
    raw_metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    content_sha256: Mapped[str] = mapped_column(String(64))
    priority: Mapped[int] = mapped_column(Integer, default=100)


class RuntimeCompatibility(Base):
    __tablename__ = "runtime_compatibility"
    id: Mapped[int] = mapped_column(primary_key=True)
    runtime: Mapped[str] = mapped_column(String(40))
    runtime_version_min: Mapped[str | None] = mapped_column(String(40), nullable=True)
    runtime_version_max: Mapped[str | None] = mapped_column(String(40), nullable=True)
    architecture: Mapped[str] = mapped_column(String(100), default="*")
    format: Mapped[str] = mapped_column(String(30))
    quantization: Mapped[str] = mapped_column(String(30))
    gpu_vendor: Mapped[str] = mapped_column(String(30), default="NVIDIA")
    min_compute_capability: Mapped[float] = mapped_column(Float, default=0)
    supports_single_gpu: Mapped[bool] = mapped_column(Boolean, default=True)
    supports_tensor_parallel: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_pipeline_parallel: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_expert_parallel: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_cpu_offload: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_kv_cache_quant: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(30), default="supported")
    evidence_type: Mapped[str] = mapped_column(String(30), default="manual")
    evidence_source: Mapped[str] = mapped_column(String(500), default="local configuration")
    last_verified_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str] = mapped_column(Text, default="")


class BenchmarkScore(Base):
    __tablename__ = "benchmark_scores"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_release_id: Mapped[int] = mapped_column(ForeignKey("model_releases.id", ondelete="CASCADE"), index=True)
    benchmark_name: Mapped[str] = mapped_column(String(100))
    task_category: Mapped[str] = mapped_column(String(50))
    score: Mapped[float] = mapped_column(Float)
    score_normalized: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(500))
    evidence_type: Mapped[str] = mapped_column(String(30))
    evaluation_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    quantization: Mapped[str | None] = mapped_column(String(30), nullable=True)
    precision: Mapped[str | None] = mapped_column(String(30), nullable=True)
    context_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    release: Mapped[ModelRelease] = relationship(back_populates="benchmarks")


class GpuSpec(Base):
    __tablename__ = "gpu_specs"
    id: Mapped[int] = mapped_column(primary_key=True)
    vendor: Mapped[str] = mapped_column(String(30), default="NVIDIA")
    canonical_name: Mapped[str] = mapped_column(String(100), unique=True)
    architecture: Mapped[str] = mapped_column(String(50))
    compute_capability: Mapped[float] = mapped_column(Float)
    vram_bytes: Mapped[int] = mapped_column(BigInteger)
    memory_bandwidth_gbps: Mapped[float] = mapped_column(Float)
    bf16_supported: Mapped[bool] = mapped_column(Boolean)
    fp8_supported: Mapped[bool] = mapped_column(Boolean)
    fp4_supported: Mapped[bool] = mapped_column(Boolean, default=False)
    tdp_watts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(500))
    last_verified_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RecommendationRun(Base):
    __tablename__ = "recommendation_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    catalog_version_id: Mapped[int] = mapped_column(ForeignKey("catalog_versions.id"))
    request_json: Mapped[dict] = mapped_column(JSON)
    result_json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    duration_ms: Mapped[int] = mapped_column(Integer)
    algorithm_version: Mapped[str] = mapped_column(String(40))
