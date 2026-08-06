# ER 图

```mermaid
erDiagram
  CATALOG_VERSIONS ||--o{ MODEL_FAMILIES : contains
  MODEL_FAMILIES ||--o{ MODEL_RELEASES : groups
  MODEL_RELEASES ||--o{ MODEL_ARTIFACTS : provides
  MODEL_RELEASES ||--o{ MODEL_SOURCES : evidenced_by
  MODEL_RELEASES ||--o{ BENCHMARK_SCORES : scored_by
  CATALOG_VERSIONS ||--o{ RECOMMENDATION_RUNS : records
  CATALOG_VERSIONS { int id PK string version bool is_active string manifest_sha256 }
  MODEL_FAMILIES { int id PK int catalog_version_id FK string canonical_name int parameter_count_total }
  MODEL_RELEASES { int id PK int family_id FK string architecture int max_context_length }
  MODEL_ARTIFACTS { int id PK int model_release_id FK string format string quantization int total_download_size_bytes }
```

`runtime_compatibility` 与 `gpu_specs` 是独立的版本化参考数据；首版由离线目录和配置导入。

