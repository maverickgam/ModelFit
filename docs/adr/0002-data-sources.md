# ADR 0002：数据源与合并

状态：已接受（MVP）

发现顺序为 ModelScope、HF-Mirror、人工目录。适配器统一输出 `RawModelRecord`，业务层不接触 SDK 字段。组织白名单和别名来自 `config/domestic_model_orgs.yaml`；人工覆盖优先，但必须随离线包保留来源。社区量化必须记录 `base_model` 与 `converter_org`，不能冒充官方 Artifact。

同步只获取配置、索引、文件列表和有限大小的 README，不下载权重，不使用 `trust_remote_code`。生产服务没有同步代码调用路径。

