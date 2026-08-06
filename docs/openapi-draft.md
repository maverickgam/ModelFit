# OpenAPI 草案

运行服务后，机器可读规范位于 `/openapi.json`，交互文档位于 `/docs`。

- `POST /api/v1/recommendations`：输入 GPU 列表与 `top_n`（GPU-only），返回 Top N、排除原因、资源/性能区间和内网部署命令。RAM 与磁盘为部署需求估算，不参与筛选。
- `POST /api/v1/hardware/validate`：严格校验并补全 GPU 规格；未提供 GPU 时返回 422。
- `GET /api/v1/models[/{id}]`、`GET /api/v1/gpus`：读取活动目录。
- `GET /api/v1/catalog/status`、`GET /api/v1/catalog/versions`：目录状态与新鲜度。
- `POST /api/v1/admin/catalog/import`：上传并校验离线包，不自动激活。
- `POST /api/v1/admin/catalog/{version}/activate|rollback`：管理员目录切换。

推荐请求只接受 `gpus`（至少一项）与 `top_n`；CPU、RAM、磁盘、软件环境、任务、上下文、并发、偏好、`allowed_frameworks` 等字段均已移除。`GET /api/v1/cpus` 已删除。

管理写接口要求 `X-Admin-Token`，生产必须通过 `MODELFIT_ADMIN_TOKEN` 修改默认值。

