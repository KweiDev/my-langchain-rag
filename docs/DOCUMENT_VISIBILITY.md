# 资料可见性与缓存

| 可见性 | 可读用户 | 修改与删除 |
|---|---|---|
| `private` | 上传者 | 上传者 |
| `public` | 上传者所属租户内的用户 | 上传者 |

`POST /ingest` 的 JSON 和 `POST /ingest/file` 的表单都接受 `visibility`，默认为 `private`。租户、用户及文档归属由服务端依据 API Key 确定。文档发布完成后对授权用户可见。重复提交同一 `Idempotency-Key` 和内容时可复用上传结果。

私有文档变更使上传者的缓存失效，公开文档变更使同租户的答案缓存失效。其他租户的缓存独立。资料正在写入或读取期间版本发生变化时，应用可能返回 `409`，客户端可重试。`503` 表示当前无法校验依赖状态。

## 验证权限

以同租户的两个不同用户 A、B 和另一租户的用户 C 注册 API Key。启动 API 后执行：

```powershell
python scripts/evaluate_document_visibility.py --cross-tenant
```

按提示输入对应 Key，也可通过本地环境变量 `RAG_TEST_API_KEY`、`RAG_TEST_OTHER_KEY` 和 `RAG_TEST_CROSS_TENANT_KEY` 提供。使用独立配置时为 API 和测试脚本传入同一个 `--env-file`。脚本上传随仓库分发的测试文件，核对授权、文档删除与 Redis 键，并清理本轮上传的文件。测试会调用配置的 LLM。

## 检查未提交资料

上传者可通过 `GET /documents/pending` 查看未完成的上传，再使用原 `Idempotency-Key` 重试。`scripts/recover_document_scope.py --stage inspect` 用于检查 Redis 中的写入状态。执行恢复前先停止该作用域的写入进程，并核对检查返回的资料版本。
