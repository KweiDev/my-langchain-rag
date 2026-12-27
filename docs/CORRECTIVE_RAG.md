# 修正问答

## 查询流程

1. API 验证调用者身份与过滤条件。Redis 命中当前资料版本的答案时，返回已校验的回答与引用。
2. Retrieval Agent 使用同一个 BGE 编码查询，结合 Chroma 的 HNSW 近邻结果和应用内的 BM25 结果，通过 RRF 排序。默认首轮检索 20 个文本块。
3. Verification Agent 每轮最多读取 5 块并检查证据是否充分。按需读取后续候选或关联的相邻块。在可用候选耗尽且满足条件时，针对缺失事实或可独立回答的子问题补查，跳过已读取的块。
4. Response Agent 从可见证据形成带证据 ID 的断言。Verification Agent 解析并校验引用，按需发起受限修正。证据或引用不足时，服务返回拒答。

证据按请求保留并发给模型，Redis 缓存通过文档版本区分资料变更。API 响应的 `correction_trace` 包含检索、读取轮次、模型用量和结束原因。缓存命中时仍可看到原请求的轨迹，本次请求的命中状态以 `cached` 为准。

## 本地验证

按 [README](../README.md) 配置 LLM 和 Redis，再分别启动隔离测试服务与客户端：

```powershell
python scripts/evaluate_manual_rag.py serve
python scripts/evaluate_manual_rag.py run
```

脚本默认使用[测试 PDF](../evaluation/fixtures/manual/sample_manual.pdf)和[问题及证据标注](../evaluation/fixtures/manual/sample_query.json)，输出答复、引用和缓存命中报告。测试服务使用独立索引与临时用户。使用自定义环境文件时，为 `serve` 添加 `--env-file`。测试会调用你配置的 LLM 接口。
