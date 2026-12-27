# LangChain RAG Production Pipeline

面向中文工业文档的 RAG 服务，支持跨页表格与脚注问答，并将引用定位到原文。

## 项目特色

- **结构化入库**：解析 PDF、DOCX 和 TXT，保留表格和页码，使用本地 BGE 生成向量。
- **混合检索**：用 RRF 融合 HNSW 向量召回和 BM25 关键词召回，支持限定文档来源。
- **修正问答**：先召回 20 块，每轮最多读取 5 块。按证据充分性决定是否继续读取，保留跨轮证据，按需针对缺失子问题重召回。
- **可验证引用**：回答附原文引用和位置，证据不足时拒答。
- **多租户隔离**：资料可设为私有或租户内共享，仅上传者可修改和删除。支持幂等入库和按权限范围失效的 Redis 缓存。

## Agent 调用流程

| Agent | 职责 |
|---|---|
| **Ingestion Agent** | 解析、分块、向量化并发布资料 |
| **Retrieval Agent** | 用 BGE 编码问题，融合 HNSW 与 BM25 排名并按需补查 |
| **Verification Agent** | 判断证据是否充分，保留跨轮证据并校验引用 |
| **Response Agent** | 根据证据生成带出处的回答 |

```mermaid
flowchart LR
    Upload[上传文档] --> Ingestion[Ingestion Agent] --> Index[(Chroma)]
    Question[用户提问] --> Cache{Redis 缓存}
    Cache -->|命中| Answer[返回答案和引用]
    Cache -->|未命中| Retrieval[Retrieval Agent]
    Index -.-> Retrieval
    Retrieval --> Verify[Verification Agent]
    Verify -->|需要更多证据| Retrieval
    Verify -->|证据充分| Response[Response Agent]
    Verify -->|证据不足且预算用尽| Abstain[返回证据不足]
    Response --> Check[Verification Agent 校验引用]
    Check -->|有效| Answer
    Check -->|无法验证| Abstain
```

## 快速启动

运行配置使用本地 BGE 编码、Chroma 存储、HNSW 与 BM25 混合检索、修正 RAG 和 Redis。需要 Python 3.11 或更新版本。请在同一个 Python 环境中，从项目根目录运行以下 PowerShell 命令。用容器启动 Redis 时需要 Docker。

### 1. 安装依赖并下载 BGE

```powershell
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -c "from huggingface_hub import snapshot_download; from src.retrieval.embeddings import BGE_REVISION; snapshot_download('BAAI/bge-large-zh-v1.5', revision=BGE_REVISION, allow_patterns=['*.json','*.txt','*.model','*.tiktoken','*.safetensors','pytorch_model*.bin'], ignore_patterns=['onnx/*','openvino/*','images/*'])"
```

已有 `.env` 时保留原文件。迁移旧项目时，从 `.env.example` 创建新配置，只迁移部署参数和密钥，使用新的 `CHROMA_PERSIST_DIR` 并重新导入原文件。启动时会提示与正式配置冲突的旧选项。

### 2. 启动 Redis

已有 Redis 服务时，在 `.env` 中设置对应的 `REDIS_URL`。首次创建容器且本机 `6379` 端口空闲时执行：

```powershell
docker run -d --name rag-redis -p 127.0.0.1:6379:6379 -v rag_redis_data:/data redis:7-alpine redis-server --appendonly yes --maxmemory-policy noeviction
docker exec rag-redis redis-cli ping
```

确认 `PING` 返回 `PONG`。如果 `rag-redis` 容器已经创建但处于停止状态，使用 `docker start rag-redis` 启动。

### 3. 配置自己选择的 LLM

选择支持 JSON Schema 结构化输出的模型接口。在 `.env` 中填写 API 基础地址、密钥和模型 ID。默认使用 Chat Completions，通过 Responses API 接入时设置 `GENERATION_API_FORMAT=responses`。

```dotenv
OPENAI_BASE_URL=https://api.example.com/v1
OPENAI_API_KEY=your-api-key
GENERATION_MODEL=your-model-id
```

### 4. 注册用户并启动 API

```powershell
python scripts/create_api_key.py --tenant team-a --user alice --register
python scripts/run_api.py
```

使用独立配置文件时，注册用户、启动 API 和运行现场验证脚本都可通过 `--env-file` 指定同一个文件。

## 上传与提问

仓库附带[两页测试手册](evaluation/fixtures/manual/sample_manual.pdf)和[问题、标准答案及证据页码](evaluation/fixtures/manual/sample_query.json)。使用注册用户时生成的客户端 API Key。

```powershell
$api = 'http://127.0.0.1:8000'
$sample = Get-Content 'evaluation/fixtures/manual/sample_query.json' -Encoding UTF8 -Raw | ConvertFrom-Json
$pdf = (Resolve-Path "evaluation/fixtures/manual/$($sample.file)").Path
$key = Read-Host '输入客户端 API Key'
$headers = @{ 'X-API-Key' = $key }
$number = "$($sample.document_number)-" + [guid]::NewGuid().ToString('N').Substring(0, 8)

curl.exe --fail-with-body -H "X-API-Key: $key" -H "Idempotency-Key: $number" -F "file=@$pdf;type=application/pdf" -F "document_number=$number" -F 'visibility=private' "$api/ingest/file"

$body = @{ query = "仅依据文件编号为 $number 的资料，$($sample.question)"; top_k = 5; use_cache = $true } | ConvertTo-Json
$reply = Invoke-WebRequest "$api/query" -UseBasicParsing -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
[Text.Encoding]::UTF8.GetString($reply.RawContentStream.ToArray()) | ConvertFrom-Json
```

复问可通过 `cached` 查看是否命中缓存，引用见 `claims` 和 `sources`。完整接口见 [API 文档](http://127.0.0.1:8000/docs)。

### 自动验证

保持 Redis 运行并配置 LLM。发布前验收会运行回归测试，并使用临时索引和空闲的 Redis DB 15 验证 PDF 问答、引用、缓存和跨租户隔离。脚本会调用已配置的 LLM，并打印报告路径。

```powershell
python -m pip install -r requirements-dev.txt
python scripts/verify_release.py
```

使用独立配置时加 `--env-file`。Redis DB 15 已占用时，通过 `--redis-db` 指定其他空闲数据库。

更多说明见[修正问答](docs/CORRECTIVE_RAG.md)、[指定文档来源](docs/SOURCE_CONSTRAINTS.md)和[资料可见性与缓存](docs/DOCUMENT_VISIBILITY.md)。

## 许可

本项目采用 [MIT 许可证](LICENSE)。
