"""One validated configuration shared by the API and its components."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENAI_MODEL = "gpt-4.1-mini"
RUNTIME_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

# The release profile is shared by the API and live tests.
RUNTIME_PROFILE = {
    "vector_store_backend": "chroma",
    "generation_backend": "openai",
    "embedding_backend": "local_bge",
    "embedding_model": "BAAI/bge-large-zh-v1.5",
    "embedding_dimensions": 1024,
    "bge_chunk_tokens": 256,
    "bge_chunk_overlap": 32,
    "ingestion_mode": "structured",
    "structured_pdf_table_format": "lines",
    "structured_chunk_mode": "fixed",
    "structured_context_mode": "continuation_only",
    "structured_context_tokens": 128,
    "ingest_batch_size": 1,
    "rag_mode": "corrective",
    "retrieval_tie_breaker": "stable",
    "rerank_backend": "none",
    "min_similarity": -1,
    "corrective_initial_depth": 20,
    "corrective_batch_size": 5,
    "corrective_rrf_k": 60,
    "corrective_neighbors": True,
    "corrective_max_neighbors": 2,
    "corrective_expanded_depth": 50,
    "corrective_max_rewrites": 1,
    "corrective_constrained_reretrieve": True,
    "corrective_reretrieve_max_chunks": 10,
    "corrective_reretrieve_max_rounds": 2,
    "corrective_reretrieve_query_mode": "original",
    "corrective_reretrieve_reuse_request": True,
    "corrective_targeted_reretrieve": True,
    "corrective_targeted_max_queries": 4,
    "corrective_targeted_route_depth": 20,
    "corrective_targeted_workers": 2,
    "corrective_max_rounds": 8,
    "corrective_evidence_mode": "span",
    "corrective_span_focus": True,
    "corrective_table_context": True,
    "corrective_citation_repair": True,
    "corrective_citation_repair_focus": True,
    "corrective_source_constraint": True,
    "corrective_evidence_memory": True,
    "corrective_memory_max_spans": 16,
    "corrective_memory_preserve_order": True,
    "source_catalog_cached_scopes": 4,
    "bm25_preserve_global_index": True,
    "bm25_cached_scopes": 1,
    "cache_enabled": True,
    "cache_singleflight": False,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    openai_api_key: str | None = Field(None, repr=False)
    openai_base_url: str | None = Field(None, repr=False)
    vector_store_backend: Literal["chroma"] = "chroma"
    chroma_persist_dir: str = "./chroma_data"
    chroma_host: str | None = None
    chroma_port: int = Field(8000, ge=1, le=65535)
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    embedding_dimensions: int = Field(1024, gt=0)
    embedding_backend: Literal["local_bge"] = "local_bge"
    embedding_device: str = "cpu"
    embedding_threads: int = Field(8, ge=1, le=128)
    embedding_batch_size: int = Field(16, ge=1, le=256)
    bge_chunk_tokens: int = Field(256, ge=64, le=480)
    bge_chunk_overlap: int = Field(32, ge=0, le=128)
    ingestion_mode: Literal["legacy", "structured"] = "legacy"
    structured_pdf_table_format: Literal["pipe", "lines"] = "pipe"
    structured_chunk_mode: Literal["fixed", "layout"] = "fixed"
    structured_context_mode: Literal["none", "verified", "continuation", "continuation_only"] = "none"
    structured_context_tokens: int = Field(128, ge=16, le=160)
    generation_backend: Literal["openai"] = "openai"
    generation_api_format: Literal["chat_completions", "responses"] = "chat_completions"
    generation_model: str | None = None
    model_timeout_seconds: float = Field(30, gt=0)
    max_context_chars: int = Field(12000, ge=1000, le=100000)
    max_chunk_size: int = Field(1000, ge=50, le=10000)
    chunk_overlap: int = Field(200, ge=0)
    max_upload_bytes: int = Field(10 * 1024 * 1024, gt=0)
    ingest_batch_size: int = Field(1, ge=1, le=256)
    rerank_backend: Literal["none"] = "none"
    min_similarity: float = Field(-1, ge=-1, le=1)
    rag_mode: Literal["corrective"] = "corrective"
    corrective_initial_depth: int = Field(20, ge=5, le=200)
    corrective_batch_size: int = Field(5, ge=1, le=20)
    corrective_rrf_k: int = Field(60, ge=1, le=200)
    retrieval_tie_breaker: Literal["id", "stable"] = "id"
    corrective_neighbors: bool = True
    corrective_max_neighbors: int = Field(2, ge=0, le=20)
    corrective_expanded_depth: int = Field(50, ge=5, le=200)
    corrective_max_rewrites: int = Field(1, ge=0, le=3)
    corrective_constrained_reretrieve: bool = False
    corrective_reretrieve_max_chunks: int = Field(10, ge=5, le=20)
    corrective_reretrieve_max_rounds: int = Field(2, ge=1, le=3)
    corrective_reretrieve_query_mode: Literal["original", "grounded"] = "grounded"
    corrective_reretrieve_reuse_request: bool = False
    corrective_targeted_reretrieve: bool = False
    corrective_targeted_max_queries: int = Field(4, ge=1, le=8)
    corrective_targeted_route_depth: int = Field(20, ge=5, le=100)
    corrective_targeted_workers: int = Field(2, ge=1, le=4)
    corrective_max_rounds: int = Field(8, ge=1, le=20)
    corrective_evidence_mode: Literal["quote", "span"] = "quote"
    corrective_span_focus: bool = False
    corrective_table_context: bool = False
    corrective_citation_repair: bool = False
    corrective_citation_repair_focus: bool = False
    corrective_source_constraint: bool = False
    corrective_evidence_memory: bool = False
    corrective_memory_max_spans: int = Field(16, ge=8, le=32)
    corrective_memory_preserve_order: bool = False
    source_catalog_cached_scopes: int = Field(4, ge=0, le=16)
    bm25_preserve_global_index: bool = False
    bm25_cached_scopes: int = Field(1, ge=0, le=16)
    cache_enabled: bool = True
    redis_url: str = Field("redis://127.0.0.1:6379", repr=False)
    redis_cache_ttl: int = Field(3600, gt=0)
    redis_max_connections: int = Field(50, ge=1)
    redis_timeout_seconds: float = Field(0.5, gt=0)
    cache_singleflight: bool = False
    auth_api_keys: dict = Field(default_factory=dict, repr=False)
    log_level: str = "INFO"

    @property
    def generation_api_key(self):
        return self.openai_api_key

    @property
    def generation_api_key_name(self):
        return "OPENAI_API_KEY"

    @property
    def generation_base_url(self):
        return self.openai_base_url

    @model_validator(mode="after")
    def validate_chunking(self):
        if self.generation_model is None:
            self.generation_model = OPENAI_MODEL
        if self.chunk_overlap >= self.max_chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than MAX_CHUNK_SIZE")
        if self.embedding_backend == "local_bge" and (
            self.embedding_model != "BAAI/bge-large-zh-v1.5" or self.embedding_dimensions != 1024
        ):
            raise ValueError("Local BGE requires BAAI/bge-large-zh-v1.5 and 1024 dimensions")
        if self.bge_chunk_overlap >= self.bge_chunk_tokens:
            raise ValueError("BGE_CHUNK_OVERLAP must be smaller than BGE_CHUNK_TOKENS")
        if self.ingestion_mode != "structured" and (self.structured_chunk_mode != "fixed" or self.structured_context_mode != "none"):
            raise ValueError("Structure-aware chunks and context require INGESTION_MODE=structured")
        if self.corrective_span_focus and self.corrective_evidence_mode != "span":
            raise ValueError("CORRECTIVE_SPAN_FOCUS requires CORRECTIVE_EVIDENCE_MODE=span")
        if self.corrective_table_context and self.corrective_evidence_mode != "span":
            raise ValueError("CORRECTIVE_TABLE_CONTEXT requires CORRECTIVE_EVIDENCE_MODE=span")
        if self.corrective_citation_repair and self.corrective_evidence_mode != "span":
            raise ValueError("CORRECTIVE_CITATION_REPAIR requires CORRECTIVE_EVIDENCE_MODE=span")
        if self.corrective_citation_repair_focus and not self.corrective_citation_repair:
            raise ValueError("CORRECTIVE_CITATION_REPAIR_FOCUS requires CORRECTIVE_CITATION_REPAIR=true")
        if self.corrective_source_constraint and self.rag_mode != "corrective":
            raise ValueError("CORRECTIVE_SOURCE_CONSTRAINT requires RAG_MODE=corrective")
        if self.corrective_evidence_memory and (self.corrective_evidence_mode != "span" or self.rag_mode != "corrective"):
            raise ValueError("CORRECTIVE_EVIDENCE_MEMORY requires span evidence and corrective RAG")
        if self.corrective_memory_preserve_order and not self.corrective_evidence_memory:
            raise ValueError("CORRECTIVE_MEMORY_PRESERVE_ORDER requires CORRECTIVE_EVIDENCE_MEMORY=true")
        if self.corrective_constrained_reretrieve and (self.rag_mode != "corrective" or self.corrective_evidence_mode != "span"
                                                      or self.corrective_max_rewrites != 1):
            raise ValueError("Constrained re-retrieval requires corrective span RAG and exactly one rewrite budget")
        if self.corrective_reretrieve_reuse_request and not self.corrective_constrained_reretrieve:
            raise ValueError("CORRECTIVE_RERETRIEVE_REUSE_REQUEST requires constrained re-retrieval")
        if self.corrective_targeted_reretrieve and (not self.corrective_constrained_reretrieve
                or not self.corrective_reretrieve_reuse_request or self.corrective_reretrieve_query_mode != "original"):
            raise ValueError("CORRECTIVE_TARGETED_RERETRIEVE requires request reuse and original-query fallback")
        if self.corrective_expanded_depth < self.corrective_initial_depth:
            raise ValueError("Expanded retrieval depth must be at least the initial depth")
        return self


class RuntimeSettings(Settings):
    generation_model: str = ""

    @model_validator(mode="before")
    @classmethod
    def apply_runtime_profile(cls, values):
        return {**RUNTIME_PROFILE, **values}

    @model_validator(mode="after")
    def validate_runtime_profile(self):
        conflicts = [name.upper() for name, value in RUNTIME_PROFILE.items() if getattr(self, name) != value]
        if conflicts:
            raise ValueError("Remove legacy overrides that conflict with the runtime profile: " + ", ".join(conflicts))
        missing = [name.upper() for name in ("openai_base_url", "openai_api_key", "generation_model")
                   if not (getattr(self, name) or "").strip()]
        if missing:
            raise ValueError("Configure your LLM interface: " + ", ".join(missing))
        endpoint = urlsplit(self.openai_base_url)
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("OPENAI_BASE_URL must be an HTTP(S) API base URL")
        return self


def load_runtime_settings(env_file: Path | str = RUNTIME_ENV_FILE, **overrides) -> RuntimeSettings:
    try:
        return RuntimeSettings(_env_file=env_file, **overrides)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_context=False, include_url=False)
        reasons = "\n".join(f"  {'.'.join(map(str, error['loc'])).upper() or 'configuration'}: {error['msg']}" for error in errors)
        raise ValueError(f"Invalid runtime configuration. Check {env_file} against .env.example.\n{reasons}") from None
