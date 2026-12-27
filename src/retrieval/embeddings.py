"""Offline, pinned BGE Chinese embedding adapter (the evaluated FP32 model)."""

import asyncio
from functools import lru_cache
from pathlib import Path

BGE_REVISION = "79e7739b6ab944e86d6171e44d24c997fc1e0116"
BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class EmbeddingInputTooLong(ValueError):
    pass


@lru_cache(maxsize=1)
def bge_snapshot():
    from huggingface_hub import snapshot_download

    options = {"repo_id": "BAAI/bge-large-zh-v1.5", "revision": BGE_REVISION, "local_files_only": True}
    patterns = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.safetensors"]
    path = Path(snapshot_download(**options, allow_patterns=patterns,
                                  ignore_patterns=["onnx/*", "openvino/*", "images/*"]))
    if not list(path.glob("*.safetensors")) and not list(path.glob("pytorch_model*.bin")):
        path = Path(snapshot_download(**options, allow_patterns=patterns + ["pytorch_model*.bin"],
                                      ignore_patterns=["onnx/*", "openvino/*", "images/*"]))
    return str(path)


@lru_cache(maxsize=1)
def bge_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(bge_snapshot(), local_files_only=True, use_fast=True)


class LocalBGEEmbeddings:
    def __init__(self, settings):
        self.settings = settings
        self._model = None
        self._lock = asyncio.Lock()

    def _encode(self, texts, query):
        inputs = [BGE_QUERY_PREFIX + text if query else text for text in texts]
        encoded = bge_tokenizer()(inputs, add_special_tokens=True, truncation=False, verbose=False)
        if any(len(ids) > 512 for ids in encoded["input_ids"]):
            raise EmbeddingInputTooLong("BGE supports up to 512 tokens including the query prefix and special tokens")
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(self.settings.embedding_threads)
            path = bge_snapshot()
            model = SentenceTransformer(
                path, device=self.settings.embedding_device, local_files_only=True,
                trust_remote_code=False, model_kwargs={"dtype": torch.float32}
            )
            model.float().eval()
            model.max_seq_length = 512
            dimension = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            if dimension() != self.settings.embedding_dimensions:
                raise ValueError("Local BGE embedding dimension mismatch")
            self._model = model
        return self._model.encode(
            inputs,
            prompt="", batch_size=self.settings.embedding_batch_size,
            normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True,
        ).tolist()

    async def aembed_documents(self, texts):
        async with self._lock:
            return await asyncio.to_thread(self._encode, texts, False)

    async def aembed_query(self, text):
        async with self._lock:
            return (await asyncio.to_thread(self._encode, [text], True))[0]

    async def aembed_queries(self, texts):
        async with self._lock:
            return await asyncio.to_thread(self._encode, texts, True)
