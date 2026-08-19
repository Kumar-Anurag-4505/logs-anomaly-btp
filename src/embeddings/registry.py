from typing import Any, Dict, Type
from src.embeddings.base import BaseEmbeddingModel
from src.embeddings.loglm import LogLMEmbedder
from src.embeddings.sbert import SBERTEmbedder

EMBEDDING_REGISTRY: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "sbert",
        "description": "Sentence-BERT model (default: sentence-transformers/all-MiniLM-L6-v2)",
        "embedder_cls": SBERTEmbedder,
    },
    2: {
        "name": "loglm",
        "description": "LogLM LLaMA-based hidden-state research adapter",
        "embedder_cls": LogLMEmbedder,
    },
}


def get_embedder(embedding_id: int, **kwargs) -> BaseEmbeddingModel:
    """
    Factory function to instantiate a BaseEmbeddingModel given a numeric CLI identifier.
    """
    if embedding_id not in EMBEDDING_REGISTRY:
        supported = ", ".join([f"{k} ({v['name']})" for k, v in EMBEDDING_REGISTRY.items()])
        raise ValueError(
            f"Invalid embedding ID '{embedding_id}'. Supported embedding IDs: {supported}"
        )

    info = EMBEDDING_REGISTRY[embedding_id]
    embedder_cls: Type[BaseEmbeddingModel] = info["embedder_cls"]

    # Filter out None values from kwargs to allow default initializers to take effect
    clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
    return embedder_cls(**clean_kwargs)
