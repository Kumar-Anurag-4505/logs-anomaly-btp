import unittest
from typing import Any, Dict, List
import numpy as np
import torch
from src.embeddings.base import BaseEmbeddingModel
from src.embeddings.loglm import LogLMEmbedder
from src.embeddings.pooling import pool_hidden_states
from src.embeddings.registry import EMBEDDING_REGISTRY, get_embedder
from src.embeddings.sbert import SBERTEmbedder
from src.embeddings.stats import calculate_embedding_stats


class MockEmbedder(BaseEmbeddingModel):
    """Fast mock embedder for testing pipeline contract without downloading heavy weights."""

    def __init__(self, dim: int = 16, **kwargs):
        self.dim = dim
        self.loaded = False

    @property
    def model_name(self) -> str:
        return "mock_embedder"

    @property
    def embedding_dimension(self) -> int:
        return self.dim

    @property
    def model_metadata(self) -> Dict[str, Any]:
        return {"model_name": self.model_name, "embedding_dimension": self.dim}

    def load_model(self) -> None:
        self.loaded = True

    def encode(self, texts: List[str]) -> np.ndarray:
        self.load_model()
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        # Generate deterministic mock vectors based on text length
        vectors = []
        for text in texts:
            seed = len(text) % 100
            np.random.seed(seed)
            vec = np.random.randn(self.dim).astype(np.float32)
            vectors.append(vec)
        return np.vstack(vectors)


class TestEmbeddings(unittest.TestCase):

    def test_embedding_registry(self):
        self.assertIn(1, EMBEDDING_REGISTRY)
        self.assertIn(2, EMBEDDING_REGISTRY)
        self.assertEqual(EMBEDDING_REGISTRY[1]["name"], "sbert")
        self.assertEqual(EMBEDDING_REGISTRY[2]["name"], "loglm")

        sbert_inst = get_embedder(1)
        self.assertIsInstance(sbert_inst, SBERTEmbedder)

        loglm_inst = get_embedder(2)
        self.assertIsInstance(loglm_inst, LogLMEmbedder)

        with self.assertRaises(ValueError):
            get_embedder(99)

    def test_pooling_strategies(self):
        batch_size, seq_len, hidden_dim = 2, 4, 8
        hidden_states = torch.ones((batch_size, seq_len, hidden_dim), dtype=torch.float32)
        # Mask out last token for second sample
        attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.int64)

        # Test Mean pooling
        mean_pooled = pool_hidden_states(hidden_states, attention_mask, strategy="mean")
        self.assertEqual(mean_pooled.shape, (batch_size, hidden_dim))

        # Test Max pooling
        max_pooled = pool_hidden_states(hidden_states, attention_mask, strategy="max")
        self.assertEqual(max_pooled.shape, (batch_size, hidden_dim))

        # Test CLS pooling
        cls_pooled = pool_hidden_states(hidden_states, attention_mask, strategy="cls")
        self.assertEqual(cls_pooled.shape, (batch_size, hidden_dim))

        # Test Last Token pooling
        last_pooled = pool_hidden_states(hidden_states, attention_mask, strategy="last_token")
        self.assertEqual(last_pooled.shape, (batch_size, hidden_dim))

        # Test invalid pooling strategy
        with self.assertRaises(ValueError):
            pool_hidden_states(hidden_states, attention_mask, strategy="invalid_strategy")

    def test_calculate_embedding_stats(self):
        # Create dummy embedding matrix [10, 8]
        embeddings = np.random.randn(10, 8).astype(np.float32)
        stats = calculate_embedding_stats(embeddings, sample_size=5)

        self.assertEqual(stats["num_vectors"], 10)
        self.assertEqual(stats["embedding_dimension"], 8)
        self.assertEqual(stats["nan_count"], 0)
        self.assertEqual(stats["inf_count"], 0)
        self.assertEqual(stats["zero_vector_count"], 0)
        self.assertIn("mean", stats["l2_norm_stats"])
        self.assertIn("sample_cosine_similarity", stats)

    def test_mock_embedder_contract(self):
        embedder = MockEmbedder(dim=32)
        self.assertEqual(embedder.model_name, "mock_embedder")
        self.assertEqual(embedder.embedding_dimension, 32)

        texts = ["hello world", "log message anomaly"]
        vectors = embedder.encode(texts)

        self.assertIsInstance(vectors, np.ndarray)
        self.assertEqual(vectors.shape, (2, 32))
        self.assertEqual(vectors.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
