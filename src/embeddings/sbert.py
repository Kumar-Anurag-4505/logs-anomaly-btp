from typing import Any, Dict, List
import numpy as np
from src.embeddings.base import BaseEmbeddingModel
from src.embeddings.pooling import pool_hidden_states


class SBERTEmbedder(BaseEmbeddingModel):
    """
    SBERT Sentence Transformer Embedding Backend.
    Uses Hugging Face Transformers / Sentence Transformers architecture to generate
    dense semantic vectors from log entries.
    """

    def __init__(
        self,
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        max_seq_length: int = 128,
        pooling_strategy: str = "mean",
        device: str = "cpu",
        dtype: str = "float32",
    ):
        self._model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.pooling_strategy = pooling_strategy
        self.device = device
        self.dtype = dtype

        self._tokenizer = None
        self._model = None
        self._embedding_dim = None

    @property
    def model_name(self) -> str:
        return "sbert"

    @property
    def embedding_dimension(self) -> int:
        if self._embedding_dim is None:
            self.load_model()
        return self._embedding_dim

    @property
    def model_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_name_or_path": self._model_name_or_path,
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
            "pooling_strategy": self.pooling_strategy,
            "device": str(self.device),
            "dtype": self.dtype,
            "embedding_dimension": self._embedding_dim,
            "note": "Default model is sentence-transformers/all-MiniLM-L6-v2, configurable via --model-path",
        }

    def save_config(self) -> Dict[str, Any]:
        return self.model_metadata

    def load_model(self) -> None:
        """
        Lazily loads the PyTorch transformer model and tokenizer into memory.
        """
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "PyTorch or Transformers library is not installed. "
                "Please install dependencies with: pip install torch transformers"
            ) from e

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name_or_path)
            self._model = AutoModel.from_pretrained(self._model_name_or_path)
            self._model.to(self.device)
            self._model.eval()

            # Inspect model hidden dimension
            if hasattr(self._model.config, "hidden_size"):
                self._embedding_dim = self._model.config.hidden_size
            elif hasattr(self._model.config, "d_model"):
                self._embedding_dim = self._model.config.d_model
            else:
                self._embedding_dim = 384  # Default for MiniLM

        except Exception as e:
            raise RuntimeError(
                f"Failed to load SBERT model from '{self._model_name_or_path}': {e}"
            ) from e

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encodes list of text strings into [N, embedding_dimension] float32 numpy array.
        """
        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        self.load_model()

        import torch

        all_embeddings: List[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i : i + self.batch_size]

                # Handle empty strings gracefully
                batch_texts = [t if t.strip() else "[EMPTY]" for t in batch_texts]

                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )

                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)

                outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
                hidden_states = outputs.last_hidden_state

                pooled = pool_hidden_states(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    strategy=self.pooling_strategy,
                )

                all_embeddings.append(pooled.cpu().numpy())

        embeddings = np.vstack(all_embeddings).astype(np.float32)
        return embeddings
