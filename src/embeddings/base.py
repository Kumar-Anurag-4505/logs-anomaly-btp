from abc import ABC, abstractmethod
from typing import Any, Dict, List
import numpy as np


class BaseEmbeddingModel(ABC):
    """
    Abstract Base Class for all embedding backends (e.g. SBERT, LogLM).
    All embedding models MUST conform to this unified interface.
    The rest of the log representation pipeline is agnostic to the underlying model.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Returns the canonical model name or identifier."""
        pass

    @property
    @abstractmethod
    def embedding_dimension(self) -> int:
        """Returns the integer dimension of output embedding vectors [D]."""
        pass

    @property
    @abstractmethod
    def model_metadata(self) -> Dict[str, Any]:
        """Returns key model configuration metadata (device, max_seq_length, etc.)."""
        pass

    @abstractmethod
    def load_model(self) -> None:
        """
        Lazily loads the model weights and tokenizer into memory.
        Must be idempotent.
        """
        pass

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encodes a list of N text strings into a 2D float numpy matrix of shape [N, embedding_dimension].

        Args:
            texts: List of text strings to embed.

        Returns:
            np.ndarray of shape [len(texts), embedding_dimension] and dtype float32.
        """
        pass
