from typing import Any, Dict, List
import numpy as np
from src.embeddings.base import BaseEmbeddingModel
from src.embeddings.pooling import pool_hidden_states


class LogLMEmbedder(BaseEmbeddingModel):
    """
    LogLM Experimental Research Adapter.
    Extracts hidden states from LLaMA-based LogLM model (https://github.com/lunyiliu/LogLM)
    and applies attention-mask-aware token pooling to produce fixed-dimensional embeddings.
    """

    def __init__(
        self,
        model_name_or_path: str = "lunyiliu/LogLM",
        batch_size: int = 16,
        max_seq_length: int = 128,
        pooling_strategy: str = "mean",
        device: str = "cpu",
        dtype: str = "float32",
        low_memory: bool = False,
    ):
        self._model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.pooling_strategy = pooling_strategy
        self.device = device
        self.dtype = dtype
        self.low_memory = low_memory

        self._tokenizer = None
        self._model = None
        self._embedding_dim = None

    @property
    def model_name(self) -> str:
        return "loglm"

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
            "low_memory": self.low_memory,
            "embedding_dimension": self._embedding_dim,
            "note": "LogLM hidden-state research adapter extracting LLaMA representations via attention-mask pooling",
        }

    def save_config(self) -> Dict[str, Any]:
        return self.model_metadata

    def load_model(self) -> None:
        """
        Lazily loads the LogLM (LLaMA architecture) model and tokenizer into memory.
        """
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "PyTorch or Transformers library is not installed. "
                "Please install dependencies with: pip install torch transformers"
            ) from e

        torch_dtype = torch.float32
        if self.dtype == "float16":
            torch_dtype = torch.float16
        elif self.dtype == "bfloat16":
            torch_dtype = torch.bfloat16

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name_or_path,
                trust_remote_code=True,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            kwargs = {"output_hidden_states": True, "torch_dtype": torch_dtype}
            if self.low_memory:
                kwargs["low_cpu_mem_usage"] = True

            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_name_or_path,
                trust_remote_code=True,
                **kwargs,
            )
            self._model.to(self.device)
            self._model.eval()

            # Determine hidden dimension size
            if hasattr(self._model.config, "hidden_size"):
                self._embedding_dim = self._model.config.hidden_size
            else:
                self._embedding_dim = 4096  # LLaMA-7B default hidden size

        except Exception as e:
            raise RuntimeError(
                f"Failed to load LogLM model from '{self._model_name_or_path}': {e}"
            ) from e

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Extracts hidden states for list of text strings and pools into [N, hidden_dim] float32 matrix.
        """
        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        self.load_model()

        import torch

        all_embeddings: List[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i : i + self.batch_size]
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

                # Extract last layer hidden states
                if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
                    hidden_states = outputs.hidden_states[-1]
                else:
                    hidden_states = outputs.last_hidden_state

                pooled = pool_hidden_states(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    strategy=self.pooling_strategy,
                )

                all_embeddings.append(pooled.to(torch.float32).cpu().numpy())

        embeddings = np.vstack(all_embeddings).astype(np.float32)
        return embeddings
