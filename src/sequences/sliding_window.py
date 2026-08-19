from typing import Any, Dict, List, Tuple
import numpy as np
from src.parsers.base import ParsedRecord
from src.sequences.base import BaseSequenceBuilder


class SlidingWindowSequenceBuilder(BaseSequenceBuilder):
    """
    Constructs log sequences using a sliding window strategy over embedding vectors.
    LogDLR uses window_size = 20, stride = 1 by default.

    Given embedding vectors [x_1, x_2, ..., x_N] of shape [N, D],
    constructs 3D array of shape [num_sequences, window_size, D]:
      Sequence 0: [x_1 ... x_w]
      Sequence 1: [x_{1+s} ... x_{w+s}]
      ...
    """

    def __init__(self, window_size: int = 20, stride: int = 1):
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.window_size = window_size
        self.stride = stride

    @property
    def name(self) -> str:
        return "sliding_window"

    def build_sequences(
        self,
        embeddings: np.ndarray,
        records: List[ParsedRecord] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected 2D embedding matrix [N, D], got shape {embeddings.shape}"
            )

        num_vectors, dim = embeddings.shape

        if num_vectors < self.window_size:
            raise ValueError(
                f"Cannot build sliding window sequence: total embedding vectors ({num_vectors}) "
                f"is smaller than window_size ({self.window_size})."
            )

        sequences_list: List[np.ndarray] = []
        index_mappings: List[Dict[str, Any]] = []

        start_idx = 0
        seq_counter = 0

        while start_idx + self.window_size <= num_vectors:
            end_idx = start_idx + self.window_size
            window_slice = embeddings[start_idx:end_idx]  # Shape: [window_size, D]
            sequences_list.append(window_slice)

            mapping_entry = {
                "sequence_index": seq_counter,
                "start_array_idx": start_idx,
                "end_array_idx": end_idx - 1,
            }

            if records and end_idx <= len(records):
                start_rec = records[start_idx]
                end_rec = records[end_idx - 1]
                mapping_entry.update({
                    "start_record_id": start_rec.record_id,
                    "end_record_id": end_rec.record_id,
                    "start_original_line_number": start_rec.original_line_number,
                    "end_original_line_number": end_rec.original_line_number,
                })

            index_mappings.append(mapping_entry)

            seq_counter += 1
            start_idx += self.stride

        sequences_array = np.stack(sequences_list, axis=0).astype(np.float32)

        metadata = {
            "strategy": self.name,
            "window_size": self.window_size,
            "stride": self.stride,
            "embedding_dimension": dim,
            "num_input_vectors": num_vectors,
            "num_sequences": seq_counter,
            "sequence_shape": list(sequences_array.shape),
        }

        return sequences_array, index_mappings, metadata
