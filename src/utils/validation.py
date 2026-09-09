import os
from typing import List
import numpy as np
from src.datasets.base import DatasetLoadResult
from src.parsers.base import ParsedRecord


class ValidationManager:
    """
    Validates outputs at every stage of the pipeline.
    Fails loudly rather than silently producing corrupt artifacts.
    """

    @staticmethod
    def validate_dataset(load_result: DatasetLoadResult) -> None:
        """Validates Stage 1 dataset loading outputs."""
        if not os.path.exists(load_result.data_path):
            raise FileNotFoundError(f"Dataset file missing: {load_result.data_path}")

        if load_result.total_input_lines <= 0:
            raise ValueError(f"Dataset file is empty ({load_result.data_path})")

        if load_result.valid_lines_count <= 0:
            raise ValueError(f"No valid records extracted from dataset ({load_result.data_path})")

        if load_result.total_input_lines != load_result.valid_lines_count + load_result.skipped_lines_count:
            raise ValueError(
                f"Line count mismatch: Total ({load_result.total_input_lines}) != "
                f"Valid ({load_result.valid_lines_count}) + Skipped ({load_result.skipped_lines_count})"
            )

        # Check line ordering preservation
        prev_line_num = 0
        for rec in load_result.records:
            if rec.original_line_number <= prev_line_num:
                raise ValueError(
                    f"Line ordering corrupted: Line {rec.original_line_number} appeared after line {prev_line_num}"
                )
            prev_line_num = rec.original_line_number

    @staticmethod
    def validate_parsed(input_records_count: int, parsed_records: List[ParsedRecord]) -> None:
        """Validates Stage 2 parser outputs."""
        if len(parsed_records) != input_records_count:
            raise ValueError(
                f"Parser record count mismatch: Input ({input_records_count}) != Output ({len(parsed_records)})"
            )

        if not parsed_records:
            raise ValueError("Parser produced 0 records.")

        empty_parsed_count = sum(1 for rec in parsed_records if not rec.parsed_text.strip())
        empty_ratio = empty_parsed_count / len(parsed_records)

        if empty_ratio == 1.0:
            raise ValueError("All parsed records are empty strings! Parser failure detected.")

        for rec in parsed_records:
            if not rec.raw_text:
                raise ValueError(f"ParsedRecord {rec.record_id} lost raw_text linkage!")
            if not rec.parser or not rec.parser_version:
                raise ValueError(f"ParsedRecord {rec.record_id} missing parser provenance metadata.")

    @staticmethod
    def validate_embeddings(embeddings: np.ndarray, expected_count: int) -> None:
        """Validates Stage 3 embedding matrix outputs."""
        if not isinstance(embeddings, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray for embeddings, got {type(embeddings)}")

        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embedding matrix [N, D], got shape {embeddings.shape}")

        num_vectors, dim = embeddings.shape

        if num_vectors != expected_count:
            raise ValueError(
                f"Embedding vector count mismatch: Expected {expected_count}, got {num_vectors}"
            )

        if np.isnan(embeddings).any():
            nan_count = np.isnan(embeddings).sum()
            raise ValueError(f"Embedding matrix contains {nan_count} NaN values!")

        if np.isinf(embeddings).any():
            inf_count = np.isinf(embeddings).sum()
            raise ValueError(f"Embedding matrix contains {inf_count} Inf values!")

        norms = np.linalg.norm(embeddings, axis=1)
        zero_vectors = (norms == 0).sum()
        if zero_vectors > 0:
            raise ValueError(f"Embedding matrix contains {zero_vectors} zero vectors (norm == 0)!")

    @staticmethod
    def validate_sequences(
        sequences: np.ndarray, expected_window_size: int, expected_dim: int
    ) -> None:
        """Validates Stage 4 sequence tensor outputs."""
        if not isinstance(sequences, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray for sequences, got {type(sequences)}")

        if sequences.ndim != 3:
            raise ValueError(
                f"Expected 3D sequence tensor [num_seq, window_size, dim], got shape {sequences.shape}"
            )

        num_seq, win_size, dim = sequences.shape

        if num_seq <= 0:
            raise ValueError("Sequence tensor contains 0 sequences.")

        if win_size != expected_window_size:
            raise ValueError(
                f"Sequence window size mismatch: Expected {expected_window_size}, got {win_size}"
            )

        if dim != expected_dim:
            raise ValueError(
                f"Sequence embedding dimension mismatch: Expected {expected_dim}, got {dim}"
            )

        if np.isnan(sequences).any():
            raise ValueError("Sequence tensor contains NaN values!")

        if np.isinf(sequences).any():
            raise ValueError("Sequence tensor contains Inf values!")

    @staticmethod
    def validate_model_output(x_hat: np.ndarray, expected_shape: tuple) -> None:
        """Validates Stage 5 Autoencoder reconstruction outputs."""
        if x_hat.shape != expected_shape:
            raise ValueError(
                f"Reconstructed tensor shape mismatch: Expected {expected_shape}, got {x_hat.shape}"
            )
        if np.isnan(x_hat).any():
            raise ValueError("Reconstructed sequence tensor contains NaN values!")
        if np.isinf(x_hat).any():
            raise ValueError("Reconstructed sequence tensor contains Inf values!")

    @staticmethod
    def validate_evaluation_output(eval_results: dict) -> None:
        """Validates Stage 6 Anomaly evaluation metrics."""
        required_keys = ["threshold", "predicted_anomalies", "reconstruction_errors", "predictions"]
        for k in required_keys:
            if k not in eval_results:
                raise ValueError(f"Evaluation output missing required key '{k}'")
        if eval_results["threshold"] < 0:
            raise ValueError(f"Detection threshold cannot be negative: {eval_results['threshold']}")

