import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from src.parsers.base import ParsedRecord


class ArtifactManager:
    """
    Manages persistence and loading of parsed log records, embedding matrices,
    sequence tensors, index mappings, metadata, and experiment run outputs in a unified results directory.
    """

    def __init__(self, base_output_dir: str = "results"):
        self.base_output_dir = base_output_dir

    def get_parsed_dir(self, dataset_name: str, parser_name: str) -> str:
        """Returns directory path for parsed dataset records."""
        return os.path.join(self.base_output_dir, "parsed", dataset_name, parser_name)

    def get_embedding_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str
    ) -> str:
        """Returns directory path for embedding matrix outputs."""
        return os.path.join(
            self.base_output_dir, "embeddings", dataset_name, parser_name, embedder_name
        )

    def get_sequence_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str, window_size: int, stride: int
    ) -> str:
        """Returns directory path for sequence matrix outputs."""
        window_str = f"w{window_size}_s{stride}"
        return os.path.join(
            self.base_output_dir, "sequences", dataset_name, parser_name, embedder_name, window_str
        )

    def get_model_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str, target_name: Optional[str] = None
    ) -> str:
        """Returns directory path for trained model checkpoints."""
        domain_tag = f"cross_{dataset_name}_to_{target_name}" if target_name else f"single_{dataset_name}"
        return os.path.join(
            self.base_output_dir, "models", domain_tag, parser_name, embedder_name
        )

    def get_eval_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str, target_name: Optional[str] = None
    ) -> str:
        """Returns directory path for evaluation outputs."""
        domain_tag = f"cross_{dataset_name}_to_{target_name}" if target_name else f"single_{dataset_name}"
        return os.path.join(
            self.base_output_dir, "evaluations", domain_tag, parser_name, embedder_name
        )

    def get_run_dir(self, config_hash: str) -> str:

        """Returns experiment run directory path under results/runs/run_<config_hash>/."""
        return os.path.join(self.base_output_dir, "runs", f"run_{config_hash[:8]}")

    def save_parsed_records(
        self,
        records: List[ParsedRecord],
        metadata: Dict[str, Any],
        target_dir: str,
    ) -> Tuple[str, str]:
        """Persists parsed records to JSONL and metadata to JSON."""
        os.makedirs(target_dir, exist_ok=True)
        records_path = os.path.join(target_dir, "records.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        with open(records_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return records_path, metadata_path

    def load_parsed_records(self, target_dir: str) -> Tuple[List[ParsedRecord], Dict[str, Any]]:
        """Loads ParsedRecords and metadata from target directory."""
        records_path = os.path.join(target_dir, "records.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        if not os.path.exists(records_path):
            raise FileNotFoundError(f"Parsed records file not found at: {records_path}")

        records: List[ParsedRecord] = []
        with open(records_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    records.append(
                        ParsedRecord(
                            record_id=data["record_id"],
                            raw_text=data["raw_text"],
                            parsed_text=data["parsed_text"],
                            dataset=data["dataset"],
                            parser=data["parser"],
                            parser_version=data["parser_version"],
                            original_line_number=data["original_line_number"],
                            label=data.get("label"),
                            source_metadata=data.get("source_metadata", {}),
                        )
                    )

        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return records, metadata

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        records: List[ParsedRecord],
        metadata: Dict[str, Any],
        parsed_dir: str,
        target_dir: str,
    ) -> Tuple[str, str, str]:
        """Persists embedding matrix to .npy, index mapping JSONL, and metadata JSON."""
        os.makedirs(target_dir, exist_ok=True)
        npy_path = os.path.join(target_dir, "embeddings.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        np.save(npy_path, embeddings.astype(np.float32))

        parsed_records_ref = os.path.join(parsed_dir, "records.jsonl")
        with open(mapping_path, "w", encoding="utf-8") as f:
            for idx, rec in enumerate(records):
                mapping_entry = {
                    "array_index": idx,
                    "record_id": rec.record_id,
                    "original_line_number": rec.original_line_number,
                    "parsed_record_ref": parsed_records_ref,
                }
                f.write(json.dumps(mapping_entry, ensure_ascii=False) + "\n")

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return npy_path, mapping_path, metadata_path

    def load_embeddings(self, target_dir: str) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """Loads embeddings binary array, index mapping, and embedding metadata."""
        npy_path = os.path.join(target_dir, "embeddings.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Embeddings array file not found at: {npy_path}")

        embeddings = np.load(npy_path)

        index_mappings: List[Dict[str, Any]] = []
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        index_mappings.append(json.loads(line))

        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return embeddings, index_mappings, metadata

    def save_sequences(
        self,
        sequences: np.ndarray,
        index_mapping: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        target_dir: str,
    ) -> Tuple[str, str, str]:
        """Persists sequence matrix to .npy, index mapping JSONL, and metadata JSON."""
        os.makedirs(target_dir, exist_ok=True)
        npy_path = os.path.join(target_dir, "sequences.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        np.save(npy_path, sequences.astype(np.float32))

        with open(mapping_path, "w", encoding="utf-8") as f:
            for entry in index_mapping:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return npy_path, mapping_path, metadata_path

    def load_sequences(self, target_dir: str) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """Loads sequence matrix, index mapping, and sequence metadata."""
        npy_path = os.path.join(target_dir, "sequences.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Sequence array file not found at: {npy_path}")

        sequences = np.load(npy_path)

        index_mappings: List[Dict[str, Any]] = []
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        index_mappings.append(json.loads(line))

        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return sequences, index_mappings, metadata

    def save_run_summary(
        self,
        config_hash: str,
        full_metadata: Dict[str, Any],
        parsed_dir: str,
        embedding_dir: str,
        sequence_dir: str,
        log_filepath: str = None,
    ) -> str:
        """
        Saves run summary report and configuration metadata under results/runs/run_<config_hash>/.
        Pointers reference canonical output paths without duplicating binary files.
        """
        run_dir = self.get_run_dir(config_hash=config_hash)

        os.makedirs(os.path.join(run_dir, "metadata"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)

        full_metadata["artifact_paths"] = {
            "parsed_records": os.path.join(parsed_dir, "records.jsonl"),
            "embeddings_matrix": os.path.join(embedding_dir, "embeddings.npy"),
            "sequences_matrix": os.path.join(sequence_dir, "sequences.npy"),
        }

        # 1. Save raw metadata
        with open(os.path.join(run_dir, "raw_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata, f, indent=2, ensure_ascii=False)

        # 2. Save metadata splits
        with open(os.path.join(run_dir, "metadata", "config.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata.get("configuration", {}), f, indent=2, ensure_ascii=False)
        with open(os.path.join(run_dir, "metadata", "environment.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata.get("environment", {}), f, indent=2, ensure_ascii=False)
        with open(os.path.join(run_dir, "metadata", "dataset.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata.get("dataset", {}), f, indent=2, ensure_ascii=False)
        with open(os.path.join(run_dir, "metadata", "parser.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata.get("parser", {}), f, indent=2, ensure_ascii=False)
        with open(os.path.join(run_dir, "metadata", "model.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata.get("embedder", {}), f, indent=2, ensure_ascii=False)

        # 3. Copy run log if present
        if log_filepath and os.path.exists(log_filepath):
            shutil.copy2(log_filepath, os.path.join(run_dir, "logs", "run.log"))

        return run_dir
