import json
import os
import shutil
from typing import Any, Dict, List, Tuple
import numpy as np
from src.parsers.base import ParsedRecord


class ArtifactManager:
    """
    Manages persistence and loading of parsed log records, embedding matrices,
    sequence tensors, index mappings, metadata, and structured run outputs.
    """

    def __init__(self, base_output_dir: str = "artifacts", results_dir: str = "results"):
        self.base_output_dir = base_output_dir
        self.results_dir = results_dir

    def get_parsed_artifact_dir(self, dataset_name: str, parser_name: str) -> str:
        """Returns reusable directory path for parsed dataset artifacts."""
        return os.path.join(self.base_output_dir, "parsed", dataset_name, parser_name)

    def get_embedding_artifact_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str
    ) -> str:
        """Returns reusable directory path for embedding matrix artifacts."""
        return os.path.join(
            self.base_output_dir, "embeddings", dataset_name, parser_name, embedder_name
        )

    def get_sequence_artifact_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str, window_size: int, stride: int
    ) -> str:
        """Returns reusable directory path for sequence matrix artifacts."""
        window_str = f"w{window_size}_s{stride}"
        return os.path.join(
            self.base_output_dir, "sequences", dataset_name, parser_name, embedder_name, window_str
        )

    def get_run_results_dir(
        self, embedder_name: str, parser_name: str, dataset_name: str, config_hash: str
    ) -> str:
        """Returns run output directory under results/<embedding>/<parser>/<dataset>/run_<config_hash>/."""
        return os.path.join(
            self.results_dir,
            embedder_name,
            parser_name,
            dataset_name,
            f"run_{config_hash[:8]}",
        )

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
        parsed_artifact_dir: str,
        target_dir: str,
    ) -> Tuple[str, str, str]:
        """Persists embedding matrix to .npy, index mapping JSONL, and metadata JSON."""
        os.makedirs(target_dir, exist_ok=True)
        npy_path = os.path.join(target_dir, "embeddings.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "embedding_metadata.json")

        np.save(npy_path, embeddings.astype(np.float32))

        parsed_records_ref = os.path.join(parsed_artifact_dir, "records.jsonl")
        with open(mapping_path, "w", encoding="utf-8") as f:
            for idx, rec in enumerate(records):
                mapping_entry = {
                    "array_index": idx,
                    "record_id": rec.record_id,
                    "original_line_number": rec.original_line_number,
                    "parsed_artifact_ref": parsed_records_ref,
                }
                f.write(json.dumps(mapping_entry, ensure_ascii=False) + "\n")

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return npy_path, mapping_path, metadata_path

    def load_embeddings(self, target_dir: str) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """Loads embeddings binary array, index mapping, and embedding metadata."""
        npy_path = os.path.join(target_dir, "embeddings.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "embedding_metadata.json")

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
        metadata_path = os.path.join(target_dir, "sequence_metadata.json")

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
        metadata_path = os.path.join(target_dir, "sequence_metadata.json")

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

    def save_run_results(
        self,
        embedder_name: str,
        parser_name: str,
        dataset_name: str,
        config_hash: str,
        full_metadata: Dict[str, Any],
        parsed_dir: str,
        embedding_dir: str,
        sequence_dir: str,
        log_filepath: str = None,
    ) -> str:
        """
        Populates complete run results directory under results/<embedder>/<parser>/<dataset>/run_<hash>/.
        Creates subdirectories: parsed/, embeddings/, sequences/, checkpoints/, metadata/, logs/.
        """
        run_dir = self.get_run_results_dir(
            embedder_name=embedder_name,
            parser_name=parser_name,
            dataset_name=dataset_name,
            config_hash=config_hash,
        )

        subdirs = ["parsed", "embeddings", "sequences", "checkpoints", "metadata", "logs"]
        for sub in subdirs:
            os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

        # 1. Save raw metadata
        with open(os.path.join(run_dir, "raw_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(full_metadata, f, indent=2, ensure_ascii=False)

        # 2. Copy/link parsed records if available
        if os.path.exists(os.path.join(parsed_dir, "records.jsonl")):
            shutil.copy2(
                os.path.join(parsed_dir, "records.jsonl"),
                os.path.join(run_dir, "parsed", "records.jsonl"),
            )

        # 3. Copy/link embeddings
        if os.path.exists(os.path.join(embedding_dir, "embeddings.npy")):
            shutil.copy2(
                os.path.join(embedding_dir, "embeddings.npy"),
                os.path.join(run_dir, "embeddings", "embeddings.npy"),
            )
        if os.path.exists(os.path.join(embedding_dir, "index_mapping.jsonl")):
            shutil.copy2(
                os.path.join(embedding_dir, "index_mapping.jsonl"),
                os.path.join(run_dir, "embeddings", "index.jsonl"),
            )

        # 4. Copy/link sequences
        if os.path.exists(os.path.join(sequence_dir, "sequences.npy")):
            shutil.copy2(
                os.path.join(sequence_dir, "sequences.npy"),
                os.path.join(run_dir, "sequences", "sequences.npy"),
            )
        if os.path.exists(os.path.join(sequence_dir, "index_mapping.jsonl")):
            shutil.copy2(
                os.path.join(sequence_dir, "index_mapping.jsonl"),
                os.path.join(run_dir, "sequences", "index.jsonl"),
            )

        # 5. Save structured metadata split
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

        # 6. Copy run log if present
        if log_filepath and os.path.exists(log_filepath):
            shutil.copy2(log_filepath, os.path.join(run_dir, "logs", "run.log"))

        return run_dir
