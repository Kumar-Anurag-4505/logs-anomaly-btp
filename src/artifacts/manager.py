import json
import os
from typing import Any, Dict, List, Tuple
import numpy as np
from src.parsers.base import ParsedRecord


class ArtifactManager:
    """
    Manages persistence and loading of parsed log records, embedding matrices,
    index mappings, metadata, and research result metrics.
    """

    def __init__(self, base_output_dir: str = "artifacts", results_dir: str = "results"):
        self.base_output_dir = base_output_dir
        self.results_dir = results_dir

    def get_parsed_artifact_dir(self, dataset_name: str, parser_name: str) -> str:
        """Returns target directory path for parsed dataset artifacts."""
        return os.path.join(self.base_output_dir, "parsed", dataset_name, parser_name)

    def get_embedding_artifact_dir(
        self, dataset_name: str, parser_name: str, embedder_name: str
    ) -> str:
        """Returns target directory path for embedding matrix artifacts."""
        return os.path.join(
            self.base_output_dir, "embeddings", dataset_name, parser_name, embedder_name
        )

    def get_result_filepath(
        self, stage: int, dataset_name: str, parser_name: str, embedder_name: str = None
    ) -> str:
        """Returns result report path under results/ directory."""
        stage_dir = os.path.join(self.results_dir, f"stage{stage}")
        os.makedirs(stage_dir, exist_ok=True)
        if embedder_name:
            filename = f"{dataset_name}_{parser_name}_{embedder_name}.json"
        else:
            filename = f"{dataset_name}_{parser_name}.json"
        return os.path.join(stage_dir, filename)

    def save_parsed_records(
        self,
        records: List[ParsedRecord],
        metadata: Dict[str, Any],
        target_dir: str = None,
        dataset_name: str = None,
        parser_name: str = None,
    ) -> Tuple[str, str]:
        """
        Persists a list of ParsedRecords to JSONL and metadata to JSON.
        Returns tuple of (records_jsonl_path, metadata_json_path).
        """
        if target_dir is None:
            if not dataset_name or not parser_name:
                raise ValueError("Either target_dir or both dataset_name and parser_name must be provided.")
            target_dir = self.get_parsed_artifact_dir(dataset_name, parser_name)

        os.makedirs(target_dir, exist_ok=True)

        records_path = os.path.join(target_dir, "records.jsonl")
        metadata_path = os.path.join(target_dir, "metadata.json")

        # Save records as JSONL
        with open(records_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

        # Save metadata as JSON
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return records_path, metadata_path

    def load_parsed_records(self, target_dir: str) -> Tuple[List[ParsedRecord], Dict[str, Any]]:
        """
        Loads ParsedRecords and metadata from target artifact directory.
        """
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
    ) -> Tuple[str, str, str, str]:
        """
        Persists 2D embedding matrix to binary .npy array, lightweight index mapping JSONL,
        embedding metadata JSON, and experiment result metrics under results/.

        Returns:
            Tuple of (npy_path, index_mapping_path, metadata_path, result_report_path)
        """
        os.makedirs(target_dir, exist_ok=True)

        npy_path = os.path.join(target_dir, "embeddings.npy")
        mapping_path = os.path.join(target_dir, "index_mapping.jsonl")
        metadata_path = os.path.join(target_dir, "embedding_metadata.json")

        # 1. Save binary array
        np.save(npy_path, embeddings.astype(np.float32))

        # 2. Save light index mapping linking array row index -> record_id & original line number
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

        # 3. Save embedding metadata JSON
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        # 4. Save result summary report under results/stage2/
        dataset_name = metadata.get("dataset", {}).get("name", "unknown")
        parser_name = metadata.get("parser", {}).get("name", "unknown")
        embedder_name = metadata.get("embedder", {}).get("name", "unknown")

        result_filepath = self.get_result_filepath(
            stage=2,
            dataset_name=dataset_name,
            parser_name=parser_name,
            embedder_name=embedder_name,
        )

        with open(result_filepath, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return npy_path, mapping_path, metadata_path, result_filepath

    def load_embeddings(self, target_dir: str) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Loads embeddings binary array, index mapping, and embedding metadata.
        """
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
