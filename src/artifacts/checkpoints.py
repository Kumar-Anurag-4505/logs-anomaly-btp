import hashlib
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

STAGE_MAPPING = {
    0: "start",
    1: "dataset-loaded stage",
    2: "parsed-data stage",
    3: "embedding stage",
    4: "sequence stage",
}


class CheckpointManager:
    """
    Manages pipeline stage checkpoints and cache invalidation.
    Supports stage-aware execution (Stage 1: Dataset, Stage 2: Parsed, Stage 3: Embeddings, Stage 4: Sequences).
    Reuses existing valid stage artifacts when configurations match.
    """

    def __init__(self, base_output_dir: str = "artifacts"):
        self.base_output_dir = base_output_dir

    @staticmethod
    def compute_stage1_config_hash(dataset_name: str, data_path: str) -> str:
        """Computes hash for Stage 1 dataset loading."""
        file_stat = ""
        if os.path.exists(data_path):
            stat = os.stat(data_path)
            file_stat = f"{stat.st_size}_{stat.st_mtime}"
        config_str = f"{dataset_name}:{data_path}:{file_stat}"
        return hashlib.md5(config_str.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_stage2_config_hash(
        stage1_config_hash: str, parser_name: str, parser_version: str
    ) -> str:
        """Computes hash for Stage 2 log parsing."""
        config_str = f"{stage1_config_hash}:{parser_name}:{parser_version}"
        return hashlib.md5(config_str.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_stage3_config_hash(
        stage2_config_hash: str,
        embedder_name: str,
        model_name_or_path: str,
        max_seq_length: int,
        pooling_strategy: str,
        dtype: str = "float32",
    ) -> str:
        """Computes hash for Stage 3 embedding generation."""
        config_str = (
            f"{stage2_config_hash}:{embedder_name}:{model_name_or_path}:"
            f"{max_seq_length}:{pooling_strategy}:{dtype}"
        )
        return hashlib.md5(config_str.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_stage4_config_hash(
        stage3_config_hash: str, window_size: int, stride: int
    ) -> str:
        """Computes hash for Stage 4 sliding window sequence construction."""
        config_str = f"{stage3_config_hash}:{window_size}:{stride}"
        return hashlib.md5(config_str.encode("utf-8")).hexdigest()

    def get_checkpoint_path(self, target_dir: str) -> str:
        return os.path.join(target_dir, "checkpoint.json")

    def _check_stage_cached(
        self, target_dir: str, config_hash: str, required_stage: int, required_files: list
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        ckpt_path = self.get_checkpoint_path(target_dir)

        if not os.path.exists(ckpt_path):
            return False, None

        for fname in required_files:
            if not os.path.exists(os.path.join(target_dir, fname)):
                return False, None

        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                ckpt_data = json.load(f)

            if (
                ckpt_data.get("stage") >= required_stage
                and ckpt_data.get("config_hash") == config_hash
                and ckpt_data.get("status") == "COMPLETED"
            ):
                return True, ckpt_data
        except Exception:
            return False, None

        return False, None

    def is_stage2_cached(
        self, target_dir: str, config_hash: str
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks if Stage 2 parsed records output is cached and configuration matches."""
        return self._check_stage_cached(target_dir, config_hash, 2, ["records.jsonl"])

    def is_stage3_cached(
        self, target_dir: str, config_hash: str
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks if Stage 3 embedding matrix output is cached and configuration matches."""
        return self._check_stage_cached(
            target_dir, config_hash, 3, ["embeddings.npy", "index_mapping.jsonl"]
        )

    def is_stage4_cached(
        self, target_dir: str, config_hash: str
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks if Stage 4 sequence matrix output is cached and configuration matches."""
        return self._check_stage_cached(
            target_dir, config_hash, 4, ["sequences.npy", "index_mapping.jsonl"]
        )

    def save_checkpoint(
        self,
        target_dir: str,
        stage: int,
        config_hash: str,
        stage_name: str,
        extra_info: Dict[str, Any] = None,
    ) -> str:
        """Saves or updates checkpoint metadata for a target stage."""
        os.makedirs(target_dir, exist_ok=True)
        ckpt_path = self.get_checkpoint_path(target_dir)

        payload = {
            "stage": stage,
            "stage_name": stage_name,
            "config_hash": config_hash,
            "status": "COMPLETED",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "unix_timestamp": time.time(),
            "details": extra_info or {},
        }

        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return ckpt_path
