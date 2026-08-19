import time
from typing import Any, Dict, List
import numpy as np
from src.artifacts.manager import ArtifactManager
from src.checkpoints.manager import CheckpointManager
from src.datasets.registry import get_dataset_loader
from src.embeddings.registry import get_embedder
from src.embeddings.stats import calculate_embedding_stats
from src.metadata.tracker import MetadataTracker
from src.parsers.registry import get_parser


class PipelineRunner:
    """
    Orchestrates dataset loading, parsing, embedding model execution, metadata tracking,
    artifact persistence, and checkpoint management.
    """

    def __init__(self, base_output_dir: str = "artifacts", results_dir: str = "results"):
        self.artifact_manager = ArtifactManager(
            base_output_dir=base_output_dir, results_dir=results_dir
        )
        self.checkpoint_manager = CheckpointManager(base_output_dir=base_output_dir)

    def run_stage1(
        self,
        dataset_id: int,
        parser_id: int = 1,
        data_path: str = None,
        resume_stage: int = 0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes Stage 1 of the log representation pipeline.
        """
        tracker = MetadataTracker()

        # Instantiate dataset loader and parser
        loader = get_dataset_loader(dataset_id=dataset_id, custom_path=data_path)
        parser = get_parser(parser_id=parser_id)

        target_dir = self.artifact_manager.get_parsed_artifact_dir(
            dataset_name=loader.dataset_name,
            parser_name=parser.parser_name,
        )

        config_hash = self.checkpoint_manager.compute_stage1_config_hash(
            dataset_name=loader.dataset_name,
            data_path=loader.data_path,
            parser_name=parser.parser_name,
            parser_version=parser.parser_version,
        )

        is_cached, ckpt_data = self.checkpoint_manager.is_stage1_cached(
            target_dir=target_dir,
            config_hash=config_hash,
        )

        if not force and is_cached and (resume_stage >= 1 or resume_stage == 0):
            print(f"[*] Parser output already exists at '{target_dir}' and configuration matches.")
            print(f"[*] Skipping recomputation (Stage 1 Checkpoint Hash: {config_hash[:8]}).")

            records, metadata = self.artifact_manager.load_parsed_records(target_dir)

            return {
                "status": "CACHED",
                "stage": 1,
                "dataset": loader.dataset_name,
                "parser": parser.parser_name,
                "target_dir": target_dir,
                "config_hash": config_hash,
                "total_input_lines": metadata.get("dataset", {}).get("total_input_lines", len(records)),
                "valid_lines": metadata.get("dataset", {}).get("valid_lines", len(records)),
                "skipped_lines": metadata.get("dataset", {}).get("skipped_lines", 0),
                "num_parsed_records": len(records),
                "parsed_records": records,
                "metadata": metadata,
            }

        print(f"[*] Loading dataset '{loader.dataset_name}' from: {loader.data_path}")
        load_result = loader.load()

        print(
            f"[+] Dataset loaded: Total lines={load_result.total_input_lines}, "
            f"Valid={load_result.valid_lines_count}, Skipped={load_result.skipped_lines_count}"
        )

        print(f"[*] Parsing records using parser '{parser.parser_name}' (v{parser.parser_version})...")
        parsed_records = parser.parse_batch(load_result.records)

        metadata = tracker.collect(
            dataset_id=dataset_id,
            dataset_name=loader.dataset_name,
            data_path=loader.data_path,
            parser_id=parser_id,
            parser_name=parser.parser_name,
            parser_version=parser.parser_version,
            total_input_lines=load_result.total_input_lines,
            valid_lines_count=load_result.valid_lines_count,
            skipped_lines_count=load_result.skipped_lines_count,
            skipped_records=load_result.skipped_records,
            extra_metadata={"config_hash": config_hash},
        )

        records_path, metadata_path = self.artifact_manager.save_parsed_records(
            records=parsed_records,
            metadata=metadata,
            target_dir=target_dir,
        )

        ckpt_path = self.checkpoint_manager.save_checkpoint(
            target_dir=target_dir,
            stage=1,
            config_hash=config_hash,
            stage_name="parsed-data stage",
            extra_info={
                "num_records": len(parsed_records),
                "records_path": records_path,
                "metadata_path": metadata_path,
            },
        )

        print(f"[+] Stage 1 completed successfully.")

        return {
            "status": "SUCCESS",
            "stage": 1,
            "dataset": loader.dataset_name,
            "parser": parser.parser_name,
            "target_dir": target_dir,
            "config_hash": config_hash,
            "total_input_lines": load_result.total_input_lines,
            "valid_lines": load_result.valid_lines_count,
            "skipped_lines": load_result.skipped_lines_count,
            "num_parsed_records": len(parsed_records),
            "parsed_records": parsed_records,
            "metadata": metadata,
        }

    def run_stage2(
        self,
        dataset_id: int,
        parser_id: int = 1,
        embedding_id: int = 1,
        model_path: str = None,
        data_path: str = None,
        batch_size: int = 32,
        max_length: int = 128,
        pooling: str = "mean",
        device: str = "cpu",
        dtype: str = "float32",
        deduplicate: bool = False,
        resume_stage: int = 0,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes Stage 2 of the log representation pipeline (embedding generation).
        """
        start_time = time.time()

        # Step 1: Ensure Stage 1 parsed records exist
        stage1_res = self.run_stage1(
            dataset_id=dataset_id,
            parser_id=parser_id,
            data_path=data_path,
            resume_stage=resume_stage,
            force=force,
        )

        parsed_dir = stage1_res["target_dir"]
        stage1_hash = stage1_res["config_hash"]

        if "parsed_records" in stage1_res:
            parsed_records = stage1_res["parsed_records"]
        else:
            parsed_records, _ = self.artifact_manager.load_parsed_records(parsed_dir)

        # Step 2: Instantiate embedding model
        embedder_kwargs = {
            "batch_size": batch_size,
            "max_seq_length": max_length,
            "pooling_strategy": pooling,
            "device": device,
            "dtype": dtype,
        }
        if model_path:
            embedder_kwargs["model_name_or_path"] = model_path

        embedder = get_embedder(embedding_id=embedding_id, **embedder_kwargs)

        target_dir = self.artifact_manager.get_embedding_artifact_dir(
            dataset_name=stage1_res["dataset"],
            parser_name=stage1_res["parser"],
            embedder_name=embedder.model_name,
        )

        config_hash = self.checkpoint_manager.compute_stage2_config_hash(
            stage1_config_hash=stage1_hash,
            embedder_name=embedder.model_name,
            model_name_or_path=embedder.model_metadata.get("model_name_or_path", ""),
            max_seq_length=max_length,
            pooling_strategy=pooling,
            dtype=dtype,
        )

        is_cached, ckpt_data = self.checkpoint_manager.is_stage2_cached(
            target_dir=target_dir,
            config_hash=config_hash,
        )

        if not force and is_cached and (resume_stage >= 2 or resume_stage == 0):
            print(f"[*] Embedding output already exists at '{target_dir}' and configuration matches.")
            print(f"[*] Skipping recomputation (Stage 2 Checkpoint Hash: {config_hash[:8]}).")

            embeddings, index_mappings, metadata = self.artifact_manager.load_embeddings(target_dir)

            return {
                "status": "CACHED",
                "stage": 2,
                "dataset": stage1_res["dataset"],
                "parser": stage1_res["parser"],
                "embedder": embedder.model_name,
                "target_dir": target_dir,
                "config_hash": config_hash,
                "embedding_shape": list(embeddings.shape),
                "num_embeddings": len(embeddings),
                "metadata": metadata,
            }

        # Step 3: Compute embeddings with optional content deduplication
        texts = [rec.parsed_text for rec in parsed_records]
        num_records = len(texts)

        print(f"[*] Generating embeddings for {num_records} records using '{embedder.model_name}'...")
        if deduplicate:
            unique_texts = list(dict.fromkeys(texts))
            text_to_idx = {t: idx for idx, t in enumerate(unique_texts)}

            print(
                f"[*] Deduplication active: Encoded {len(unique_texts)} unique log messages "
                f"from {num_records} total records (saved {num_records - len(unique_texts)} encoding passes)."
            )

            unique_embeddings = embedder.encode(unique_texts)

            # Map unique embeddings back to full record sequence
            mapped_rows = [unique_embeddings[text_to_idx[t]] for t in texts]
            embeddings = np.vstack(mapped_rows).astype(np.float32)
            dedup_info = {
                "deduplication_active": True,
                "total_records": num_records,
                "unique_records": len(unique_texts),
                "efficiency_gain_pct": round(
                    (1 - len(unique_texts) / max(1, num_records)) * 100, 2
                ),
            }
        else:
            embeddings = embedder.encode(texts)
            dedup_info = {"deduplication_active": False}

        # Step 4: Calculate matrix statistics
        print(f"[*] Calculating embedding statistics...")
        stats = calculate_embedding_stats(embeddings)

        elapsed = round(time.time() - start_time, 4)

        # Step 5: Collect metadata
        metadata = {
            "experiment": {
                "stage": 2,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "elapsed_seconds": elapsed,
                "status": "SUCCESS",
            },
            "dataset": {
                "numeric_id": dataset_id,
                "name": stage1_res["dataset"],
            },
            "parser": {
                "numeric_id": parser_id,
                "name": stage1_res["parser"],
            },
            "embedder": {
                "numeric_id": embedding_id,
                "name": embedder.model_name,
                "model_metadata": embedder.model_metadata,
            },
            "deduplication": dedup_info,
            "statistics": stats,
            "extra": {
                "stage1_config_hash": stage1_hash,
                "stage2_config_hash": config_hash,
            },
        }

        # Step 6: Save artifacts and results
        npy_path, mapping_path, metadata_path, result_filepath = self.artifact_manager.save_embeddings(
            embeddings=embeddings,
            records=parsed_records,
            metadata=metadata,
            parsed_artifact_dir=parsed_dir,
            target_dir=target_dir,
        )

        # Step 7: Save checkpoint
        ckpt_path = self.checkpoint_manager.save_checkpoint(
            target_dir=target_dir,
            stage=2,
            config_hash=config_hash,
            stage_name="embedding stage",
            extra_info={
                "num_embeddings": len(embeddings),
                "embedding_dimension": embedder.embedding_dimension,
                "npy_path": npy_path,
                "mapping_path": mapping_path,
                "metadata_path": metadata_path,
                "result_report_path": result_filepath,
            },
        )

        print(f"[+] Stage 2 completed successfully.")
        print(f"[+] Saved binary embeddings matrix: {npy_path} (shape: {embeddings.shape})")
        print(f"[+] Saved index mapping to: {mapping_path}")
        print(f"[+] Saved experiment results report to: {result_filepath}")
        print(f"[+] Saved checkpoint to: {ckpt_path}")

        return {
            "status": "SUCCESS",
            "stage": 2,
            "dataset": stage1_res["dataset"],
            "parser": stage1_res["parser"],
            "embedder": embedder.model_name,
            "target_dir": target_dir,
            "config_hash": config_hash,
            "embedding_shape": list(embeddings.shape),
            "num_embeddings": len(embeddings),
            "result_report_path": result_filepath,
            "metadata": metadata,
        }
