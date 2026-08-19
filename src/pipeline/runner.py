import logging
import os
import time
from typing import Any, Dict
import numpy as np
from src.artifacts.checkpoints import CheckpointManager
from src.artifacts.manager import ArtifactManager
from src.datasets.registry import get_dataset_loader
from src.embeddings.registry import get_embedder
from src.embeddings.stats import calculate_embedding_stats
from src.parsers.registry import get_parser
from src.pipeline.stages import PipelineStage
from src.sequences.sliding_window import SlidingWindowSequenceBuilder
from src.utils.logging import setup_logger
from src.utils.reproducibility import collect_environment_info, set_seed
from src.utils.validation import ValidationManager


class PipelineRunner:
    """
    Unified end-to-end Pipeline Runner for Log Representation Research.
    Orchestrates Stage 1 (Dataset) -> Stage 2 (Parser) -> Stage 3 (Embeddings) -> Stage 4 (Sequences).
    Enforces output validation, stage caching, Python logging, and reproducibility metadata tracking.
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
        """Convenience method for Stage 1 execution."""
        res = self.run_full_pipeline(
            dataset_id=dataset_id,
            parser_id=parser_id,
            data_path=data_path,
            resume_stage=resume_stage,
            force=force,
        )
        target_dir = self.artifact_manager.get_parsed_artifact_dir(
            dataset_name=res["dataset"], parser_name=res["parser"]
        )
        res["target_dir"] = target_dir
        return res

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
        """Convenience method for Stage 2/3 execution."""
        res = self.run_full_pipeline(
            dataset_id=dataset_id,
            parser_id=parser_id,
            embedding_id=embedding_id,
            model_path=model_path,
            data_path=data_path,
            batch_size=batch_size,
            max_length=max_length,
            pooling=pooling,
            device=device,
            dtype=dtype,
            deduplicate=deduplicate,
            resume_stage=resume_stage,
            force=force,
        )
        target_dir = self.artifact_manager.get_embedding_artifact_dir(
            dataset_name=res["dataset"],
            parser_name=res["parser"],
            embedder_name=res["embedder"],
        )
        res["target_dir"] = target_dir
        res["result_report_path"] = os.path.join(res["run_results_dir"], "raw_metadata.json")
        return res

    def run_full_pipeline(
        self,
        dataset_id: int,
        parser_id: int = 1,
        embedding_id: int = 1,
        window: int = 20,
        stride: int = 1,
        batch_size: int = 32,
        max_length: int = 128,
        device: str = "cpu",
        dtype: str = "float32",
        pooling: str = "mean",
        seed: int = 42,
        model_path: str = None,
        data_path: str = None,
        resume_stage: int = 0,
        force: bool = False,
        verbose: bool = False,
        deduplicate: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes the complete representation pipeline up to Stage 4 sequences.
        """
        start_time = time.time()

        set_seed(seed)

        log_level = logging.DEBUG if verbose else logging.INFO
        logger = setup_logger("log_pipeline", level=log_level)

        logger.info("=" * 60)
        logger.info("LOG REPRESENTATION RESEARCH PIPELINE INITIATED")
        logger.info("=" * 60)

        loader = get_dataset_loader(dataset_id=dataset_id, custom_path=data_path)
        parser = get_parser(parser_id=parser_id)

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

        sequence_builder = SlidingWindowSequenceBuilder(window_size=window, stride=stride)

        logger.info(f"Dataset      : {loader.dataset_name} (ID: {dataset_id})")
        logger.info(f"Parser       : {parser.parser_name} (v{parser.parser_version}, ID: {parser_id})")
        logger.info(f"Embedder     : {embedder.model_name} (ID: {embedding_id})")
        logger.info(f"Window Size  : {window}, Stride: {stride}")
        logger.info(f"Device       : {device}, Precision: {dtype}, Seed: {seed}")

        stage1_hash = self.checkpoint_manager.compute_stage1_config_hash(
            dataset_name=loader.dataset_name, data_path=loader.data_path
        )
        stage2_hash = self.checkpoint_manager.compute_stage2_config_hash(
            stage1_config_hash=stage1_hash,
            parser_name=parser.parser_name,
            parser_version=parser.parser_version,
        )
        stage3_hash = self.checkpoint_manager.compute_stage3_config_hash(
            stage2_config_hash=stage2_hash,
            embedder_name=embedder.model_name,
            model_name_or_path=embedder.model_metadata.get("model_name_or_path", ""),
            max_seq_length=max_length,
            pooling_strategy=pooling,
            dtype=dtype,
        )
        stage4_hash = self.checkpoint_manager.compute_stage4_config_hash(
            stage3_config_hash=stage3_hash, window_size=window, stride=stride
        )

        parsed_dir = self.artifact_manager.get_parsed_artifact_dir(
            dataset_name=loader.dataset_name, parser_name=parser.parser_name
        )
        embedding_dir = self.artifact_manager.get_embedding_artifact_dir(
            dataset_name=loader.dataset_name,
            parser_name=parser.parser_name,
            embedder_name=embedder.model_name,
        )
        sequence_dir = self.artifact_manager.get_sequence_artifact_dir(
            dataset_name=loader.dataset_name,
            parser_name=parser.parser_name,
            embedder_name=embedder.model_name,
            window_size=window,
            stride=stride,
        )

        checkpoint_reused = False

        # --- STAGE 1 & 2: DATASET LOADING & LOG PARSING ---
        is_stage2_valid, _ = self.checkpoint_manager.is_stage2_cached(parsed_dir, stage2_hash)

        if not force and is_stage2_valid and (resume_stage >= 2 or resume_stage == 0):
            logger.info(f"[+] Reusing cached Stage 2 parser output from: {parsed_dir}")
            parsed_records, parser_meta = self.artifact_manager.load_parsed_records(parsed_dir)
            total_input_lines = parser_meta.get("dataset", {}).get("total_input_lines", len(parsed_records))
            valid_lines_count = len(parsed_records)
            skipped_lines_count = parser_meta.get("dataset", {}).get("skipped_lines", 0)
            checkpoint_reused = True
        else:
            logger.info(f"[*] Stage 1: Loading raw log dataset from {loader.data_path}...")
            load_result = loader.load()
            ValidationManager.validate_dataset(load_result)

            total_input_lines = load_result.total_input_lines
            valid_lines_count = load_result.valid_lines_count
            skipped_lines_count = load_result.skipped_lines_count

            logger.info(f"[*] Stage 2: Parsing {valid_lines_count} log records using {parser.parser_name}...")
            parsed_records = parser.parse_batch(load_result.records)
            ValidationManager.validate_parsed(valid_lines_count, parsed_records)

            stage2_metadata = {
                "dataset": {"name": loader.dataset_name, "total_input_lines": total_input_lines, "valid_lines": valid_lines_count, "skipped_lines": skipped_lines_count},
                "parser": {"name": parser.parser_name, "version": parser.parser_version},
                "config_hash": stage2_hash,
            }
            self.artifact_manager.save_parsed_records(parsed_records, stage2_metadata, parsed_dir)
            self.checkpoint_manager.save_checkpoint(parsed_dir, 2, stage2_hash, "parsed-data stage")
            logger.info(f"[+] Stage 2 complete. Parsed records saved to: {parsed_dir}")

        # --- STAGE 3: EMBEDDING GENERATION ---
        is_stage3_valid, _ = self.checkpoint_manager.is_stage3_cached(embedding_dir, stage3_hash)

        if not force and is_stage3_valid and (resume_stage >= 3 or resume_stage == 0):
            logger.info(f"[+] Reusing cached Stage 3 embeddings output from: {embedding_dir}")
            embeddings, _, embedding_meta = self.artifact_manager.load_embeddings(embedding_dir)
            stats = embedding_meta.get("statistics", calculate_embedding_stats(embeddings))
            checkpoint_reused = True
        else:
            logger.info(f"[*] Stage 3: Generating embeddings for {len(parsed_records)} records using {embedder.model_name}...")
            texts = [rec.parsed_text for rec in parsed_records]

            if deduplicate:
                unique_texts = list(dict.fromkeys(texts))
                text_to_idx = {t: idx for idx, t in enumerate(unique_texts)}
                logger.info(f"[*] Deduplication active: {len(unique_texts)} unique log entries out of {len(texts)} total records.")
                unique_vecs = embedder.encode(unique_texts)
                embeddings = np.vstack([unique_vecs[text_to_idx[t]] for t in texts]).astype(np.float32)
            else:
                embeddings = embedder.encode(texts)

            ValidationManager.validate_embeddings(embeddings, expected_count=len(parsed_records))
            stats = calculate_embedding_stats(embeddings)

            stage3_metadata = {
                "dataset": {"name": loader.dataset_name},
                "parser": {"name": parser.parser_name},
                "embedder": {"name": embedder.model_name, "model_metadata": embedder.model_metadata},
                "statistics": stats,
                "config_hash": stage3_hash,
            }
            self.artifact_manager.save_embeddings(embeddings, parsed_records, stage3_metadata, parsed_dir, embedding_dir)
            self.checkpoint_manager.save_checkpoint(embedding_dir, 3, stage3_hash, "embedding stage")
            logger.info(f"[+] Stage 3 complete. Embeddings matrix saved to: {embedding_dir}")

        # --- STAGE 4: SLIDING WINDOW SEQUENCE SLICING ---
        is_stage4_valid, _ = self.checkpoint_manager.is_stage4_cached(sequence_dir, stage4_hash)

        if not force and is_stage4_valid and resume_stage == 3:
            logger.info(f"[+] Reusing cached Stage 4 sequence output from: {sequence_dir}")
            sequences, seq_index_mapping, sequence_meta = self.artifact_manager.load_sequences(sequence_dir)
            checkpoint_reused = True
        else:
            logger.info(f"[*] Stage 4: Slicing embeddings into sliding-window sequences (w={window}, s={stride})...")
            sequences, seq_index_mapping, seq_metadata = sequence_builder.build_sequences(embeddings, parsed_records)
            ValidationManager.validate_sequences(sequences, expected_window_size=window, expected_dim=embedder.embedding_dimension)

            seq_metadata["config_hash"] = stage4_hash
            self.artifact_manager.save_sequences(sequences, seq_index_mapping, seq_metadata, sequence_dir)
            self.checkpoint_manager.save_checkpoint(sequence_dir, 4, stage4_hash, "sequence stage")
            logger.info(f"[+] Stage 4 complete. Sequences matrix saved to: {sequence_dir} (shape: {sequences.shape})")

        elapsed_time = round(time.time() - start_time, 4)
        throughput = round(len(parsed_records) / max(0.001, elapsed_time), 2)

        full_metadata = {
            "experiment": {
                "stage": 4,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "elapsed_seconds": elapsed_time,
                "throughput_records_per_sec": throughput,
                "checkpoint_reused": checkpoint_reused,
                "status": "SUCCESS",
            },
            "configuration": {
                "dataset_id": dataset_id,
                "dataset_name": loader.dataset_name,
                "parser_id": parser_id,
                "parser_name": parser.parser_name,
                "embedding_id": embedding_id,
                "embedding_name": embedder.model_name,
                "model_name_or_path": embedder.model_metadata.get("model_name_or_path", ""),
                "window_size": window,
                "stride": stride,
                "batch_size": batch_size,
                "max_seq_length": max_length,
                "device": device,
                "dtype": dtype,
                "pooling": pooling,
                "seed": seed,
                "config_hash": stage4_hash,
            },
            "environment": collect_environment_info(),
            "dataset": {
                "numeric_id": dataset_id,
                "name": loader.dataset_name,
                "total_input_lines": total_input_lines,
                "valid_lines": valid_lines_count,
                "skipped_lines": skipped_lines_count,
            },
            "parser": {
                "numeric_id": parser_id,
                "name": parser.parser_name,
                "version": parser.parser_version,
            },
            "embedder": {
                "numeric_id": embedding_id,
                "name": embedder.model_name,
                "embedding_dimension": embedder.embedding_dimension,
                "model_metadata": embedder.model_metadata,
                "statistics": stats,
            },
            "sequences": {
                "window_size": window,
                "stride": stride,
                "num_sequences": len(sequences),
                "sequence_shape": list(sequences.shape),
            },
        }

        run_results_dir = self.artifact_manager.save_run_results(
            embedder_name=embedder.model_name,
            parser_name=parser.parser_name,
            dataset_name=loader.dataset_name,
            config_hash=stage4_hash,
            full_metadata=full_metadata,
            parsed_dir=parsed_dir,
            embedding_dir=embedding_dir,
            sequence_dir=sequence_dir,
        )

        logger.info("=" * 60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Dataset Records     : {len(parsed_records)}")
        logger.info(f"Embedding Matrix    : [{len(embeddings)}, {embedder.embedding_dimension}]")
        logger.info(f"Sequence Tensor     : {list(sequences.shape)}")
        logger.info(f"Total Sequences     : {len(sequences)}")
        logger.info(f"Total Runtime       : {elapsed_time}s ({throughput} records/sec)")
        logger.info(f"Run Output Directory: {run_results_dir}")
        logger.info("=" * 60)

        return {
            "status": "SUCCESS",
            "stage": 4,
            "dataset": loader.dataset_name,
            "parser": parser.parser_name,
            "embedder": embedder.model_name,
            "config_hash": stage4_hash,
            "num_records": len(parsed_records),
            "valid_lines": valid_lines_count,
            "skipped_lines": skipped_lines_count,
            "embedding_shape": list(embeddings.shape),
            "sequence_shape": list(sequences.shape),
            "num_sequences": len(sequences),
            "elapsed_time": elapsed_time,
            "throughput": throughput,
            "run_results_dir": run_results_dir,
            "metadata": full_metadata,
        }
