import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from src.artifacts.checkpoints import CheckpointManager
from src.artifacts.manager import ArtifactManager
from src.datasets.registry import get_dataset_loader
from src.detector.evaluator import AnomalyEvaluator
from src.detector.threshold import ThresholdSelector
from src.embeddings.registry import get_embedder
from src.embeddings.stats import calculate_embedding_stats
from src.models.logdlr import LogDLRModel
from src.parsers.registry import get_parser
from src.pipeline.stages import PipelineStage
from src.sequences.sliding_window import SlidingWindowSequenceBuilder
from src.training.trainer import LogDLRTrainer
from src.utils.logging import setup_logger
from src.utils.reproducibility import collect_environment_info, set_seed
from src.utils.validation import ValidationManager


class PipelineRunner:
    """
    Unified end-to-end Pipeline Runner for Log Representation & Anomaly Detection (LogDLR).
    Orchestrates:
      Stage 1 (Dataset) -> Stage 2 (Parser) -> Stage 3 (Embeddings) -> Stage 4 (Sequences) ->
      Stage 5 (Transformer-AE & Domain-Adversarial Training) -> Stage 6 (Anomaly Detection Evaluation).
    """

    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        self.artifact_manager = ArtifactManager(base_output_dir=output_dir)
        self.checkpoint_manager = CheckpointManager(base_output_dir=output_dir)

    def _process_dataset_to_sequences(
        self,
        dataset_id: int,
        parser_id: int,
        embedding_id: int,
        window: int,
        stride: int,
        batch_size: int,
        max_length: int,
        device: str,
        dtype: str,
        pooling: str,
        model_path: Optional[str] = None,
        data_path: Optional[str] = None,
        resume_stage: int = 0,
        force: bool = False,
        deduplicate: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> Dict[str, Any]:
        """
        Executes Stage 1 through Stage 4 for a single dataset (source or target).
        """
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

        parsed_dir = self.artifact_manager.get_parsed_dir(
            dataset_name=loader.dataset_name, parser_name=parser.parser_name
        )
        embedding_dir = self.artifact_manager.get_embedding_dir(
            dataset_name=loader.dataset_name,
            parser_name=parser.parser_name,
            embedder_name=embedder.model_name,
        )
        sequence_dir = self.artifact_manager.get_sequence_dir(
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
            if logger:
                logger.info(f"[+] Reusing cached Stage 2 parser output from: {parsed_dir}")
            parsed_records, parser_meta = self.artifact_manager.load_parsed_records(parsed_dir)
            total_input_lines = parser_meta.get("dataset", {}).get("total_input_lines", len(parsed_records))
            valid_lines_count = len(parsed_records)
            skipped_lines_count = parser_meta.get("dataset", {}).get("skipped_lines", 0)
            checkpoint_reused = True
        else:
            if logger:
                logger.info(f"[*] Stage 1: Loading raw log dataset from {loader.data_path}...")
            load_result = loader.load()
            ValidationManager.validate_dataset(load_result)

            total_input_lines = load_result.total_input_lines
            valid_lines_count = load_result.valid_lines_count
            skipped_lines_count = load_result.skipped_lines_count

            if logger:
                logger.info(f"[*] Stage 2: Parsing {valid_lines_count} log records using {parser.parser_name}...")
            parsed_records = parser.parse_batch(load_result.records)
            ValidationManager.validate_parsed(valid_lines_count, parsed_records)

            stage2_metadata = {
                "dataset": {
                    "name": loader.dataset_name,
                    "total_input_lines": total_input_lines,
                    "valid_lines": valid_lines_count,
                    "skipped_lines": skipped_lines_count,
                },
                "parser": {"name": parser.parser_name, "version": parser.parser_version},
                "config_hash": stage2_hash,
            }
            self.artifact_manager.save_parsed_records(parsed_records, stage2_metadata, parsed_dir)
            self.checkpoint_manager.save_checkpoint(parsed_dir, 2, stage2_hash, "parsed-data stage")
            if logger:
                logger.info(f"[+] Stage 2 complete. Parsed records saved to: {parsed_dir}")

        # --- STAGE 3: EMBEDDING GENERATION ---
        is_stage3_valid, _ = self.checkpoint_manager.is_stage3_cached(embedding_dir, stage3_hash)

        if not force and is_stage3_valid and (resume_stage >= 3 or resume_stage == 0):
            if logger:
                logger.info(f"[+] Reusing cached Stage 3 embeddings output from: {embedding_dir}")
            embeddings, _, embedding_meta = self.artifact_manager.load_embeddings(embedding_dir)
            stats = embedding_meta.get("statistics", calculate_embedding_stats(embeddings))
            checkpoint_reused = True
        else:
            if logger:
                logger.info(f"[*] Stage 3: Generating embeddings for {len(parsed_records)} records using {embedder.model_name}...")
            texts = [rec.parsed_text for rec in parsed_records]

            if deduplicate:
                unique_texts = list(dict.fromkeys(texts))
                text_to_idx = {t: idx for idx, t in enumerate(unique_texts)}
                if logger:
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
            if logger:
                logger.info(f"[+] Stage 3 complete. Embeddings matrix saved to: {embedding_dir}")

        # --- STAGE 4: SLIDING WINDOW SEQUENCE SLICING ---
        is_stage4_valid, _ = self.checkpoint_manager.is_stage4_cached(sequence_dir, stage4_hash)

        if not force and is_stage4_valid and resume_stage >= 4:
            if logger:
                logger.info(f"[+] Reusing cached Stage 4 sequence output from: {sequence_dir}")
            sequences, seq_index_mapping, sequence_meta = self.artifact_manager.load_sequences(sequence_dir)
            checkpoint_reused = True
        else:
            if logger:
                logger.info(f"[*] Stage 4: Slicing embeddings into sliding-window sequences (w={window}, s={stride})...")
            sequences, seq_index_mapping, seq_metadata = sequence_builder.build_sequences(embeddings, parsed_records)
            ValidationManager.validate_sequences(sequences, expected_window_size=window, expected_dim=embedder.embedding_dimension)

            seq_metadata["config_hash"] = stage4_hash
            self.artifact_manager.save_sequences(sequences, seq_index_mapping, seq_metadata, sequence_dir)
            self.checkpoint_manager.save_checkpoint(sequence_dir, 4, stage4_hash, "sequence stage")
            if logger:
                logger.info(f"[+] Stage 4 complete. Sequences matrix saved to: {sequence_dir} (shape: {sequences.shape})")

        return {
            "loader": loader,
            "parser": parser,
            "embedder": embedder,
            "parsed_records": parsed_records,
            "embeddings": embeddings,
            "sequences": sequences,
            "seq_index_mapping": seq_index_mapping,
            "stats": stats,
            "total_input_lines": total_input_lines,
            "valid_lines_count": valid_lines_count,
            "skipped_lines_count": skipped_lines_count,
            "parsed_dir": parsed_dir,
            "embedding_dir": embedding_dir,
            "sequence_dir": sequence_dir,
            "stage4_hash": stage4_hash,
            "checkpoint_reused": checkpoint_reused,
        }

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
            skip_training=True,
        )
        target_dir = self.artifact_manager.get_parsed_dir(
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
            skip_training=True,
        )
        target_dir = self.artifact_manager.get_embedding_dir(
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
        target_dataset: Optional[int] = None,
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
        model_path: Optional[str] = None,
        data_path: Optional[str] = None,
        target_data_path: Optional[str] = None,
        resume_stage: int = 0,
        force: bool = False,
        verbose: bool = False,
        deduplicate: bool = False,
        epochs: int = 20,
        lr: float = 1e-4,
        num_layers: int = 4,
        num_heads: int = 16,
        latent_dim: int = 512,
        dim_feedforward: int = 1024,
        alpha: float = 0.1,
        beta: float = 1.0,
        percentile: float = 99.0,
        skip_training: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes the complete LogDLR pipeline from raw data to anomaly detection evaluation.
        """
        start_time = time.time()
        set_seed(seed)

        log_level = logging.DEBUG if verbose else logging.INFO
        logger = setup_logger("log_pipeline", level=log_level)

        logger.info("=" * 60)
        logger.info("LOGDLR ANOMALY DETECTION PIPELINE INITIATED")
        logger.info("=" * 60)

        # 1. Process Source Dataset (Stages 1-4)
        source_data = self._process_dataset_to_sequences(
            dataset_id=dataset_id,
            parser_id=parser_id,
            embedding_id=embedding_id,
            window=window,
            stride=stride,
            batch_size=batch_size,
            max_length=max_length,
            device=device,
            dtype=dtype,
            pooling=pooling,
            model_path=model_path,
            data_path=data_path,
            resume_stage=resume_stage,
            force=force,
            deduplicate=deduplicate,
            logger=logger,
        )

        source_sequences = source_data["sequences"]
        source_name = source_data["loader"].dataset_name

        # 2. Process Target Dataset if Cross-System is active
        target_sequences = None
        target_name = None
        if target_dataset is not None:
            logger.info(f"[*] Cross-System Mode Active: Processing Target Dataset (ID: {target_dataset})...")
            target_data = self._process_dataset_to_sequences(
                dataset_id=target_dataset,
                parser_id=parser_id,
                embedding_id=embedding_id,
                window=window,
                stride=stride,
                batch_size=batch_size,
                max_length=max_length,
                device=device,
                dtype=dtype,
                pooling=pooling,
                model_path=model_path,
                data_path=target_data_path,
                resume_stage=resume_stage,
                force=force,
                deduplicate=deduplicate,
                logger=logger,
            )
            target_sequences = target_data["sequences"]
            target_name = target_data["loader"].dataset_name

        # 3. Model Training & Anomaly Detection (Stages 5 & 6)
        train_results = None
        eval_results = None
        model_dir = self.artifact_manager.get_model_dir(
            dataset_name=source_name,
            parser_name=source_data["parser"].parser_name,
            embedder_name=source_data["embedder"].model_name,
            target_name=target_name,
        )

        if not skip_training:
            logger.info("=" * 60)
            logger.info("STAGE 5: TRANSFORMER AUTOENCODER & DOMAIN ADAPTATION TRAINING")
            logger.info("=" * 60)

            embedding_dim = source_data["embedder"].embedding_dimension
            model = LogDLRModel(
                embedding_dim=embedding_dim,
                window_size=window,
                latent_dim=latent_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                lambda_val=1.0,
            )

            trainer = LogDLRTrainer(
                model=model,
                learning_rate=lr,
                alpha=alpha,
                beta=beta if target_sequences is not None else 0.0,
                batch_size=batch_size,
                epochs=epochs,
                device=device,
            )

            train_results = trainer.train(
                source_sequences=source_sequences,
                target_sequences=target_sequences,
                checkpoint_dir=model_dir,
            )

            logger.info("=" * 60)
            logger.info("STAGE 6: ANOMALY DETECTION EVALUATION")
            logger.info("=" * 60)

            evaluator = AnomalyEvaluator(model=model, device=device, batch_size=batch_size)

            # Evaluate on Target Sequences if cross-system, else Source Sequences
            eval_sequences = target_sequences if target_sequences is not None else source_sequences
            eval_target_name = target_name if target_name is not None else source_name

            recon_errors = evaluator.compute_reconstruction_errors(eval_sequences)
            threshold = ThresholdSelector.select_threshold_percentile(
                recon_losses=recon_errors, percentile=percentile
            )

            eval_results = evaluator.evaluate(
                test_sequences=eval_sequences,
                threshold=threshold,
            )
            eval_results["eval_dataset"] = eval_target_name
            eval_results["threshold_strategy"] = f"percentile_{percentile}"

            logger.info(
                f"[+] Evaluation on {eval_target_name}: Threshold={threshold:.5f}, "
                f"Predicted Anomalies={eval_results['predicted_anomalies']} / {eval_results['num_sequences']} "
                f"({eval_results['predicted_anomaly_rate'] * 100:.2f}%)"
            )

        elapsed_time = round(time.time() - start_time, 4)
        throughput = round(len(source_data["parsed_records"]) / max(0.001, elapsed_time), 2)

        full_metadata = {
            "experiment": {
                "stage": 6 if not skip_training else 4,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "elapsed_seconds": elapsed_time,
                "throughput_records_per_sec": throughput,
                "checkpoint_reused": source_data["checkpoint_reused"],
                "status": "SUCCESS",
            },
            "configuration": {
                "source_dataset_id": dataset_id,
                "source_dataset_name": source_name,
                "target_dataset_id": target_dataset,
                "target_dataset_name": target_name,
                "is_cross_system": target_dataset is not None,
                "parser_id": parser_id,
                "parser_name": source_data["parser"].parser_name,
                "embedding_id": embedding_id,
                "embedding_name": source_data["embedder"].model_name,
                "model_name_or_path": source_data["embedder"].model_metadata.get("model_name_or_path", ""),
                "window_size": window,
                "stride": stride,
                "batch_size": batch_size,
                "max_seq_length": max_length,
                "device": device,
                "dtype": dtype,
                "pooling": pooling,
                "seed": seed,
                "epochs": epochs,
                "lr": lr,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "latent_dim": latent_dim,
                "alpha": alpha,
                "beta": beta,
                "percentile": percentile,
                "config_hash": source_data["stage4_hash"],
            },
            "environment": collect_environment_info(),
            "source_dataset": {
                "numeric_id": dataset_id,
                "name": source_name,
                "total_input_lines": source_data["total_input_lines"],
                "valid_lines": source_data["valid_lines_count"],
                "skipped_lines": source_data["skipped_lines_count"],
            },
            "parser": {
                "numeric_id": parser_id,
                "name": source_data["parser"].parser_name,
                "version": source_data["parser"].parser_version,
            },
            "embedder": {
                "numeric_id": embedding_id,
                "name": source_data["embedder"].model_name,
                "embedding_dimension": source_data["embedder"].embedding_dimension,
                "model_metadata": source_data["embedder"].model_metadata,
                "statistics": source_data["stats"],
            },
            "sequences": {
                "window_size": window,
                "stride": stride,
                "num_sequences": len(source_sequences),
                "sequence_shape": list(source_sequences.shape),
            },
        }

        if train_results:
            full_metadata["training"] = train_results
        if eval_results:
            full_metadata["evaluation"] = {
                k: v for k, v in eval_results.items() if k not in ["reconstruction_errors", "predictions"]
            }

        run_results_dir = self.artifact_manager.save_run_summary(
            config_hash=source_data["stage4_hash"],
            full_metadata=full_metadata,
            parsed_dir=source_data["parsed_dir"],
            embedding_dir=source_data["embedding_dir"],
            sequence_dir=source_data["sequence_dir"],
        )

        logger.info("=" * 60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Source Dataset      : {source_name} ({len(source_data['parsed_records'])} records)")
        if target_name:
            logger.info(f"Target Dataset      : {target_name} ({len(target_sequences)} sequences)")
        logger.info(f"Embedding Matrix    : [{len(source_data['embeddings'])}, {source_data['embedder'].embedding_dimension}]")
        logger.info(f"Sequence Tensor     : {list(source_sequences.shape)}")
        if eval_results:
            logger.info(f"Anomaly Detection   : Threshold={eval_results['threshold']:.4f}, Anomalies={eval_results['predicted_anomalies']}")
        logger.info(f"Total Runtime       : {elapsed_time}s ({throughput} records/sec)")
        logger.info(f"Run Output Directory: {run_results_dir}")
        logger.info("=" * 60)

        return {
            "status": "SUCCESS",
            "stage": 6 if not skip_training else 4,
            "dataset": source_name,
            "target_dataset": target_name,
            "parser": source_data["parser"].parser_name,
            "embedder": source_data["embedder"].model_name,
            "config_hash": source_data["stage4_hash"],
            "num_records": len(source_data["parsed_records"]),
            "valid_lines": source_data["valid_lines_count"],
            "skipped_lines": source_data["skipped_lines_count"],
            "embedding_shape": list(source_data["embeddings"].shape),
            "sequence_shape": list(source_sequences.shape),
            "num_sequences": len(source_sequences),
            "training_results": train_results,
            "evaluation_results": eval_results,
            "elapsed_time": elapsed_time,
            "throughput": throughput,
            "run_results_dir": run_results_dir,
            "metadata": full_metadata,
        }
