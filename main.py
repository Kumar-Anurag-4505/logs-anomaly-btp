import sys
from src.cli.args import parse_args
from src.pipeline.runner import PipelineRunner


def main():
    args = parse_args()

    try:
        runner = PipelineRunner(output_dir=args.output_dir)
        result = runner.run_full_pipeline(
            dataset_id=args.dataset,
            target_dataset=args.target_dataset,
            parser_id=args.parser,
            embedding_id=args.embedding,
            window=args.window,
            stride=args.stride,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=args.device,
            dtype=args.dtype,
            pooling=args.pooling,
            seed=args.seed,
            model_path=args.model_path,
            data_path=args.data_path,
            target_data_path=args.target_data_path,
            resume_stage=args.resume,
            force=args.force,
            verbose=args.verbose,
            deduplicate=args.deduplicate,
            epochs=args.epochs,
            lr=args.lr,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            latent_dim=args.latent_dim,
            dim_feedforward=args.dim_feedforward,
            alpha=args.alpha,
            beta=args.beta,
            percentile=args.percentile,
            skip_training=args.skip_training,
        )

        print("\n" + "=" * 60)
        print("LOGDLR EXPERIMENT EXECUTION SUMMARY")
        print("=" * 60)
        print(f"Status             : {result['status']}")
        print(f"Stage Reached      : Stage {result['stage']}")
        print(f"Source Dataset     : {result['dataset']}")
        if result.get("target_dataset"):
            print(f"Target Dataset     : {result['target_dataset']} (Cross-System Domain Adaptation)")
        print(f"Parser             : {result['parser']}")
        print(f"Embedder           : {result['embedder']}")
        print(f"Config Hash        : {result['config_hash'][:8]}")
        print(f"Parsed Records     : {result['num_records']}")
        print(f"Embedding Shape    : {result['embedding_shape']}")
        print(f"Sequence Tensor    : {result['sequence_shape']}")
        print(f"Num Sequences      : {result['num_sequences']}")
        if result.get("training_results"):
            train_res = result["training_results"]
            print(f"Best AE Loss       : {train_res['best_loss']:.5f} ({train_res['epochs']} epochs)")
        if result.get("evaluation_results"):
            eval_res = result["evaluation_results"]
            print(f"Detection Threshold: {eval_res['threshold']:.5f}")
            print(f"Predicted Anomalies: {eval_res['predicted_anomalies']} / {eval_res['num_sequences']} ({eval_res['predicted_anomaly_rate'] * 100:.2f}%)")
            if "f1_score" in eval_res:
                print(f"F1-Score / Prec/Rec: {eval_res['f1_score']} / {eval_res['precision']} / {eval_res['recall']}")
        print(f"Execution Time     : {result['elapsed_time']}s ({result['throughput']} rec/s)")
        print(f"Run Output Dir     : {result['run_results_dir']}")
        print("=" * 60)

    except Exception as e:
        print(f"\n[!] Pipeline execution error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
