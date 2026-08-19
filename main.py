import sys
from src.cli.args import parse_args
from src.pipeline.runner import PipelineRunner


def main():
    args = parse_args()

    try:
        runner = PipelineRunner(
            base_output_dir=args.output_root,
            results_dir=args.results_dir,
        )
        result = runner.run_full_pipeline(
            dataset_id=args.dataset,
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
            resume_stage=args.resume,
            force=args.force,
            verbose=args.verbose,
            deduplicate=args.deduplicate,
        )

        print("\n" + "=" * 60)
        print("LOG REPRESENTATION PIPELINE SUMMARY")
        print("=" * 60)
        print(f"Status             : {result['status']}")
        print(f"Dataset            : {result['dataset']}")
        print(f"Parser             : {result['parser']}")
        print(f"Embedder           : {result['embedder']}")
        print(f"Config Hash        : {result['config_hash'][:8]}")
        print(f"Parsed Records     : {result['num_records']}")
        print(f"Embedding Shape    : {result['embedding_shape']}")
        print(f"Sequence Tensor    : {result['sequence_shape']}")
        print(f"Num Sequences      : {result['num_sequences']}")
        print(f"Execution Time     : {result['elapsed_time']}s ({result['throughput']} rec/s)")
        print(f"Run Output Dir     : {result['run_results_dir']}")
        print("=" * 60)

    except Exception as e:
        print(f"\n[!] Pipeline execution error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
