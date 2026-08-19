import argparse
import sys
from src.pipeline.runner import PipelineRunner


def main():
    parser = argparse.ArgumentParser(
        description="Log Representation Research Pipeline — Modular & Extensible Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Numeric Dataset Identifiers (--dataset):
  1 : HDFS (data/HDFS/HDFS_2k.log)
  2 : OpenStack (data/OpenStack/OpenStack_2k.log)

Numeric Parser Identifiers (--parser):
  1 : LogDLR Simple System-Independent Parser (lowercase + non-alpha removal)

Numeric Embedding Identifiers (--embedding):
  1 : Sentence-BERT (default model: sentence-transformers/all-MiniLM-L6-v2)
  2 : LogLM Hidden-State Research Adapter (LLaMA-based representation model)

Token Pooling Strategies (--pooling):
  mean       : Attention-mask-aware mean pooling over valid tokens (default)
  max        : Max pooling over valid tokens
  cls        : First token [CLS] vector
  last_token : Vector of the last valid token

Numeric Resume Stage Identifiers (--resume):
  0 : Start pipeline from scratch
  1 : Parsed-data stage (LogDLR parser output)
  2 : Embedding stage (SBERT / LogLM embedding matrix)
  3 : Sequence stage (Sliding-window sequence construction — reserved for Stage 3)

Examples:
  python main.py --dataset 1 --embedding 1
  python main.py --dataset 2 --embedding 1 --deduplicate
  python main.py --dataset 1 --embedding 2 --model-path /path/to/loglm --device cuda
  python main.py --dataset 1 --embedding 1 --resume 2
""",
    )

    parser.add_argument(
        "--dataset",
        type=int,
        required=True,
        help="Numeric identifier for dataset selection (1=HDFS, 2=OpenStack).",
    )
    parser.add_argument(
        "--parser",
        type=int,
        default=1,
        help="Numeric identifier for parser selection (default: 1 = LogDLR Simple System-Independent Parser).",
    )
    parser.add_argument(
        "--embedding",
        type=int,
        default=1,
        help="Numeric identifier for embedding model selection (default: 1 = SBERT, 2 = LogLM).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional custom model path or HuggingFace checkpoint identifier.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional custom path to input raw log file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Base directory for persisting research artifacts and checkpoints (default: 'artifacts').",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Base directory for persisting experiment result reports (default: 'results').",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence token length for embedding model tokenizer (default: 128).",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "max", "cls", "last_token"],
        help="Token pooling strategy over hidden states (default: 'mean').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device selector for embedding inference (e.g. 'cpu', 'cuda', 'mps') (default: 'cpu').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Floating point precision for model execution (default: 'float32').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding vector inference (default: 32).",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Enable content deduplication during encoding to accelerate throughput.",
    )
    parser.add_argument(
        "--resume",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="Stage identifier to resume execution from (0=start, 1=parsed-data stage, 2=embedding stage).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation of stage outputs ignoring existing checkpoint cache.",
    )

    args = parser.parse_args()

    try:
        runner = PipelineRunner(
            base_output_dir=args.output_dir, results_dir=args.results_dir
        )
        result = runner.run_stage2(
            dataset_id=args.dataset,
            parser_id=args.parser,
            embedding_id=args.embedding,
            model_path=args.model_path,
            data_path=args.data_path,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pooling=args.pooling,
            device=args.device,
            dtype=args.dtype,
            deduplicate=args.deduplicate,
            resume_stage=args.resume,
            force=args.force,
        )

        print("\n" + "=" * 50)
        print("PIPELINE STAGE 2 SUMMARY REPORT")
        print("=" * 50)
        print(f"Status             : {result['status']}")
        print(f"Dataset            : {result['dataset']}")
        print(f"Parser             : {result['parser']}")
        print(f"Embedder           : {result['embedder']}")
        print(f"Target Directory   : {result['target_dir']}")
        print(f"Config Hash        : {result['config_hash'][:8]}")
        print(f"Embedding Matrix   : {result['embedding_shape']}")
        print(f"Total Vectors      : {result['num_embeddings']}")
        if "result_report_path" in result:
            print(f"Results Report     : {result['result_report_path']}")
        print("=" * 50)

    except Exception as e:
        print(f"\n[!] Pipeline execution error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
