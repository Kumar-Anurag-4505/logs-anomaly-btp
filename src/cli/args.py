import argparse


def parse_args():
    """
    Parses command-line arguments for the Log Representation Research Pipeline.
    Exposes numeric model/parser/dataset mappings and all pipeline hyperparameters.
    """
    parser = argparse.ArgumentParser(
        description="Log Representation Research Pipeline — Extensible & Modular Architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
======================================================================
NUMERIC MAPPING REFERENCE & PIPELINE HYPERPARAMETERS
======================================================================

1. Dataset Selectors (--dataset):
   1 : HDFS (data/HDFS/HDFS_2k.log)
   2 : OpenStack (data/OpenStack/OpenStack_2k.log)

2. Parser Selectors (--parser):
   1 : LogDLR Simple System-Independent Parser (content extraction + lowercase + non-alpha removal)

3. Embedding Model Selectors (--embedding):
   1 : Sentence-BERT (default model: sentence-transformers/all-MiniLM-L6-v2)
   2 : LogLM Hidden-State Research Adapter (LLaMA-based model: lunyiliu/LogLM)

4. Token Pooling Strategies (--pooling):
   mean       : Attention-mask-aware mean pooling over valid tokens (default)
   max        : Max pooling over valid tokens
   cls        : First token [CLS] vector
   last_token : Vector of the last valid token

5. Stage Resume Identifiers (--resume):
   0 : Start pipeline from scratch (default)
   1 : Parsed-data stage (LogDLR parser output)
   2 : Embedding stage (SBERT / LogLM embedding matrix)
   3 : Sequence stage (Sliding-window sequence matrix)

======================================================================
EXAMPLES
======================================================================
  # Run baseline SBERT pipeline on HDFS with window=20, stride=1:
  python main.py --dataset 1 --parser 1 --embedding 1 --window 20 --stride 1 --seed 42

  # Run LogLM pipeline with deduplication acceleration and GPU device:
  python main.py --dataset 1 --parser 1 --embedding 2 --device cuda --deduplicate

  # Resume execution from embedding stage:
  python main.py --dataset 1 --embedding 1 --resume 2

  # Force complete recomputation of all pipeline stages:
  python main.py --dataset 2 --embedding 1 --force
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
        "--window",
        type=int,
        default=20,
        help="Sliding window size (w) for sequence construction (default: 20).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Sliding window stride (s) for sequence construction (default: 1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding vector inference (default: 32).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence token length for model tokenizer (default: 128).",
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
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "max", "cls", "last_token"],
        help="Token pooling strategy over hidden states (default: 'mean').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic reproducibility (default: 42).",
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
        "--output-root",
        type=str,
        default="artifacts",
        help="Base directory for persisting reusable research artifacts and checkpoints (default: 'artifacts').",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Base directory for persisting experiment run results (default: 'results').",
    )
    parser.add_argument(
        "--resume",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="Stage identifier to resume execution from (0=start, 1=parsed, 2=embeddings, 3=sequences).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation of stage outputs ignoring existing checkpoint cache.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging output.",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Enable unique text content deduplication during encoding to accelerate throughput.",
    )

    return parser.parse_args()
