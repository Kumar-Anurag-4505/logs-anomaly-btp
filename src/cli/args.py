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

2. Target Dataset for Cross-System (--target-dataset):
   1 : HDFS (data/HDFS/HDFS_2k.log)
   2 : OpenStack (data/OpenStack/OpenStack_2k.log)

3. Parser Selectors (--parser):
   1 : LogDLR Simple System-Independent Parser (content extraction + lowercase + non-alpha removal)

4. Embedding Model Selectors (--embedding):
   1 : Sentence-BERT (default model: sentence-transformers/all-MiniLM-L6-v2)
   2 : LogLM Hidden-State Research Adapter (LLaMA-based model: lunyiliu/LogLM)

5. Stage Resume Identifiers (--resume):
   0 : Start pipeline from scratch (default)
   1 : Parsed-data stage (LogDLR parser output)
   2 : Embedding stage (SBERT / LogLM embedding matrix)
   3 : Sequence stage (Sliding-window sequence matrix)
   4 : Model training stage (LogDLR Autoencoder checkpoint)
   5 : Anomaly detection evaluation stage

======================================================================
EXAMPLES
======================================================================
  # Run baseline SBERT single-system autoencoder pipeline on HDFS:
  python main.py --dataset 1 --parser 1 --embedding 1 --window 20 --stride 1 --epochs 20

  # Run Cross-System LogDLR (Source: HDFS -> Target: OpenStack) with domain adaptation:
  python main.py --dataset 1 --target-dataset 2 --parser 1 --embedding 1 --epochs 30 --beta 1.0

  # Resume execution from sequence stage and train:
  python main.py --dataset 1 --embedding 1 --resume 3 --epochs 20
""",
    )

    parser.add_argument(
        "--dataset",
        type=int,
        required=True,
        help="Numeric identifier for dataset selection (1=HDFS, 2=OpenStack).",
    )
    parser.add_argument(
        "--target-dataset",
        type=int,
        default=None,
        help="Optional numeric identifier for target system dataset in cross-system training (1=HDFS, 2=OpenStack).",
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
        help="Batch size for embedding and model training (default: 32).",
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
        help="Device selector for embedding inference and model training (e.g. 'cpu', 'cuda', 'mps') (default: 'cpu').",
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
        "--target-data-path",
        type=str,
        default=None,
        help="Optional custom path to target raw log file for cross-system training.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Unified directory for persisting outputs, checkpoints, and run results (default: 'results').",
    )
    parser.add_argument(
        "--resume",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4, 5],
        help="Stage identifier to resume execution from (0=start, 1=parsed, 2=embeddings, 3=sequences, 4=model, 5=eval).",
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
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs for LogDLR autoencoder (default: 20).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for Adam optimizer (default: 0.0001).",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Number of Transformer layers in encoder and decoder (default: 4).",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=16,
        help="Number of multi-head attention heads (default: 16).",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=512,
        help="Bottleneck latent dimension d_z (default: 512).",
    )
    parser.add_argument(
        "--dim-feedforward",
        type=int,
        default=1024,
        help="Dimension of Transformer feedforward layer (default: 1024).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Weight of L2 latent regularization L_EM in autoencoder loss (default: 0.1).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Weight of domain-adversarial loss L_D in cross-system training (default: 1.0).",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="Percentile threshold for unsupervised anomaly detection fallback (default: 99.0).",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip Autoencoder training and stop after Stage 4 sequences.",
    )

    return parser.parse_args()

