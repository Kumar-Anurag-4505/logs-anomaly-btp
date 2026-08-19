# Log Representation Research Pipeline

An extensible, modular, and reproducible log representation generation framework inspired by the paper:

> **LogDLR: Unsupervised Cross-System Log Anomaly Detection Through Domain-Invariant Latent Representation**  
> *IEEE Transactions on Dependable and Secure Computing (TDSC 2025)*

This pipeline establishes a clean **$Parser \times Embedding Model$** factorial experimental infrastructure for extracting semantic log representations and constructing sequence matrices, stopping **strictly before anomaly detection**.

---

## 1. Project Architecture

```text
                        RAW LOG DATASET
                 (HDFS_2k.log / OpenStack_2k.log)
                               │
                               ▼
                        Dataset Loader
                   (`HDFSDatasetLoader` /
                 `OpenStackDatasetLoader`)
                               │
                               ▼
                       LogRecord Linked Data
                               │
                               ▼
                    Parser 1 (LogDLR Baseline)
                  (Content Field Extraction →
              Lowercase → Remove Non-Alphabetic)
                               │
                               ▼
                       Parsed Text Records
                 (results/parsed/<dataset>/...)
                               │
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
          --embedding 1               --embedding 2
          SBERTEmbedder               LogLMEmbedder
      [Sentence Transformer]      [LLaMA Hidden-State Adapter]
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                   Configurable Token Pooling
              (`mean` | `max` | `cls` | `last_token`)
                               │
                               ▼
                   Embedding Matrix [N, D]
               (results/embeddings/<dataset>/...)
                               │
                               ▼
                 Sliding Window Sequence Builder
                       (w = 20, s = 1)
                               │
                               ▼
               Sequence Tensor [num_seq, w, D]
                (results/sequences/<dataset>/...)
                               │
                               ▼
                     Unified Experiment Runs
                    (results/runs/run_<hash>/)
```

---

## 2. Installation & Prerequisites

### Requirements
- **Python**: Version `3.10+` (Tested on `3.12`)
- **PyTorch**: `2.0+`
- **Transformers**: `4.30+`
- **NumPy**: `1.24+`

### Setup Commands
```bash
# Clone repository
git clone https://github.com/user/BTP_2027.git
cd BTP_2027

# Create and activate virtual environment (optional)
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install torch transformers numpy
```

---

## 3. Dataset Setup

Treat the provided LogHub 2k sample logs as fixed sample datasets.

Place the sample log files in the following directory paths:
- **HDFS**: `data/HDFS/HDFS_2k.log`
- **OpenStack**: `data/OpenStack/OpenStack_2k.log`

```bash
mkdir -p data/HDFS data/OpenStack
# Copy HDFS_2k.log into data/HDFS/
# Copy OpenStack_2k.log into data/OpenStack/
```

To automatically populate sample datasets from LogHub, execute:
```bash
python scripts/populate_sample_datasets.py
```

---

## 4. CLI Usage & Examples

All configuration parameters are exposed via numeric identifiers and command-line flags.

### Numeric Selectors Reference
- **`--dataset`**: `1` = HDFS, `2` = OpenStack
- **`--parser`**: `1` = LogDLR Simple System-Independent Parser
- **`--embedding`**: `1` = Sentence-BERT (SBERT), `2` = LogLM Hidden-State Research Adapter
- **`--resume`**: `0` = Start from scratch, `1` = Parsed stage, `2` = Embedding stage, `3` = Sequence stage

### Execution Examples

#### 1. Baseline SBERT Representation on HDFS (Window=20, Stride=1)
```bash
python main.py --dataset 1 --parser 1 --embedding 1 --window 20 --stride 1 --seed 42
```

#### 2. SBERT Representation on OpenStack with Unique Entry Deduplication
```bash
python main.py --dataset 2 --parser 1 --embedding 1 --window 20 --deduplicate
```

#### 3. LogLM Hidden-State Research Adapter Execution on GPU
```bash
python main.py --dataset 1 --parser 1 --embedding 2 --model-path /path/to/LogLM --device cuda --dtype float16
```

#### 4. Resume Execution from Embedding Stage
```bash
python main.py --dataset 1 --embedding 1 --resume 2
```

#### 5. Force Recomputation of All Pipeline Stages
```bash
python main.py --dataset 1 --embedding 1 --force
```

#### 6. Display Full CLI Help & Numeric Mappings
```bash
python main.py --help
```

---

## 5. Parser 1: LogDLR Baseline Explanation

Parser 1 implements the exact system-independent preprocessing pipeline described in the LogDLR paper:

1. **Extract Content Field**: Extracts the message payload (stripping system-specific timestamp/component headers).
2. **Lowercase**: Converts all text characters to lowercase.
3. **Remove Non-Alphabetic Characters**: Replaces punctuation, numbers, and symbols with spaces (`re.sub(r'[^a-z]+', ' ', text)`), then normalizes whitespace.

> **Research Constraint**: Parser 1 does **NOT** use Drain, Spell, regular expression templates, or tag replacements (`<IP>`, `<NUM>`, `<PID>`). This maintains system independence without manually engineered templates.

---

## 6. Embedding Backends Explanation

### 1. SBERT (`SBERTEmbedder`)
- **Default Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
- Configurable via `--model-path`.
- Operates in deterministic evaluation mode (`model.eval()`, `torch.no_grad()`).

### 2. LogLM (`LogLMEmbedder` - Research Adapter)
- **Repository**: [lunyiliu/LogLM](https://github.com/lunyiliu/LogLM)
- Formally implemented as an **experimental research adapter** extracting final hidden states from LLaMA-based LogLM models.
- Applies attention-mask-aware token pooling over valid non-padding tokens.
- Supports configurable token pooling (`mean`, `max`, `cls`, `last_token`), lazy weight loading, precision selection (`float32`, `float16`, `bfloat16`), and low-memory mode.

---

## 7. Unified Results Directory Layout

All outputs, intermediate cached stages, and run logs are organized under a single **`results/`** root directory:

```text
results/
├── parsed/
│   ├── hdfs/simple_system_independent/
│   │   ├── records.jsonl
│   │   ├── metadata.json
│   │   └── checkpoint.json
│   └── openstack/simple_system_independent/
│
├── embeddings/
│   ├── hdfs/simple_system_independent/sbert/
│   │   ├── embeddings.npy
│   │   ├── index_mapping.jsonl
│   │   ├── metadata.json
│   │   └── checkpoint.json
│   └── ...
│
├── sequences/
│   ├── hdfs/simple_system_independent/sbert/w20_s1/
│   │   ├── sequences.npy
│   │   ├── index_mapping.jsonl
│   │   ├── metadata.json
│   │   └── checkpoint.json
│   └── ...
│
└── runs/
    └── run_c14f4096/
        ├── raw_metadata.json
        ├── metadata/
        │   ├── config.json
        │   ├── dataset.json
        │   ├── environment.json
        │   ├── model.json
        │   └── parser.json
        └── logs/
            └── run.log
```

---

## 8. Checkpoint & Resume Semantics

The pipeline maintains 4 hierarchical stages inside `results/`:
- **Stage 1**: Dataset Loaded
- **Stage 2**: Parsed Data (`results/parsed/`)
- **Stage 3**: Embeddings (`results/embeddings/`)
- **Stage 4**: Sequences (`results/sequences/`)

If a stage output exists and its configuration signature (MD5 hash of dataset, parser settings, model parameters, window size, and stride) matches, the pipeline reuses the cached output.

- **Cross-Run Reuse**: Running `HDFS + Parser 1 + SBERT` followed by `HDFS + Parser 1 + LogLM` reuses `results/parsed/hdfs/simple_system_independent/` automatically.
- **Cache Invalidation**: Changing `--window` or `--stride` invalidates Stage 4 sequences while preserving Stage 3 embeddings.

---

## 9. Extension Guide

The framework is designed for modular extension without modifying existing source files.

### Adding a New Dataset
1. Create `src/datasets/my_dataset.py` inheriting from `DatasetLoader` in `src/datasets/base.py`.
2. Register numeric ID `3` in `DATASET_REGISTRY` in `src/datasets/registry.py`.

### Adding a New Parser
1. Create `src/parsers/my_parser.py` inheriting from `BaseParser` in `src/parsers/base.py`.
2. Register numeric ID `2` in `PARSER_REGISTRY` in `src/parsers/registry.py`.

### Adding a New Embedding Model
1. Create `src/embeddings/my_model.py` inheriting from `BaseEmbeddingModel` in `src/embeddings/base.py`.
2. Register numeric ID `3` in `EMBEDDING_REGISTRY` in `src/embeddings/registry.py`.

### Adding a New Sequence Builder
1. Create `src/sequences/my_builder.py` inheriting from `BaseSequenceBuilder` in `src/sequences/base.py`.

---

## 10. Running Tests

Run the complete test suite (24 unit and integration tests):
```bash
python3 -m unittest discover -s tests
```
