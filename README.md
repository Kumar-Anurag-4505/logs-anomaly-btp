# Log Representation & Anomaly Detection Pipeline (LogDLR)

An extensible, modular, and reproducible log representation and cross-system anomaly detection framework following the paper:

> **LogDLR: Unsupervised Cross-System Log Anomaly Detection Through Domain-Invariant Latent Representation**  
> *IEEE Transactions on Dependable and Secure Computing (TDSC 2025)*

This pipeline establishes an end-to-end framework starting from raw log parsing, universal sentence embeddings, sliding-window sequence slicing, **Transformer-based Autoencoding**, **Domain-Adversarial cross-system adaptation (GRL + Domain Discriminator)**, and **Unsupervised Anomaly Detection** using reconstruction errors.

---

## 1. Project Architecture

```text
                        RAW LOG DATASETS
                 (Source: HDFS / Target: OpenStack)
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
                  ┌─────────────┴─────────────┐
                  ▼                           ▼
       [Single-System Training]    [Cross-System Adaptation]
        Transformer Autoencoder     Transformer Autoencoder
                                    + GRL + Domain Discriminator
                                │
                                ▼
                Bottleneck Latent Representation (Z)
                                │
                                ▼
                Transformer Sequence Reconstruction (X_hat)
                                │
                                ▼
                    Reconstruction Error RE(X)
                                │
                                ▼
                 Algorithm 1 / Percentile Thresholding (delta)
                                │
                                ▼
                Anomaly Predictions & Evaluation Report
                     (results/runs/run_<hash>/)
```

---

## 2. Installation & Prerequisites

### Requirements
- **Python**: Version `3.10+` (Tested on `3.11`, `3.12`)
- **PyTorch**: `2.0+`
- **Transformers**: `4.30+`
- **NumPy**: `1.24+`

### Setup Commands
```bash
# Clone repository
git clone https://github.com/Kumar-Anurag-4505/logs-anomaly-btp.git
cd logs-anomaly-btp

# Create and activate virtual environment (optional)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required dependencies
pip install torch transformers numpy
```

---

## 3. Dataset Setup

Place sample log files under `data/`:
- **HDFS**: `data/HDFS/HDFS_2k.log`
- **OpenStack**: `data/OpenStack/OpenStack_2k.log`

```bash
mkdir -p data/HDFS data/OpenStack
# Copy HDFS_2k.log into data/HDFS/
# Copy OpenStack_2k.log into data/OpenStack/
```

To automatically populate sample datasets from LogHub:
```bash
python scripts/download_datasets.py
```

---

## 4. CLI Usage & Execution Examples

All configuration parameters are exposed via numeric identifiers and command-line flags.

### Numeric Selectors Reference
- **`--dataset`**: `1` = HDFS, `2` = OpenStack (Source Dataset)
- **`--target-dataset`**: `1` = HDFS, `2` = OpenStack (Target Dataset for Cross-System Training)
- **`--parser`**: `1` = LogDLR Simple System-Independent Parser
- **`--embedding`**: `1` = Sentence-BERT (SBERT), `2` = LogLM Hidden-State Research Adapter
- **`--resume`**: `0` = Start from scratch, `1` = Parsed stage, `2` = Embedding stage, `3` = Sequence stage, `4` = Model stage, `5` = Evaluation stage

### Execution Examples

#### 1. Single-System LogDLR Autoencoder on HDFS (Window=20, Stride=1, Epochs=20)
```bash
python main.py --dataset 1 --parser 1 --embedding 1 --window 20 --stride 1 --epochs 20 --seed 42
```

#### 2. Cross-System LogDLR (Source: HDFS -> Target: OpenStack) with Domain Adaptation
```bash
python main.py --dataset 1 --target-dataset 2 --parser 1 --embedding 1 --epochs 30 --beta 1.0
```

#### 3. SBERT Representation on OpenStack with Unique Entry Deduplication
```bash
python main.py --dataset 2 --parser 1 --embedding 1 --window 20 --deduplicate --epochs 20
```

#### 4. LogLM Hidden-State Research Adapter on GPU
```bash
python main.py --dataset 1 --target-dataset 2 --parser 1 --embedding 2 --model-path /path/to/LogLM --device cuda --dtype float16
```

#### 5. Skip Model Training (Run Representation Pipeline Only)
```bash
python main.py --dataset 1 --embedding 1 --skip-training
```

#### 6. Resume Execution from Sequence Stage
```bash
python main.py --dataset 1 --embedding 1 --resume 3 --epochs 20
```

#### 7. Display Full CLI Help
```bash
python main.py --help
```

---

## 5. LogDLR Model Architecture Details

### 1. Transformer-Based Autoencoder ($\theta_e, \theta_d$)
- **Encoder**: Adds 1D sinusoidal positional encodings, processes through $l=4$ Transformer layers ($h=16$ attention heads, $\text{FFN}=1024$), flattens sequence $\mathbb{R}^{w \times d_e} \to \mathbb{R}^{w \cdot d_e}$, and projects linearly to bottleneck latent representation $Z \in \mathbb{R}^{d_z}$ ($d_z=512$).
- **Decoder**: Symmetrical structure projecting $Z \in \mathbb{R}^{d_z} \to \mathbb{R}^{w \cdot d_e}$, reshapes to $\mathbb{R}^{w \times d_e}$, and processes through $l=4$ Transformer layers to reconstruct sequence $\hat{X} \in \mathbb{R}^{w \times d_e}$.
- **Loss Function**:
  $$\mathcal{L}_{AE} = \mathcal{L}_{RE} + \alpha \mathcal{L}_{EM} = \frac{1}{n}\sum_{i=1}^n \|X_i - \hat{X}_i\|_2^2 + \frac{\alpha}{n}\sum_{i=1}^n \|Z_i\|_2^2 \quad (\alpha = 0.1)$$

### 2. Domain-Adversarial Training (Cross-System)
- **Gradient Reversal Layer (GRL)**: Inverts gradients during backpropagation with warmup schedule:
  $$\lambda_p = \frac{2}{1 + \exp(-10p)} - 1 \quad \text{where } p = \frac{\text{epoch}}{\text{total\_epochs}}$$
- **Domain Discriminator**: 2-layer MLP with $\text{LeakyReLU}$ predicting whether $Z$ originates from source ($q=0$) or target ($q=1$) domain.
- **Combined Minimax Objective**:
  $$\min_{\theta_e, \theta_d} \max_{\theta_D} \left[\mathcal{L}_{AE}(\theta_e, \theta_d) - \beta \mathcal{L}_D(\theta_e, \theta_D)\right] \quad (\beta = 1.0)$$

### 3. Anomaly Detection & Thresholding (Algorithm 1)
- **Anomaly Score**: Sequence reconstruction error $RE(X) = \|X - \hat{X}\|_2^2$.
- **Decision Rule**: $\text{Anomaly if } RE(X) > \delta \text{ else Normal}$.
- **Threshold Selection**: Uses Algorithm 1 (grid search maximizing validation $F_1$-score) when validation labels are available, with automatic fallback to percentile thresholding (e.g. 99th percentile) when unlabeled.

---

## 6. Directory Layout

All outputs, checkpoints, trained weights, and run summaries are structured under `results/`:

```text
results/
├── parsed/
│   └── <dataset>/<parser>/
│       ├── records.jsonl
│       ├── metadata.json
│       └── checkpoint.json
├── embeddings/
│   └── <dataset>/<parser>/<embedder>/
│       ├── embeddings.npy
│       ├── index_mapping.jsonl
│       ├── metadata.json
│       └── checkpoint.json
├── sequences/
│   └── <dataset>/<parser>/<embedder>/w20_s1/
│       ├── sequences.npy
│       ├── index_mapping.jsonl
│       ├── metadata.json
│       └── checkpoint.json
├── models/
│   └── <domain_tag>/<parser>/<embedder>/
│       ├── best_model.pt
│       ├── latest_model.pt
│       └── training_history.json
└── runs/
    └── run_<config_hash>/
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

## 7. Running Tests

Run the complete test suite (37 unit and integration tests covering datasets, parsers, embedders, sequences, autoencoders, GRL, domain discriminators, trainers, and detectors):

```bash
python -m unittest discover -s tests
```
