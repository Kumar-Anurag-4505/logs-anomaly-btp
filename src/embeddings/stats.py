from typing import Any, Dict
import numpy as np


def calculate_embedding_stats(embeddings: np.ndarray, sample_size: int = 100) -> Dict[str, Any]:
    """
    Computes summary metrics and health checks on an embedding matrix.

    Args:
        embeddings: 2D numpy array of shape [N, D]
        sample_size: Maximum number of vectors to sample for pairwise cosine similarity

    Returns:
        Dictionary of statistical summary metrics.
    """
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {embeddings.shape}")

    num_records, dim = embeddings.shape

    # Check for NaN / Inf
    nan_count = int(np.isnan(embeddings).sum())
    inf_count = int(np.isinf(embeddings).sum())

    # L2 norms
    norms = np.linalg.norm(embeddings, axis=1)
    zero_vectors = int((norms == 0).sum())

    stats = {
        "num_vectors": num_records,
        "embedding_dimension": dim,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_vector_count": zero_vectors,
        "l2_norm_stats": {
            "mean": float(np.mean(norms)),
            "std": float(np.std(norms)),
            "min": float(np.min(norms)),
            "max": float(np.max(norms)),
        },
    }

    # Cosine similarity on random sample
    if num_records > 1:
        sample_n = min(num_records, sample_size)
        indices = np.random.choice(num_records, size=sample_n, replace=False)
        sample_vecs = embeddings[indices]

        # Normalize sample vectors
        sample_norms = np.linalg.norm(sample_vecs, axis=1, keepdims=True)
        sample_norms[sample_norms == 0] = 1e-9
        normalized_sample = sample_vecs / sample_norms

        # Pairwise cosine matrix
        cos_sim_matrix = np.dot(normalized_sample, normalized_sample.T)
        # Extract upper triangle excluding diagonal
        upper_tri_indices = np.triu_indices(sample_n, k=1)
        pairwise_cos = cos_sim_matrix[upper_tri_indices]

        if len(pairwise_cos) > 0:
            stats["sample_cosine_similarity"] = {
                "sample_size": sample_n,
                "mean": float(np.mean(pairwise_cos)),
                "std": float(np.std(pairwise_cos)),
                "min": float(np.min(pairwise_cos)),
                "max": float(np.max(pairwise_cos)),
            }

    return stats
