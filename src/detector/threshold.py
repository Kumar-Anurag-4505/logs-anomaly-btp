from typing import List, Optional, Tuple, Union
import numpy as np


class ThresholdSelector:
    """
    Implements threshold selection for LogDLR anomaly detection:
      1. Algorithm 1 from paper (grid search between mean normal and mean abnormal losses to maximize F1).
      2. Unsupervised percentile thresholding when labels are not provided.
    """

    @staticmethod
    def select_threshold_algorithm1(
        recon_losses: Union[np.ndarray, List[float]],
        labels: Union[np.ndarray, List[int]],
        num_candidates: int = 100,
    ) -> Tuple[float, float]:
        """
        Algorithm 1: Threshold Selection for Anomaly Detection (from LogDLR paper).
        Args:
            recon_losses: Array/list of sequence reconstruction errors.
            labels: Ground truth binary labels (0 = normal, 1 = anomaly).
            num_candidates: Number of candidate thresholds to evaluate (default: 100).
        Returns:
            optimal_threshold (delta): Optimal reconstruction error threshold.
            max_f1: Best validation F1-score achieved.
        """
        losses = np.asarray(recon_losses, dtype=np.float32)
        y_true = np.asarray(labels, dtype=np.int64)

        if len(losses) != len(y_true):
            raise ValueError(
                f"Mismatch: len(losses)={len(losses)} != len(labels)={len(y_true)}"
            )

        normal_losses = losses[y_true == 0]
        anomaly_losses = losses[y_true == 1]

        if len(anomaly_losses) == 0:
            # Fallback to percentile if no anomalies in validation
            delta = float(np.percentile(normal_losses, 99.0)) if len(normal_losses) > 0 else 0.5
            return delta, 0.0

        if len(normal_losses) == 0:
            # Fallback to minimum anomaly loss
            delta = float(np.min(anomaly_losses))
            return delta, 1.0

        mean_n = float(np.mean(normal_losses))
        mean_a = float(np.mean(anomaly_losses))

        # If mean_a <= mean_n (edge case in early training), sweep across range
        if mean_a <= mean_n:
            step_size = (np.max(losses) - np.min(losses)) / max(1, num_candidates)
            start_val = np.min(losses)
        else:
            step_size = (mean_a - mean_n) / max(1, num_candidates)
            start_val = mean_n

        max_f1 = -1.0
        best_delta = mean_n

        for i in range(num_candidates + 1):
            current_threshold = start_val + i * step_size
            predictions = (losses > current_threshold).astype(np.int64)

            tp = np.sum((predictions == 1) & (y_true == 1))
            fp = np.sum((predictions == 1) & (y_true == 0))
            fn = np.sum((predictions == 0) & (y_true == 1))

            precision = tp / max(1, (tp + fp))
            recall = tp / max(1, (tp + fn))
            f1 = (2 * precision * recall) / max(1e-8, (precision + recall))

            if f1 > max_f1:
                max_f1 = f1
                best_delta = current_threshold

        return float(best_delta), float(max_f1)

    @staticmethod
    def select_threshold_percentile(
        recon_losses: Union[np.ndarray, List[float]],
        percentile: float = 99.0,
    ) -> float:
        """
        Unsupervised statistical threshold selection based on the given percentile of normal reconstruction losses.
        """
        losses = np.asarray(recon_losses, dtype=np.float32)
        if len(losses) == 0:
            return 0.5
        return float(np.percentile(losses, percentile))
