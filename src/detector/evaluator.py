from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from src.detector.threshold import ThresholdSelector
from src.models.logdlr import LogDLRModel


class AnomalyEvaluator:
    """
    Evaluator for LogDLR anomaly detection.
    Computes sequence reconstruction errors, threshold selection, and detection metrics.
    """

    def __init__(self, model: LogDLRModel, device: str = "cpu", batch_size: int = 64):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.batch_size = batch_size

    def compute_reconstruction_errors(
        self,
        sequences: np.ndarray,
    ) -> np.ndarray:
        """
        Computes reconstruction error RE(X_i) = ||X_i - \hat{X}_i||_2^2 for each sequence.
        Args:
            sequences: Numpy array of shape [num_sequences, window_size, embedding_dim]
        Returns:
            1D numpy array of shape [num_sequences] containing reconstruction error per sequence.
        """
        self.model.eval()
        recon_errors: List[float] = []

        num_seqs = len(sequences)
        with torch.no_grad():
            for i in range(0, num_seqs, self.batch_size):
                batch_np = sequences[i : i + self.batch_size]
                batch_tensor = torch.from_numpy(batch_np).float().to(self.device)

                x_hat, _, _ = self.model(batch_tensor, return_domain_logits=False)

                diff = batch_tensor - x_hat
                # Sum squared error over sequence steps and feature dimension
                seq_errors = torch.sum(diff ** 2, dim=[1, 2]).cpu().numpy()
                recon_errors.extend(seq_errors.tolist())

        return np.array(recon_errors, dtype=np.float32)

    def evaluate(
        self,
        test_sequences: np.ndarray,
        threshold: float,
        test_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Runs anomaly detection evaluation against test sequences with a given threshold.
        """
        errors = self.compute_reconstruction_errors(test_sequences)
        predictions = (errors > threshold).astype(np.int64)
        num_anomalies_pred = int(np.sum(predictions))

        result: Dict[str, Any] = {
            "num_sequences": len(test_sequences),
            "threshold": float(threshold),
            "predicted_anomalies": num_anomalies_pred,
            "predicted_anomaly_rate": round(float(num_anomalies_pred / max(1, len(test_sequences))), 4),
            "mean_reconstruction_error": round(float(np.mean(errors)), 6),
            "std_reconstruction_error": round(float(np.std(errors)), 6),
            "min_reconstruction_error": round(float(np.min(errors)), 6),
            "max_reconstruction_error": round(float(np.max(errors)), 6),
            "reconstruction_errors": errors.tolist(),
            "predictions": predictions.tolist(),
        }

        if test_labels is not None and len(test_labels) == len(test_sequences):
            y_true = np.asarray(test_labels, dtype=np.int64)
            tp = int(np.sum((predictions == 1) & (y_true == 1)))
            fp = int(np.sum((predictions == 1) & (y_true == 0)))
            fn = int(np.sum((predictions == 0) & (y_true == 1)))
            tn = int(np.sum((predictions == 0) & (y_true == 0)))

            precision = float(tp / max(1, tp + fp))
            recall = float(tp / max(1, tp + fn))
            f1 = float((2 * precision * recall) / max(1e-8, precision + recall))
            accuracy = float((tp + tn) / max(1, len(y_true)))

            result.update({
                "ground_truth_anomalies": int(np.sum(y_true)),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "accuracy": round(accuracy, 4),
                "confusion_matrix": {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                },
            })

        return result
