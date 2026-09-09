import unittest
import numpy as np
from src.detector.evaluator import AnomalyEvaluator
from src.detector.threshold import ThresholdSelector
from src.models.logdlr import LogDLRModel


class TestDetector(unittest.TestCase):

    def test_threshold_algorithm1(self):
        np.random.seed(42)
        # Normal losses around 0.1, Anomaly losses around 1.0
        normal_losses = np.random.normal(loc=0.1, scale=0.02, size=50)
        anomaly_losses = np.random.normal(loc=1.0, scale=0.05, size=20)

        all_losses = np.concatenate([normal_losses, anomaly_losses])
        labels = np.concatenate([np.zeros(50), np.ones(20)])

        threshold, max_f1 = ThresholdSelector.select_threshold_algorithm1(
            recon_losses=all_losses, labels=labels, num_candidates=50
        )

        self.assertGreater(threshold, 0.05)
        self.assertLess(threshold, 0.95)
        self.assertGreater(max_f1, 0.9)


    def test_threshold_percentile(self):
        losses = np.linspace(0.0, 10.0, 101)
        th = ThresholdSelector.select_threshold_percentile(losses, percentile=90.0)
        self.assertAlmostEqual(th, 9.0, places=1)

    def test_anomaly_evaluator_metrics(self):
        model = LogDLRModel(
            embedding_dim=16,
            window_size=5,
            latent_dim=32,
            num_layers=1,
            num_heads=2,
            dim_feedforward=64,
        )
        evaluator = AnomalyEvaluator(model=model, device="cpu", batch_size=4)

        dummy_seqs = np.random.randn(10, 5, 16).astype(np.float32)
        dummy_labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

        eval_res = evaluator.evaluate(
            test_sequences=dummy_seqs,
            threshold=1.0,
            test_labels=dummy_labels,
        )

        self.assertEqual(eval_res["num_sequences"], 10)
        self.assertIn("threshold", eval_res)
        self.assertIn("precision", eval_res)
        self.assertIn("recall", eval_res)
        self.assertIn("f1_score", eval_res)
        self.assertIn("confusion_matrix", eval_res)


if __name__ == "__main__":
    unittest.main()
