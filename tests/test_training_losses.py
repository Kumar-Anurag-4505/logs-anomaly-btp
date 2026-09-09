import os
import shutil
import tempfile
import unittest
import numpy as np
import torch
from src.models.logdlr import LogDLRModel
from src.training.losses import LogDLRLoss
from src.training.trainer import LogDLRTrainer


class TestTrainingLosses(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_logdlr_loss_computation(self):
        loss_fn = LogDLRLoss(alpha=0.1, beta=1.0)
        x = torch.zeros(4, 10, 16)
        x_hat = torch.ones(4, 10, 16)
        z = torch.ones(4, 32)
        domain_logits = torch.randn(4, 2)
        domain_labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

        total_loss, loss_dict = loss_fn(
            x=x,
            x_hat=x_hat,
            z=z,
            domain_logits=domain_logits,
            domain_labels=domain_labels,
        )

        self.assertGreater(loss_dict["loss_re"], 0.0)
        self.assertGreater(loss_dict["loss_em"], 0.0)
        self.assertGreater(loss_dict["loss_ae"], 0.0)
        self.assertGreater(loss_dict["loss_domain"], 0.0)
        self.assertGreater(loss_dict["loss_total"], 0.0)

    def test_logdlr_trainer_single_system(self):
        model = LogDLRModel(
            embedding_dim=16,
            window_size=5,
            latent_dim=32,
            num_layers=1,
            num_heads=2,
            dim_feedforward=64,
        )
        trainer = LogDLRTrainer(
            model=model,
            learning_rate=1e-3,
            alpha=0.1,
            beta=0.0,
            batch_size=8,
            epochs=2,
            device="cpu",
        )

        dummy_seqs = np.random.randn(20, 5, 16).astype(np.float32)
        res = trainer.train(source_sequences=dummy_seqs, checkpoint_dir=self.temp_dir)

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["epochs"], 2)
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "best_model.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "training_history.json")))

    def test_logdlr_trainer_cross_system(self):
        model = LogDLRModel(
            embedding_dim=16,
            window_size=5,
            latent_dim=32,
            num_layers=1,
            num_heads=2,
            dim_feedforward=64,
        )
        trainer = LogDLRTrainer(
            model=model,
            learning_rate=1e-3,
            alpha=0.1,
            beta=1.0,
            batch_size=8,
            epochs=3,
            device="cpu",
        )

        source_seqs = np.random.randn(20, 5, 16).astype(np.float32)
        target_seqs = np.random.randn(10, 5, 16).astype(np.float32)

        res = trainer.train(
            source_sequences=source_seqs,
            target_sequences=target_seqs,
            checkpoint_dir=self.temp_dir,
        )

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["epochs"], 3)
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "best_model.pt")))


if __name__ == "__main__":
    unittest.main()
