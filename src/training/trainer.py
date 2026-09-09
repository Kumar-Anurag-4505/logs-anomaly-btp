import json
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from src.models.logdlr import LogDLRModel
from src.training.losses import LogDLRLoss

logger = logging.getLogger("log_pipeline")


class DomainSequenceDataset(Dataset):
    """
    Dataset wrapping sequence tensors with associated domain labels.
    Domain 0 = Source, Domain 1 = Target.
    """

    def __init__(self, sequences: torch.Tensor, domain_labels: torch.Tensor):
        self.sequences = sequences
        self.domain_labels = domain_labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.domain_labels[idx]


class LogDLRTrainer:
    """
    Trainer for LogDLR Autoencoder with Domain-Adversarial Adaptation.
    Handles single-system training (beta=0) and cross-system domain alignment (beta=1.0).
    """

    def __init__(
        self,
        model: LogDLRModel,
        learning_rate: float = 1e-4,
        alpha: float = 0.1,
        beta: float = 1.0,
        batch_size: int = 32,
        epochs: int = 50,
        device: str = "cpu",
        weight_decay: float = 1e-5,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.beta = beta
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = weight_decay

        self.loss_fn = LogDLRLoss(alpha=alpha, beta=beta)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, epochs),
            eta_min=1e-6,
        )

    def _compute_grl_lambda(self, epoch: int, total_epochs: int) -> float:
        """
        Calculates GRL lambda using the Ganin et al. sigmoid warmup:
        lambda = 2 / (1 + exp(-10 * p)) - 1, where p = epoch / total_epochs
        """
        p = float(epoch) / max(1.0, float(total_epochs))
        return float(2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)

    def create_dataloader(
        self,
        source_sequences: np.ndarray,
        target_sequences: Optional[np.ndarray] = None,
        shuffle: bool = True,
    ) -> DataLoader:
        """
        Builds a combined PyTorch DataLoader for source and optional target domain sequences.
        """
        source_tensor = torch.from_numpy(source_sequences).float()
        source_labels = torch.zeros(len(source_tensor), dtype=torch.long)

        if target_sequences is not None and len(target_sequences) > 0 and self.beta > 0.0:
            target_tensor = torch.from_numpy(target_sequences).float()
            target_labels = torch.ones(len(target_tensor), dtype=torch.long)

            all_seqs = torch.cat([source_tensor, target_tensor], dim=0)
            all_labels = torch.cat([source_labels, target_labels], dim=0)
        else:
            all_seqs = source_tensor
            all_labels = source_labels

        dataset = DomainSequenceDataset(all_seqs, all_labels)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def train(
        self,
        source_sequences: np.ndarray,
        target_sequences: Optional[np.ndarray] = None,
        val_source_sequences: Optional[np.ndarray] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes full training loop for LogDLR.
        """
        dataloader = self.create_dataloader(
            source_sequences=source_sequences,
            target_sequences=target_sequences,
            shuffle=True,
        )

        is_cross_system = target_sequences is not None and len(target_sequences) > 0 and self.beta > 0.0
        logger.info(
            f"[*] Starting LogDLR training: Epochs={self.epochs}, BatchSize={self.batch_size}, "
            f"LR={self.learning_rate}, CrossSystem={is_cross_system}, Device={self.device}"
        )

        history: List[Dict[str, Any]] = []
        best_loss = float("inf")
        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()
            self.model.train()

            # Dynamic GRL lambda adaptation
            grl_lambda = self._compute_grl_lambda(epoch, self.epochs) if is_cross_system else 0.0
            self.model.set_lambda(grl_lambda)

            running_total_loss = 0.0
            running_re_loss = 0.0
            running_em_loss = 0.0
            running_d_loss = 0.0
            total_batches = 0

            for batch_x, batch_domain in dataloader:
                batch_x = batch_x.to(self.device)
                batch_domain = batch_domain.to(self.device)

                self.optimizer.zero_grad()

                x_hat, z, domain_logits = self.model(
                    batch_x, return_domain_logits=is_cross_system
                )

                loss, loss_dict = self.loss_fn(
                    x=batch_x,
                    x_hat=x_hat,
                    z=z,
                    domain_logits=domain_logits if is_cross_system else None,
                    domain_labels=batch_domain if is_cross_system else None,
                )

                loss.backward()
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                running_total_loss += loss_dict["loss_total"]
                running_re_loss += loss_dict["loss_re"]
                running_em_loss += loss_dict["loss_em"]
                running_d_loss += loss_dict["loss_domain"]
                total_batches += 1

            self.scheduler.step()

            avg_total_loss = running_total_loss / max(1, total_batches)
            avg_re_loss = running_re_loss / max(1, total_batches)
            avg_em_loss = running_em_loss / max(1, total_batches)
            avg_d_loss = running_d_loss / max(1, total_batches)
            epoch_duration = round(time.time() - epoch_start, 2)

            epoch_record = {
                "epoch": epoch,
                "total_loss": round(avg_total_loss, 6),
                "reconstruction_loss": round(avg_re_loss, 6),
                "latent_regularization_loss": round(avg_em_loss, 6),
                "domain_loss": round(avg_d_loss, 6),
                "grl_lambda": round(grl_lambda, 4),
                "lr": round(self.optimizer.param_groups[0]["lr"], 8),
                "epoch_time_sec": epoch_duration,
            }
            history.append(epoch_record)

            if epoch % max(1, self.epochs // 10) == 0 or epoch == self.epochs or epoch == 1:
                logger.info(
                    f"Epoch [{epoch:03d}/{self.epochs:03d}] "
                    f"Loss: {avg_total_loss:.5f} (RE: {avg_re_loss:.5f}, EM: {avg_em_loss:.5f}, "
                    f"D: {avg_d_loss:.5f}, lambda: {grl_lambda:.3f}) [{epoch_duration}s]"
                )


            # Save best checkpoint
            if checkpoint_dir and avg_total_loss < best_loss:
                best_loss = avg_total_loss
                os.makedirs(checkpoint_dir, exist_ok=True)
                best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_loss": best_loss,
                        "config": {
                            "embedding_dim": self.model.autoencoder.encoder.embedding_dim,
                            "window_size": self.model.autoencoder.encoder.window_size,
                            "latent_dim": self.model.autoencoder.encoder.latent_dim,
                            "alpha": self.alpha,
                            "beta": self.beta,
                        },
                    },
                    best_model_path,
                )

        total_time = round(time.time() - start_time, 2)
        logger.info(f"[+] Training complete in {total_time}s. Best Loss: {best_loss:.5f}")

        if checkpoint_dir:
            # Save latest checkpoint and history JSON
            latest_model_path = os.path.join(checkpoint_dir, "latest_model.pt")
            torch.save(
                {
                    "epoch": self.epochs,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "final_loss": avg_total_loss,
                },
                latest_model_path,
            )
            history_path = os.path.join(checkpoint_dir, "training_history.json")
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        return {
            "status": "SUCCESS",
            "epochs": self.epochs,
            "best_loss": round(best_loss, 6),
            "final_loss": round(avg_total_loss, 6),
            "total_time_seconds": total_time,
            "history": history,
        }
