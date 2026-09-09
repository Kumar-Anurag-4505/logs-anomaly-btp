from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogDLRLoss(nn.Module):
    """
    Computes losses for LogDLR training:
      - Reconstruction Error: L_RE = (1/n) * sum(||X_i - \hat{X}_i||_2^2)
      - Latent L2 Regularization / Energy Minimization: L_EM = (1/n) * sum(||Z_i||_2^2)
      - Autoencoder Objective: L_AE = L_RE + alpha * L_EM
      - Domain Cross-Entropy Loss: L_D
      - Total Joint Loss: L = L_AE + beta * L_D
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.domain_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        z: torch.Tensor,
        domain_logits: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes the total loss and individual loss components.
        Args:
            x: Ground truth input sequence [batch_size, w, d_e]
            x_hat: Reconstructed sequence [batch_size, w, d_e]
            z: Latent vector [batch_size, d_z]
            domain_logits: Domain classification logits [batch_size, 2]
            domain_labels: Domain target labels [batch_size] (0=source, 1=target)
        Returns:
            total_loss: Scalar loss tensor for backpropagation
            loss_dict: Dictionary containing detached float loss values
        """
        # Reconstruction MSE loss per sample sum over dimensions, then mean over batch
        # RE(X_i) = ||X_i - \hat{X}_i||_2^2
        diff = x - x_hat
        re_per_sample = torch.sum(diff ** 2, dim=[1, 2])
        l_re = torch.mean(re_per_sample)

        # Latent L2 regularization
        # LEM = (1/n) * sum(||Z_i||_2^2)
        z_norm_sq = torch.sum(z ** 2, dim=1)
        l_em = torch.mean(z_norm_sq)

        # Autoencoder loss
        l_ae = l_re + self.alpha * l_em

        loss_dict = {
            "loss_re": l_re.item(),
            "loss_em": l_em.item(),
            "loss_ae": l_ae.item(),
            "loss_domain": 0.0,
            "loss_total": l_ae.item(),
        }

        total_loss = l_ae

        # Domain classification loss (if cross-domain training is active)
        if domain_logits is not None and domain_labels is not None and self.beta > 0.0:
            l_d = self.domain_loss_fn(domain_logits, domain_labels)
            total_loss = total_loss + self.beta * l_d
            loss_dict["loss_domain"] = l_d.item()
            loss_dict["loss_total"] = total_loss.item()

        return total_loss, loss_dict
