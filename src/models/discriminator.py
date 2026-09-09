import torch
import torch.nn as nn
from src.models.grl import GradientReversalLayer


class DomainDiscriminator(nn.Module):
    """
    Domain Discriminator network with Gradient Reversal Layer for LogDLR.
    Classifies whether a latent representation Z originates from the source domain (0)
    or target domain (1).
    Structure: GRL -> Linear(latent_dim, hidden_dim) -> LeakyReLU -> Linear(hidden_dim, 2)
    """

    def __init__(
        self,
        latent_dim: int = 512,
        hidden_dim: int = 256,
        negative_slope: float = 0.2,
        lambda_val: float = 1.0,
    ):
        super().__init__()
        self.grl = GradientReversalLayer(lambda_val=lambda_val)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=negative_slope),
            nn.Linear(hidden_dim, 2),
        )

    def set_lambda(self, lambda_val: float) -> None:
        """Updates the gradient reversal multiplier."""
        self.grl.set_lambda(lambda_val)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            z: Latent representation tensor of shape [batch_size, latent_dim]
        Returns:
            Logits of shape [batch_size, 2]
        """
        reversed_z = self.grl(z)
        logits = self.net(reversed_z)
        return logits
