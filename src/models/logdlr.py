from typing import Optional, Tuple
import torch
import torch.nn as nn
from src.models.autoencoder import TransformerAutoencoder
from src.models.discriminator import DomainDiscriminator


class LogDLRModel(nn.Module):
    """
    LogDLR: Unsupervised Cross-System Log Anomaly Detection Model.
    Integrates:
      1. Transformer-based Autoencoder (Encoder + Decoder)
      2. Domain Discriminator with Gradient Reversal Layer (GRL)
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        window_size: int = 20,
        latent_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 16,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        discriminator_hidden_dim: int = 256,
        lambda_val: float = 1.0,
    ):
        super().__init__()
        self.autoencoder = TransformerAutoencoder(
            embedding_dim=embedding_dim,
            window_size=window_size,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.discriminator = DomainDiscriminator(
            latent_dim=latent_dim,
            hidden_dim=discriminator_hidden_dim,
            lambda_val=lambda_val,
        )

    def set_lambda(self, lambda_val: float) -> None:
        """Sets GRL lambda scaling factor."""
        self.discriminator.set_lambda(lambda_val)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes sequence tensor to latent vector Z."""
        return self.autoencoder.encode(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decodes latent vector Z to reconstructed sequence tensor."""
        return self.autoencoder.decode(z)

    def forward(
        self,
        x: torch.Tensor,
        return_domain_logits: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through LogDLR.
        Args:
            x: Input sequence tensor [batch_size, window_size, embedding_dim]
            return_domain_logits: Whether to compute domain logits via discriminator
        Returns:
            x_hat: Reconstructed sequence [batch_size, window_size, embedding_dim]
            z: Latent vector [batch_size, latent_dim]
            domain_logits: Domain classification logits [batch_size, 2] (or None)
        """
        x_hat, z = self.autoencoder(x)
        domain_logits = self.discriminator(z) if return_domain_logits else None
        return x_hat, z, domain_logits
