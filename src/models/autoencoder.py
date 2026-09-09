import math
from typing import Tuple
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Standard 1D sinusoidal positional encoding for sequence steps.
    """

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # Shape: [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :].to(x.device)


class TransformerEncoder(nn.Module):
    """
    Transformer-based Encoder for LogDLR.
    Transforms input sequence X [batch_size, w, d_e] -> latent vector Z [batch_size, d_z].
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
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.latent_dim = latent_dim

        self.pos_encoder = PositionalEncoding(d_model=embedding_dim, max_len=window_size + 10)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )
        # Latent projection: w * d_e -> d_z
        self.proj_to_latent = nn.Linear(window_size * embedding_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input sequence tensor of shape [batch_size, window_size, embedding_dim]
        Returns:
            z: Latent representation vector of shape [batch_size, latent_dim]
        """
        # Add positional encoding
        out = self.pos_encoder(x)
        # Pass through Transformer encoder layers
        out = self.transformer_encoder(out)
        # Flatten sequence: [batch_size, window_size * embedding_dim]
        batch_size = out.size(0)
        flattened = out.reshape(batch_size, -1)
        # Linear bottleneck projection to latent space
        z = self.proj_to_latent(flattened)
        return z


class TransformerDecoder(nn.Module):
    """
    Transformer-based Decoder for LogDLR.
    Reconstructs sequence \hat{X} [batch_size, w, d_e] from latent vector Z [batch_size, d_z].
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
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.latent_dim = latent_dim

        # Latent expansion: d_z -> w * d_e
        self.proj_from_latent = nn.Linear(latent_dim, window_size * embedding_dim)
        self.pos_encoder = PositionalEncoding(d_model=embedding_dim, max_len=window_size + 10)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_decoder = nn.TransformerEncoder(
            encoder_layer=decoder_layer,
            num_layers=num_layers,
        )
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent vector of shape [batch_size, latent_dim]
        Returns:
            x_hat: Reconstructed sequence tensor of shape [batch_size, window_size, embedding_dim]
        """
        batch_size = z.size(0)
        # Project from latent space to flattened sequence
        expanded = self.proj_from_latent(z)
        # Reshape to [batch_size, window_size, embedding_dim]
        reshaped = expanded.reshape(batch_size, self.window_size, self.embedding_dim)
        # Add positional encoding
        out = self.pos_encoder(reshaped)
        # Pass through Transformer layers
        out = self.transformer_decoder(out)
        x_hat = self.output_proj(out)
        return x_hat


class TransformerAutoencoder(nn.Module):
    """
    End-to-end Transformer-based Autoencoder for LogDLR.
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
    ):
        super().__init__()
        self.encoder = TransformerEncoder(
            embedding_dim=embedding_dim,
            window_size=window_size,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.decoder = TransformerDecoder(
            embedding_dim=embedding_dim,
            window_size=window_size,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input sequence tensor of shape [batch_size, window_size, embedding_dim]
        Returns:
            x_hat: Reconstructed sequence [batch_size, window_size, embedding_dim]
            z: Latent representation [batch_size, latent_dim]
        """
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z
