import unittest
import torch
from src.models.autoencoder import PositionalEncoding, TransformerAutoencoder, TransformerDecoder, TransformerEncoder
from src.models.discriminator import DomainDiscriminator
from src.models.grl import GradientReversalFunction, GradientReversalLayer
from src.models.logdlr import LogDLRModel


class TestAutoencoder(unittest.TestCase):

    def test_positional_encoding_shape(self):
        pe = PositionalEncoding(d_model=32, max_len=50)
        x = torch.zeros(4, 20, 32)
        out = pe(x)
        self.assertEqual(out.shape, (4, 20, 32))

    def test_transformer_autoencoder_forward(self):
        batch_size = 4
        window_size = 10
        embedding_dim = 32
        latent_dim = 64
        num_layers = 2
        num_heads = 4

        model = TransformerAutoencoder(
            embedding_dim=embedding_dim,
            window_size=window_size,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=128,
        )

        x = torch.randn(batch_size, window_size, embedding_dim)
        x_hat, z = model(x)

        self.assertEqual(z.shape, (batch_size, latent_dim))
        self.assertEqual(x_hat.shape, (batch_size, window_size, embedding_dim))

    def test_gradient_reversal_layer(self):
        grl = GradientReversalLayer(lambda_val=2.0)
        x = torch.randn(3, 10, requires_grad=True)
        out = grl(x)

        self.assertTrue(torch.allclose(out, x))

        loss = out.sum()
        loss.backward()

        expected_grad = torch.full_like(x, -2.0)
        self.assertTrue(torch.allclose(x.grad, expected_grad))

    def test_domain_discriminator_forward(self):
        disc = DomainDiscriminator(latent_dim=64, hidden_dim=32, lambda_val=1.0)
        z = torch.randn(5, 64)
        logits = disc(z)
        self.assertEqual(logits.shape, (5, 2))

    def test_logdlr_model_forward(self):
        model = LogDLRModel(
            embedding_dim=32,
            window_size=10,
            latent_dim=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=128,
        )
        x = torch.randn(4, 10, 32)
        x_hat, z, domain_logits = model(x, return_domain_logits=True)

        self.assertEqual(x_hat.shape, (4, 10, 32))
        self.assertEqual(z.shape, (4, 64))
        self.assertEqual(domain_logits.shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
