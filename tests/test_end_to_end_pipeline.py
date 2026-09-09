import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from src.pipeline.runner import PipelineRunner
from tests.test_embeddings import MockEmbedder


class TestEndToEndPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.results_dir = os.path.join(self.temp_dir, "results")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("src.pipeline.runner.get_embedder")
    def test_single_system_full_pipeline(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(output_dir=self.results_dir)
        res = runner.run_full_pipeline(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            window=5,
            stride=2,
            epochs=2,
            batch_size=8,
            num_layers=1,
            num_heads=2,
            latent_dim=32,
            dim_feedforward=64,
            force=True,
        )

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["stage"], 6)
        self.assertIn("training_results", res)
        self.assertIn("evaluation_results", res)
        self.assertTrue(os.path.exists(os.path.join(res["run_results_dir"], "raw_metadata.json")))

    @patch("src.pipeline.runner.get_embedder")
    def test_cross_system_full_pipeline(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(output_dir=self.results_dir)
        res = runner.run_full_pipeline(
            dataset_id=1,
            target_dataset=2,
            parser_id=1,
            embedding_id=1,
            window=5,
            stride=2,
            epochs=2,
            batch_size=8,
            num_layers=1,
            num_heads=2,
            latent_dim=32,
            dim_feedforward=64,
            force=True,
        )

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["stage"], 6)
        self.assertEqual(res["target_dataset"], "openstack")
        self.assertIn("training_results", res)
        self.assertIn("evaluation_results", res)


if __name__ == "__main__":
    unittest.main()
