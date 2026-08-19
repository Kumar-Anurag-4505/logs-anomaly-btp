import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.pipeline.runner import PipelineRunner
from tests.test_embeddings import MockEmbedder


class TestStage3Pipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.artifacts_dir = os.path.join(self.temp_dir, "artifacts")
        self.results_dir = os.path.join(self.temp_dir, "results")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("src.pipeline.runner.get_embedder")
    def test_full_pipeline_hdfs_stage4(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(
            base_output_dir=self.artifacts_dir, results_dir=self.results_dir
        )

        res = runner.run_full_pipeline(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            window=20,
            stride=1,
            force=True,
        )

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["stage"], 4)
        self.assertEqual(res["dataset"], "hdfs")
        self.assertEqual(res["parser"], "simple_system_independent")

        # Verify sequence shape: [398 - 20 + 1, 20, 16] = [379, 20, 16]
        self.assertEqual(res["sequence_shape"], [379, 20, 16])
        self.assertEqual(res["num_sequences"], 379)

        # Verify structured run directory output under results/
        run_results_dir = res["run_results_dir"]
        self.assertTrue(os.path.exists(run_results_dir))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "raw_metadata.json")))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "parsed", "records.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "embeddings", "embeddings.npy")))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "sequences", "sequences.npy")))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "metadata", "config.json")))

        # Check sequence binary file shape
        seq_array = np.load(os.path.join(run_results_dir, "sequences", "sequences.npy"))
        self.assertEqual(seq_array.shape, (379, 20, 16))

        # Test resume stage 3 caching
        res_cached = runner.run_full_pipeline(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            window=20,
            stride=1,
            resume_stage=3,
            force=False,
        )
        self.assertEqual(res_cached["status"], "SUCCESS")
        self.assertTrue(res_cached["metadata"]["experiment"]["checkpoint_reused"])


if __name__ == "__main__":
    unittest.main()
