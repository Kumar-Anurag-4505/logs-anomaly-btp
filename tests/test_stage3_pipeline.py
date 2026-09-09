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
        self.results_dir = os.path.join(self.temp_dir, "results")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("src.pipeline.runner.get_embedder")
    def test_full_pipeline_hdfs_stage4(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(output_dir=self.results_dir)

        res = runner.run_full_pipeline(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            window=20,
            stride=1,
            force=True,
            skip_training=True,
        )

        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["stage"], 4)
        self.assertEqual(res["dataset"], "hdfs")
        self.assertEqual(res["parser"], "simple_system_independent")

        self.assertEqual(res["sequence_shape"], [res["num_sequences"], 20, 16])
        self.assertGreater(res["num_sequences"], 0)


        run_results_dir = res["run_results_dir"]
        self.assertTrue(os.path.exists(run_results_dir))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "raw_metadata.json")))
        self.assertTrue(os.path.exists(os.path.join(run_results_dir, "metadata", "config.json")))

        res_cached = runner.run_full_pipeline(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            window=20,
            stride=1,
            resume_stage=3,
            force=False,
            skip_training=True,
        )

        self.assertEqual(res_cached["status"], "SUCCESS")
        self.assertTrue(res_cached["metadata"]["experiment"]["checkpoint_reused"])


if __name__ == "__main__":
    unittest.main()
