import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src.pipeline.runner import PipelineRunner
from tests.test_embeddings import MockEmbedder


class TestStage2Pipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.artifacts_dir = os.path.join(self.temp_dir, "artifacts")
        self.results_dir = os.path.join(self.temp_dir, "results")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("src.pipeline.runner.get_embedder")
    def test_pipeline_stage2_hdfs(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(
            base_output_dir=self.artifacts_dir, results_dir=self.results_dir
        )

        res1 = runner.run_stage2(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            deduplicate=True,
            force=True,
        )

        self.assertEqual(res1["status"], "SUCCESS")
        self.assertEqual(res1["stage"], 4)
        self.assertEqual(res1["dataset"], "hdfs")
        self.assertEqual(res1["parser"], "simple_system_independent")

        target_dir = res1["target_dir"]
        self.assertTrue(os.path.exists(os.path.join(target_dir, "embeddings.npy")))
        self.assertTrue(os.path.exists(os.path.join(target_dir, "index_mapping.jsonl")))

        emb_matrix = np.load(os.path.join(target_dir, "embeddings.npy"))
        self.assertEqual(emb_matrix.ndim, 2)
        self.assertEqual(emb_matrix.shape[1], 16)

        res2 = runner.run_stage2(
            dataset_id=1,
            parser_id=1,
            embedding_id=1,
            resume_stage=3,
            force=False,
        )
        self.assertEqual(res2["status"], "SUCCESS")
        self.assertTrue(res2["metadata"]["experiment"]["checkpoint_reused"])


if __name__ == "__main__":
    unittest.main()
