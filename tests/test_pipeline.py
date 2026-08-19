import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from src.pipeline.runner import PipelineRunner
from tests.test_embeddings import MockEmbedder


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.artifacts_dir = os.path.join(self.temp_dir, "artifacts")
        self.results_dir = os.path.join(self.temp_dir, "results")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("src.pipeline.runner.get_embedder")
    def test_pipeline_hdfs_stage1(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(
            base_output_dir=self.artifacts_dir, results_dir=self.results_dir
        )

        res1 = runner.run_stage1(dataset_id=1, parser_id=1, force=True)
        self.assertEqual(res1["status"], "SUCCESS")
        self.assertEqual(res1["dataset"], "hdfs")
        self.assertEqual(res1["parser"], "simple_system_independent")
        self.assertGreater(res1["valid_lines"], 0)
        self.assertTrue(os.path.exists(os.path.join(res1["target_dir"], "records.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(res1["target_dir"], "checkpoint.json")))

        # Second run: should reuse cached parsed records
        res2 = runner.run_stage1(dataset_id=1, parser_id=1, force=False)
        self.assertEqual(res2["status"], "SUCCESS")
        self.assertTrue(res2["metadata"]["experiment"]["checkpoint_reused"])

    @patch("src.pipeline.runner.get_embedder")
    def test_pipeline_openstack_stage1(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(
            base_output_dir=self.artifacts_dir, results_dir=self.results_dir
        )

        res = runner.run_stage1(dataset_id=2, parser_id=1, force=True)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["dataset"], "openstack")
        self.assertEqual(res["parser"], "simple_system_independent")
        self.assertGreater(res["valid_lines"], 0)
        self.assertTrue(os.path.exists(os.path.join(res["target_dir"], "records.jsonl")))

    @patch("src.pipeline.runner.get_embedder")
    def test_pipeline_resume_option(self, mock_get_embedder):
        mock_get_embedder.return_value = MockEmbedder(dim=16)

        runner = PipelineRunner(
            base_output_dir=self.artifacts_dir, results_dir=self.results_dir
        )

        runner.run_stage1(dataset_id=1, parser_id=1, force=True)

        res_resume = runner.run_stage1(dataset_id=1, parser_id=1, resume_stage=2, force=False)
        self.assertEqual(res_resume["status"], "SUCCESS")
        self.assertTrue(res_resume["metadata"]["experiment"]["checkpoint_reused"])


if __name__ == "__main__":
    unittest.main()
