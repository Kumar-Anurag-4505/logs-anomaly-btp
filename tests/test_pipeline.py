import os
import shutil
import tempfile
import unittest
from src.pipeline.runner import PipelineRunner


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.artifacts_dir = os.path.join(self.temp_dir, "artifacts")

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pipeline_hdfs_stage1(self):
        runner = PipelineRunner(base_output_dir=self.artifacts_dir)

        # First run: fresh computation
        res1 = runner.run_stage1(dataset_id=1, parser_id=1, force=True)
        self.assertEqual(res1["status"], "SUCCESS")
        self.assertEqual(res1["dataset"], "hdfs")
        self.assertEqual(res1["parser"], "simple_system_independent")
        self.assertGreater(res1["valid_lines"], 0)
        self.assertTrue(os.path.exists(os.path.join(res1["target_dir"], "records.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(res1["target_dir"], "metadata.json")))
        self.assertTrue(os.path.exists(os.path.join(res1["target_dir"], "checkpoint.json")))

        # Second run: should use cache
        res2 = runner.run_stage1(dataset_id=1, parser_id=1, force=False)
        self.assertEqual(res2["status"], "CACHED")
        self.assertEqual(res2["config_hash"], res1["config_hash"])
        self.assertEqual(res2["num_parsed_records"], res1["num_parsed_records"])

    def test_pipeline_openstack_stage1(self):
        runner = PipelineRunner(base_output_dir=self.artifacts_dir)

        res = runner.run_stage1(dataset_id=2, parser_id=1, force=True)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["dataset"], "openstack")
        self.assertEqual(res["parser"], "simple_system_independent")
        self.assertGreater(res["valid_lines"], 0)
        self.assertTrue(os.path.exists(os.path.join(res["target_dir"], "records.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(res["target_dir"], "metadata.json")))

    def test_pipeline_resume_option(self):
        runner = PipelineRunner(base_output_dir=self.artifacts_dir)

        # Initial compute
        runner.run_stage1(dataset_id=1, parser_id=1, force=True)

        # Resume from stage 1
        res_resume = runner.run_stage1(dataset_id=1, parser_id=1, resume_stage=1, force=False)
        self.assertEqual(res_resume["status"], "CACHED")
        self.assertEqual(res_resume["stage"], 1)


if __name__ == "__main__":
    unittest.main()
