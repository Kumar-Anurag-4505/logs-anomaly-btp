import os
import unittest
from src.datasets.base import DatasetLoadResult, LogRecord
from src.datasets.hdfs import HDFSDatasetLoader
from src.datasets.openstack import OpenStackDatasetLoader
from src.datasets.registry import DATASET_REGISTRY, get_dataset_loader


class TestDatasets(unittest.TestCase):

    def test_dataset_registry(self):
        self.assertIn(1, DATASET_REGISTRY)
        self.assertIn(2, DATASET_REGISTRY)
        self.assertEqual(DATASET_REGISTRY[1]["name"], "hdfs")
        self.assertEqual(DATASET_REGISTRY[2]["name"], "openstack")

        loader_1 = get_dataset_loader(1)
        self.assertIsInstance(loader_1, HDFSDatasetLoader)

        loader_2 = get_dataset_loader(2)
        self.assertIsInstance(loader_2, OpenStackDatasetLoader)

        with self.assertRaises(ValueError):
            get_dataset_loader(99)

    def test_hdfs_loader(self):
        hdfs_path = "data/HDFS/HDFS_2k.log"
        self.assertTrue(os.path.exists(hdfs_path), f"Dataset file missing: {hdfs_path}")

        loader = HDFSDatasetLoader(data_path=hdfs_path)
        result = loader.load()

        self.assertIsInstance(result, DatasetLoadResult)
        self.assertEqual(result.dataset_name, "hdfs")
        self.assertEqual(result.total_input_lines, result.valid_lines_count + result.skipped_lines_count)
        self.assertEqual(len(result.records), result.valid_lines_count)
        self.assertGreater(len(result.records), 0)

        first_record = result.records[0]
        self.assertIsInstance(first_record, LogRecord)
        self.assertEqual(first_record.record_id, 1)
        self.assertEqual(first_record.original_line_number, 1)
        self.assertEqual(first_record.dataset_name, "hdfs")
        self.assertIsNotNone(first_record.raw_line)
        self.assertIsNotNone(first_record.content)
        self.assertIn("component", first_record.source_metadata)

    def test_openstack_loader(self):
        openstack_path = "data/OpenStack/OpenStack_2k.log"
        self.assertTrue(os.path.exists(openstack_path), f"Dataset file missing: {openstack_path}")

        loader = OpenStackDatasetLoader(data_path=openstack_path)
        result = loader.load()

        self.assertIsInstance(result, DatasetLoadResult)
        self.assertEqual(result.dataset_name, "openstack")
        self.assertEqual(result.total_input_lines, result.valid_lines_count + result.skipped_lines_count)
        self.assertEqual(len(result.records), result.valid_lines_count)
        self.assertGreater(len(result.records), 0)

        first_record = result.records[0]
        self.assertIsInstance(first_record, LogRecord)
        self.assertEqual(first_record.record_id, 1)
        self.assertEqual(first_record.dataset_name, "openstack")
        self.assertIsNotNone(first_record.raw_line)
        self.assertIsNotNone(first_record.content)
        self.assertIn("log_file", first_record.source_metadata)


if __name__ == "__main__":
    unittest.main()
