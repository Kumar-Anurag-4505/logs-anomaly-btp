import unittest
import numpy as np
from src.datasets.base import DatasetLoadResult, LogRecord
from src.utils.validation import ValidationManager


class TestValidation(unittest.TestCase):

    def test_validate_dataset_success(self):
        load_res = DatasetLoadResult(
            dataset_name="hdfs",
            data_path="data/HDFS/HDFS_2k.log",
            records=[
                LogRecord(record_id=1, dataset_name="hdfs", raw_line="l1", content="c1", original_line_number=1),
                LogRecord(record_id=2, dataset_name="hdfs", raw_line="l2", content="c2", original_line_number=2),
            ],
            total_input_lines=2,
            valid_lines_count=2,
            skipped_lines_count=0,
        )
        ValidationManager.validate_dataset(load_res)

    def test_validate_dataset_ordering_failure(self):
        load_res = DatasetLoadResult(
            dataset_name="hdfs",
            data_path="data/HDFS/HDFS_2k.log",
            records=[
                LogRecord(record_id=1, dataset_name="hdfs", raw_line="l1", content="c1", original_line_number=5),
                LogRecord(record_id=2, dataset_name="hdfs", raw_line="l2", content="c2", original_line_number=3),
            ],
            total_input_lines=2,
            valid_lines_count=2,
            skipped_lines_count=0,
        )
        with self.assertRaisesRegex(ValueError, "Line ordering corrupted"):
            ValidationManager.validate_dataset(load_res)

    def test_validate_embeddings_success(self):
        vecs = np.random.randn(10, 16).astype(np.float32)
        ValidationManager.validate_embeddings(vecs, expected_count=10)

    def test_validate_embeddings_nan_failure(self):
        vecs = np.random.randn(10, 16).astype(np.float32)
        vecs[3, 4] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            ValidationManager.validate_embeddings(vecs, expected_count=10)

    def test_validate_sequences_success(self):
        seqs = np.random.randn(15, 20, 16).astype(np.float32)
        ValidationManager.validate_sequences(seqs, expected_window_size=20, expected_dim=16)

    def test_validate_sequences_shape_failure(self):
        seqs = np.random.randn(15, 10, 16).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "window size mismatch"):
            ValidationManager.validate_sequences(seqs, expected_window_size=20, expected_dim=16)


if __name__ == "__main__":
    unittest.main()
