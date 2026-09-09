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

    def test_validate_model_output(self):
        x_hat = np.random.randn(10, 20, 16).astype(np.float32)
        ValidationManager.validate_model_output(x_hat, (10, 20, 16))

        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            ValidationManager.validate_model_output(x_hat, (10, 15, 16))

    def test_validate_evaluation_output(self):
        valid_eval = {
            "threshold": 0.5,
            "predicted_anomalies": 2,
            "reconstruction_errors": [0.1, 0.6],
            "predictions": [0, 1],
        }
        ValidationManager.validate_evaluation_output(valid_eval)

        invalid_eval = {"threshold": 0.5}
        with self.assertRaisesRegex(ValueError, "missing required key"):
            ValidationManager.validate_evaluation_output(invalid_eval)


if __name__ == "__main__":
    unittest.main()

