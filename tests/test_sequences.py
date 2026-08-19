import unittest
import numpy as np
from src.parsers.base import ParsedRecord
from src.sequences.sliding_window import SlidingWindowSequenceBuilder


class TestSequences(unittest.TestCase):

    def test_sliding_window_builder_default(self):
        builder = SlidingWindowSequenceBuilder(window_size=20, stride=1)
        self.assertEqual(builder.name, "sliding_window")
        self.assertEqual(builder.window_size, 20)
        self.assertEqual(builder.stride, 1)

        # Generate dummy 2D embedding matrix [100, 16]
        embeddings = np.random.randn(100, 16).astype(np.float32)

        sequences, index_mapping, meta = builder.build_sequences(embeddings)

        # Expected shape: [100 - 20 + 1, 20, 16] = [81, 20, 16]
        self.assertEqual(sequences.shape, (81, 20, 16))
        self.assertEqual(sequences.dtype, np.float32)
        self.assertEqual(len(index_mapping), 81)
        self.assertEqual(meta["num_sequences"], 81)

        # Verify first and last window slices
        np.testing.assert_array_equal(sequences[0], embeddings[0:20])
        np.testing.assert_array_equal(sequences[80], embeddings[80:100])

    def test_sliding_window_builder_custom_stride(self):
        builder = SlidingWindowSequenceBuilder(window_size=20, stride=5)
        embeddings = np.random.randn(100, 16).astype(np.float32)

        sequences, index_mapping, meta = builder.build_sequences(embeddings)

        # Expected shape: floor((100 - 20)/5) + 1 = 17 sequences
        self.assertEqual(sequences.shape, (17, 20, 16))
        self.assertEqual(len(index_mapping), 17)
        self.assertEqual(index_mapping[1]["start_array_idx"], 5)
        self.assertEqual(index_mapping[1]["end_array_idx"], 24)

    def test_sliding_window_with_records(self):
        builder = SlidingWindowSequenceBuilder(window_size=5, stride=1)
        embeddings = np.random.randn(10, 8).astype(np.float32)

        records = [
            ParsedRecord(
                record_id=i,
                raw_text=f"raw {i}",
                parsed_text=f"parsed {i}",
                dataset="hdfs",
                parser="simple",
                parser_version="1.0",
                original_line_number=i * 2,
            )
            for i in range(1, 11)
        ]

        sequences, index_mapping, meta = builder.build_sequences(embeddings, records)

        self.assertEqual(sequences.shape, (6, 5, 8))
        self.assertEqual(index_mapping[0]["start_record_id"], 1)
        self.assertEqual(index_mapping[0]["end_record_id"], 5)
        self.assertEqual(index_mapping[0]["start_original_line_number"], 2)

    def test_sliding_window_invalid_inputs(self):
        with self.assertRaises(ValueError):
            SlidingWindowSequenceBuilder(window_size=0)

        with self.assertRaises(ValueError):
            SlidingWindowSequenceBuilder(window_size=10, stride=0)

        builder = SlidingWindowSequenceBuilder(window_size=20, stride=1)
        small_embeddings = np.random.randn(10, 16).astype(np.float32)

        with self.assertRaises(ValueError):
            builder.build_sequences(small_embeddings)


if __name__ == "__main__":
    unittest.main()
