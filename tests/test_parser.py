import unittest
from src.datasets.base import LogRecord
from src.parsers.base import ParsedRecord
from src.parsers.registry import PARSER_REGISTRY, get_parser
from src.parsers.simple_system_independent import SimpleSystemIndependentParser


class TestParser(unittest.TestCase):

    def test_parser_registry(self):
        self.assertIn(1, PARSER_REGISTRY)
        self.assertEqual(PARSER_REGISTRY[1]["name"], "simple_system_independent")

        parser_1 = get_parser(1)
        self.assertIsInstance(parser_1, SimpleSystemIndependentParser)

        with self.assertRaises(ValueError):
            get_parser(99)

    def test_simple_system_independent_parser(self):
        parser = SimpleSystemIndependentParser()
        self.assertEqual(parser.parser_name, "simple_system_independent")
        self.assertEqual(parser.parser_version, "1.0")

        # Test record with numbers, punctuation, mixed case, and IP addresses
        rec = LogRecord(
            record_id=42,
            dataset_name="hdfs",
            raw_line="081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating from /10.251.43.115:50010",
            content="PacketResponder 1 for block blk_38865049064139660 terminating from /10.251.43.115:50010",
            original_line_number=10,
            source_metadata={"component": "dfs.DataNode$PacketResponder"},
        )

        parsed = parser.parse(rec)

        self.assertIsInstance(parsed, ParsedRecord)
        self.assertEqual(parsed.record_id, 42)
        self.assertEqual(parsed.dataset, "hdfs")
        self.assertEqual(parsed.parser, "simple_system_independent")
        self.assertEqual(parsed.parser_version, "1.0")
        self.assertEqual(parsed.original_line_number, 10)
        self.assertEqual(parsed.raw_text, rec.raw_line)

        # Verify exact LogDLR rules: lowercase + non-alphabetic characters removed
        expected_text = "packetresponder for block blk terminating from"
        self.assertEqual(parsed.parsed_text, expected_text)

        # Explicit check: no over-processing tokens like <IP> or <NUM>
        self.assertNotIn("<IP>", parsed.parsed_text)
        self.assertNotIn("<NUM>", parsed.parsed_text)
        self.assertNotIn("<PID>", parsed.parsed_text)


if __name__ == "__main__":
    unittest.main()
