import re
from src.datasets.base import LogRecord
from src.parsers.base import BaseParser, ParsedRecord


class SimpleSystemIndependentParser(BaseParser):
    """
    LogDLR-style System-Independent Preprocessor.
    Steps:
    1. Takes content/message field of raw log entry.
    2. Converts content to lowercase.
    3. Removes non-alphabetic characters (replaces non-a-z characters with spaces).
    4. Normalizes whitespace.

    Does NOT perform system-specific template extraction (Drain/Spell) or IP/PID/NUM tagging.
    """

    @property
    def parser_name(self) -> str:
        return "simple_system_independent"

    @property
    def parser_version(self) -> str:
        return "1.0"

    def parse(self, record: LogRecord) -> ParsedRecord:
        # Step 1: Extract content field
        text = record.content if record.content else record.raw_line

        # Step 2: Convert to lowercase
        text_lower = text.lower()

        # Step 3: Remove non-alphabetic characters
        text_alpha = re.sub(r"[^a-z]+", " ", text_lower)

        # Step 4: Normalize spaces
        parsed_text = " ".join(text_alpha.split())

        return ParsedRecord(
            record_id=record.record_id,
            raw_text=record.raw_line,
            parsed_text=parsed_text,
            dataset=record.dataset_name,
            parser=self.parser_name,
            parser_version=self.parser_version,
            original_line_number=record.original_line_number,
            label=record.label,
            source_metadata=record.source_metadata,
        )
