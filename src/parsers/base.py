from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from src.datasets.base import LogRecord


@dataclass
class ParsedRecord:
    """
    Represents a processed log record output by a parser.
    Preserves complete linkage to original record.
    """
    record_id: int
    raw_text: str
    parsed_text: str
    dataset: str
    parser: str
    parser_version: str
    original_line_number: int
    label: Optional[Union[str, int]] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "raw_text": self.raw_text,
            "parsed_text": self.parsed_text,
            "dataset": self.dataset,
            "parser": self.parser,
            "parser_version": self.parser_version,
            "original_line_number": self.original_line_number,
            "label": self.label,
            "source_metadata": self.source_metadata,
        }


class BaseParser(ABC):
    """
    Abstract Base Class for log parsers.
    Parsers are independent of embedding models (SBERT/LogLM).
    """

    @property
    @abstractmethod
    def parser_name(self) -> str:
        """Returns the canonical name of the parser."""
        pass

    @property
    @abstractmethod
    def parser_version(self) -> str:
        """Returns the semantic version string of the parser implementation."""
        pass

    @abstractmethod
    def parse(self, record: LogRecord) -> ParsedRecord:
        """Parses a single LogRecord into a ParsedRecord."""
        pass

    def parse_batch(self, records: List[LogRecord]) -> List[ParsedRecord]:
        """Parses a list of LogRecords sequentially."""
        return [self.parse(rec) for rec in records]
