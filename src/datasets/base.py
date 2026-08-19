from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class LogRecord:
    """
    Represents a single raw log entry loaded from a dataset source.
    Retains full provenance and original text.
    """
    record_id: int
    dataset_name: str
    raw_line: str
    content: str
    original_line_number: int
    label: Optional[Union[str, int]] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "dataset_name": self.dataset_name,
            "raw_line": self.raw_line,
            "content": self.content,
            "original_line_number": self.original_line_number,
            "label": self.label,
            "source_metadata": self.source_metadata,
        }


@dataclass
class DatasetLoadResult:
    """
    Summary and records produced by loading a dataset.
    Reports line processing statistics cleanly.
    """
    dataset_name: str
    data_path: str
    records: List[LogRecord]
    total_input_lines: int
    valid_lines_count: int
    skipped_lines_count: int
    skipped_records: List[Dict[str, Any]] = field(default_factory=list)


class DatasetLoader(ABC):
    """
    Abstract Base Class for dataset loaders.
    Future dataset loaders should implement this interface.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Returns the canonical descriptive name of the dataset."""
        pass

    @abstractmethod
    def load(self) -> DatasetLoadResult:
        """Loads and returns parsed LogRecords alongside processing metrics."""
        pass
