import platform
import sys
import time
from typing import Any, Dict


class MetadataTracker:
    """
    Collects execution, environment, dataset, and parser metadata for reproducibility.
    """

    def __init__(self):
        self.start_time = time.time()

    def collect(
        self,
        dataset_id: int,
        dataset_name: str,
        data_path: str,
        parser_id: int,
        parser_name: str,
        parser_version: str,
        total_input_lines: int,
        valid_lines_count: int,
        skipped_lines_count: int,
        skipped_records: list = None,
        extra_metadata: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        elapsed = round(time.time() - self.start_time, 4)

        metadata = {
            "experiment": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "elapsed_seconds": elapsed,
                "status": "SUCCESS",
            },
            "environment": {
                "python_version": sys.version,
                "platform": platform.platform(),
                "os": sys.platform,
            },
            "dataset": {
                "numeric_id": dataset_id,
                "name": dataset_name,
                "path": data_path,
                "total_input_lines": total_input_lines,
                "valid_lines": valid_lines_count,
                "skipped_lines": skipped_lines_count,
                "skipped_records_sample": (skipped_records or [])[:10],
            },
            "parser": {
                "numeric_id": parser_id,
                "name": parser_name,
                "version": parser_version,
            },
        }

        if extra_metadata:
            metadata["extra"] = extra_metadata

        return metadata
