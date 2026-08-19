import os
import re
from typing import Any, Dict, List
from src.datasets.base import DatasetLoader, DatasetLoadResult, LogRecord


class HDFSDatasetLoader(DatasetLoader):
    """
    Dataset loader for HDFS log files (e.g. HDFS_2k.log).
    Extracts log content field while preserving original line ordering and raw text.
    """

    @property
    def dataset_name(self) -> str:
        return "hdfs"

    def load(self) -> DatasetLoadResult:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"HDFS dataset file not found at: {self.data_path}")

        records: List[LogRecord] = []
        skipped_records: List[Dict[str, Any]] = []

        total_lines = 0
        valid_lines = 0
        skipped_lines = 0
        record_id = 0

        with open(self.data_path, "r", encoding="utf-8", errors="replace") as f:
            for line_idx, line in enumerate(f, start=1):
                total_lines += 1
                raw_line = line.rstrip("\r\n")

                if not raw_line.strip():
                    skipped_lines += 1
                    skipped_records.append({
                        "original_line_number": line_idx,
                        "raw_line": raw_line,
                        "reason": "empty_line",
                    })
                    continue

                # HDFS format: <Date> <Time> <Pid> <Level> <Component>: <Content>
                # e.g., "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block..."
                parts = raw_line.split(maxsplit=5)
                if len(parts) < 5:
                    # Malformed line with insufficient tokens
                    skipped_lines += 1
                    skipped_records.append({
                        "original_line_number": line_idx,
                        "raw_line": raw_line,
                        "reason": "insufficient_tokens",
                    })
                    continue

                date_str, time_str, pid, level = parts[0], parts[1], parts[2], parts[3]
                component = parts[4]

                if len(parts) >= 6:
                    content = parts[5]
                else:
                    # Component had colon, but no content afterwards
                    content = ""

                # Extract block ID as source_metadata if present (e.g., blk_-12345678)
                blk_match = re.search(r"(blk_-?\d+)", raw_line)
                block_id = blk_match.group(1) if blk_match else None

                source_metadata = {
                    "date": date_str,
                    "time": time_str,
                    "pid": pid,
                    "level": level,
                    "component": component.rstrip(":"),
                    "block_id": block_id,
                }

                record_id += 1
                valid_lines += 1

                records.append(
                    LogRecord(
                        record_id=record_id,
                        dataset_name=self.dataset_name,
                        raw_line=raw_line,
                        content=content,
                        original_line_number=line_idx,
                        label=None,
                        source_metadata=source_metadata,
                    )
                )

        return DatasetLoadResult(
            dataset_name=self.dataset_name,
            data_path=self.data_path,
            records=records,
            total_input_lines=total_lines,
            valid_lines_count=valid_lines,
            skipped_lines_count=skipped_lines,
            skipped_records=skipped_records,
        )
