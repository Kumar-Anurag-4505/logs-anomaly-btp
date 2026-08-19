import os
import re
from typing import Any, Dict, List
from src.datasets.base import DatasetLoader, DatasetLoadResult, LogRecord


class OpenStackDatasetLoader(DatasetLoader):
    """
    Dataset loader for OpenStack log files (e.g. OpenStack_2k.log).
    Extracts log content field while preserving original line ordering and raw text.
    """

    @property
    def dataset_name(self) -> str:
        return "openstack"

    def load(self) -> DatasetLoadResult:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"OpenStack dataset file not found at: {self.data_path}")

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

                # OpenStack format typically starts with:
                # <LogFile> <Date> <Time> <Pid> <Level> <Component> [<ReqID>] <Content>
                # e.g., nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-...] 10.11.10.1 ...
                parts = raw_line.split(maxsplit=6)
                if len(parts) < 6:
                    skipped_lines += 1
                    skipped_records.append({
                        "original_line_number": line_idx,
                        "raw_line": raw_line,
                        "reason": "insufficient_tokens",
                    })
                    continue

                log_file = parts[0]
                date_str = parts[1]
                time_str = parts[2]
                pid = parts[3]
                level = parts[4]
                component = parts[5]

                # Extract request ID bracket if present e.g. [req-...]
                req_match = re.search(r"(\[req-[^\]]+\]|\[-\])", raw_line)
                req_id = req_match.group(1) if req_match else None

                if req_match:
                    # Content is everything after the request ID tag
                    tag_end_idx = req_match.end()
                    content = raw_line[tag_end_idx:].strip()
                elif len(parts) >= 7:
                    content = parts[6].strip()
                else:
                    content = ""

                source_metadata = {
                    "log_file": log_file,
                    "date": date_str,
                    "time": time_str,
                    "pid": pid,
                    "level": level,
                    "component": component,
                    "request_id": req_id,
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
