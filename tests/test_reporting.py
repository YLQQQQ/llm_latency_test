from __future__ import annotations

import sys
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_latency_profiler.reporting import build_default_result_path


class BuildDefaultResultPathTest(unittest.TestCase):
    def test_formats_beijing_timestamp_filename(self) -> None:
        fixed_now = datetime(2026, 5, 15, 9, 24, tzinfo=timezone(timedelta(hours=8)))

        path = build_default_result_path(now=fixed_now)

        self.assertEqual(path.as_posix(), "results/results_5_15_09_24.json")


if __name__ == "__main__":
    unittest.main()