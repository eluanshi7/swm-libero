"""Unit tests for swm/run_watchdog.py (checkpoint counting + stall stack classification)."""
import json
import os
import tempfile
import unittest

from swm.run_watchdog import classify_stacks, read_unique_count


class RunWatchdogTest(unittest.TestCase):
    def test_read_unique_count_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "runs.jsonl")
            r = {"kind": "task", "task": "t1", "init": 10, "arm": "gated"}
            with open(p, "w") as f:
                f.write(json.dumps(r) + "\n" + json.dumps(r) + "\n")
                f.write(json.dumps(dict(r, init=11)) + "\n")
            self.assertEqual(read_unique_count(p), (2, 3))
        self.assertEqual(read_unique_count("/nonexistent/runs.jsonl"), (0, 0))

    def test_classify_stacks(self):
        dump = (
            "Thread 0x1:\n  File \"swm/sam3_server.py\", line 132 in segment\n  File \"_recv\"\n"
            "Thread 0x2:\n  File \"swm/repair.py\", line 761 in relaxations\n  File \"astar_plan\"\n"
        )
        b = classify_stacks(dump)
        self.assertEqual(b["waiting_on_sam3_socket"], 1)
        self.assertEqual(b["in_symbolic_planning"], 1)


if __name__ == "__main__":
    unittest.main()
