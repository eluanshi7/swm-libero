"""Three-way failure diagnosis and acceptance-rule replay (swm/gate3.py, DESIGN §8.2 A1)."""
import json
import tempfile
import unittest
from pathlib import Path

from swm.gate3 import (EDIT, ENTRY, NOISE, OPEN, SCOPE, Entry, Pool, binom_cdf, diagnose, fisher_greater,
                       load_bank, m_from_eps, observe, replay, rule_gated, rule_loft, rule_olam, summarize)

Q0 = 0.9


def pooled(entries):
    p = Pool()
    for e in entries:
        observe(p, e)
    return p


def gap(i):        # real missing precondition: fresh fails, sham fails, do(c) works
    return Entry("P:put", str(i), "P", same=[False] * 6, inplace=[False] * 3, funnel=[False], interv=[True, True])


def entry(i):      # arm outside the entry region: fresh fails, funnel and in-place work
    return Entry("E:pick", str(i), "E", same=[False] * 6, inplace=[True], funnel=[True])


def scope(i):      # layout out of scope: nothing works
    return Entry("S:x", str(i), "S", same=[False] * 6, inplace=[False] * 3, funnel=[False])


class Stats(unittest.TestCase):
    def test_binom_and_fisher(self):
        self.assertAlmostEqual(binom_cdf(0, 3, 0.9), 0.001)
        self.assertAlmostEqual(binom_cdf(3, 3, 0.9), 1.0)
        self.assertAlmostEqual(fisher_greater((4, 4), (0, 4)), 1 / 70)
        self.assertEqual(fisher_greater((0, 0), (1, 1)), 1.0)
        self.assertEqual(m_from_eps(0.2), 3)
        self.assertEqual(m_from_eps(0.1), 2)


class Diagnose(unittest.TestCase):
    def test_one_failure_is_noise(self):
        for mk in (gap, entry, scope):
            self.assertEqual(diagnose(pooled([mk(0)]), Q0), NOISE)

    def test_pooled_gap_becomes_edit(self):
        self.assertEqual(diagnose(pooled([gap(i) for i in range(4)]), Q0), EDIT)

    def test_gap_is_never_scope_while_do_c_works(self):
        # before do(c) significantly beats the sham the sham alone already looks systematic: wait, do not say scope
        d = [diagnose(pooled([gap(i) for i in range(k)]), Q0) for k in range(1, 4)]
        self.assertNotIn(SCOPE, d)
        self.assertEqual(d[1:], [OPEN, OPEN])

    def test_pooled_entry_region_is_not_an_edit(self):
        # do(c) proxy succeeds (the arm moved), but no better than the sham: not evidence for c
        d = [diagnose(pooled([entry(i) for i in range(k)]), Q0) for k in range(1, 8)]
        self.assertNotIn(EDIT, d)
        self.assertEqual(d[-1], ENTRY)

    def test_pooled_scope(self):
        d = [diagnose(pooled([scope(i) for i in range(k)]), Q0) for k in range(1, 6)]
        self.assertNotIn(EDIT, d)
        self.assertEqual(d[-1], SCOPE)

    def test_in_distribution_stays_noise(self):
        es = [Entry("N:put", str(i), "N", same=[i != 3] + [True] * 5, inplace=[True], funnel=[True])
              for i in range(10)]
        self.assertEqual(diagnose(pooled(es), Q0), NOISE)


class OtherRules(unittest.TestCase):
    def test_olam_edits_on_first_failure(self):
        self.assertEqual(rule_olam(entry(0)), EDIT)

    def test_loft_needs_n_min(self):
        e = Entry("N:x", "0", "N", same=[False])
        self.assertEqual(rule_loft([e]), OPEN)
        self.assertEqual(rule_loft([entry(0)]), EDIT)

    def test_current_gate_confound(self):
        # in-place retries fail m times, the arm-moving "intervention" works, replication from the bad pose fails
        e = Entry("E:pick", "0", "E", same=[False] * 6, inplace=[False, True], funnel=[True])
        self.assertEqual(rule_gated(e, 2), EDIT)
        self.assertEqual(rule_gated(entry(0), 2), NOISE)          # in-place retry succeeded
        self.assertEqual(rule_gated(gap(0), 2), EDIT)
        self.assertEqual(rule_gated(scope(0), 2), SCOPE)


class Replay(unittest.TestCase):
    def test_replay_and_summary(self):
        es = [gap(i) for i in range(5)] + [entry(i) for i in range(5)] + [scope(i) for i in range(5)]
        rec = replay(es, Q0, 2, perms=5)
        s = summarize(rec)
        self.assertEqual(s["olam"]["E"]["edit"], 1.0)
        self.assertEqual(s["gate3"]["E"]["edit"], 0.0)
        self.assertEqual(s["gate3"]["S"]["edit"], 0.0)
        self.assertGreater(s["gate3"]["P"]["edit"], 0.0)
        self.assertEqual(s["gate3"]["P"]["n"], 5)

    def test_load_bank(self):
        with tempfile.TemporaryDirectory() as d:
            ok, bad = {"ok": True}, {"ok": False}
            Path(d, "a2bank__P.jsonl").write_text(json.dumps(
                {"case": "P", "episode": 0, "skill": "put_in_open_drawer", "same": [bad, bad], "inplace": [bad],
                 "funnel": [bad], "interv": [ok, {"ok": False, "open_ok": False}]}) + "\n")
            Path(d, "d2__swap_inplace.jsonl").write_text(json.dumps(
                {"task": "t", "state": 0, "same": [bad], "inplace": [bad, ok], "funnel": [bad]}) + "\n")
            Path(d, "d2__swap.jsonl").write_text(json.dumps({"task": "t", "state": 0, "same": [ok, bad]}) + "\n")
            es = load_bank(d, d)
            self.assertEqual([e.truth for e in es], ["P", "S"])
            self.assertEqual(es[0].interv, [True])          # do(c) itself failed: not a test of c
            self.assertEqual(es[1].same, [False, True, False])
            self.assertEqual(es[1].inplace, [False, True])


if __name__ == "__main__":
    unittest.main()
