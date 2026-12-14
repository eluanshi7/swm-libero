"""Perception-noise experiment (swm/perception_exp.py): channel behaviour, U filtering, smoke."""
import unittest

from swm.perception_exp import ChannelModel, run_cell
from swm.state import SymbolicState


class PerceptionExp(unittest.TestCase):
    def test_confident_wrong_answer_exists(self):
        import random
        ch = ChannelModel(random.Random(0), normal_err=0.0, unsure=0.0, danger_err=0.2, common=0.0)
        answers = [ch.vlm(True) for _ in range(100)]
        self.assertTrue(any(a == "no" and p == 0.99 for a, p in answers))

    def test_smoke_clean_and_dual_margin(self):
        c = run_cell(0, "clean", episodes=3)
        d = run_cell(0, "dual_margin", episodes=3)
        self.assertEqual(c["wrong_patches"], 0)
        self.assertIn("u_rate", d)

    def test_u_atoms_recorded_in_unknown(self):
        import random
        from swm.perception_exp import NoisyPerceivedWorld
        from swm.prior_domain import PriorDomain
        from swm.repair import SCENARIOS
        objs, sample = SCENARIOS["F1_interlock"][1]()
        tr = PriorDomain("generic")
        w = NoisyPerceivedWorld(tr, objs, 0.1, 0, "dual_margin")
        init, _ = sample(random.Random(7))
        w.start_episode(init)
        obs = w._observe(w.true_state)
        self.assertIsInstance(obs.unknown, frozenset)


if __name__ == "__main__":
    unittest.main()
