"""Offline tests for swm/project_render.py (dual-camera composition + three-valued atom snapshot)."""
import importlib.util
import unittest

import numpy as np

from swm.project_render import compose_dual_frame, snapshot_atoms
from swm.state import SymbolicState


class ProjectRenderTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow only needed on the rendering host")
    def test_compose_dual_frame(self):
        img = compose_dual_frame(np.zeros((256, 256, 3), dtype=np.uint8),
                                 np.full((256, 256, 3), 128, dtype=np.uint8),
                                 ["demo | step 0004 | skill: open", "atoms T/U: 3/1 | held: []"], size=128)
        self.assertEqual(img.shape, (172, 256, 3))
        self.assertTrue((img[80, 160:250] == 128).all())

    def test_snapshot_atoms(self):
        obs = SymbolicState(frozenset({("on", "bowl", "table"), ("in_hand", "right", "cheese")}),
                            unknown=frozenset({("in", "cheese", "bowl")}))
        snap = snapshot_atoms(obs, [("in", "cheese", "bowl"), ("device_on", "stove")])
        self.assertEqual(snap["(on bowl table)"], "T")
        self.assertEqual(snap["(in cheese bowl)"], "U")
        self.assertEqual(snap["(device_on stove)"], "F")


if __name__ == "__main__":
    unittest.main()
