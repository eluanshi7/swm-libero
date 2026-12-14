"""LIBERO-PRO task loading (docs/libero-pro-plan.md): goal translation and the init-file loader, no simulator."""
import io
import os
import pickle
import unittest
import zipfile

from swm import libero_pro as P


class GoalTranslation(unittest.TestCase):
    def test_bddl_goals(self):
        g = P.parse_goal("(:goal\n (And (On wine_bottle_1 akita_black_bowl_1) (Open wooden_cabinet_1_top_region)\n"
                         " (On plate_1 main_table_stove_front_region) (Turnoff flat_stove_1))\n )\n)")
        self.assertEqual(g, [("in", "wine", "bowl"), ("open", "top_drawer"), ("on", "plate", "stove_front"),
                             ("not", "device_on", "stove")])


class InitLoader(unittest.TestCase):
    def _zip(self, obj) -> str:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps(obj, protocol=4))
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "swm-test.pruned_init")
        open(path, "wb").write(buf.getvalue())
        return path

    def test_refuses_foreign_globals(self):
        with self.assertRaises(pickle.UnpicklingError):
            P.load_init(self._zip(unittest.TestCase))           # any class outside numpy's array rebuild

    def test_numpy_array(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy")
        a = P.load_init(self._zip(np.arange(6.0).reshape(2, 3)))
        self.assertEqual(a.shape, (2, 3))


@unittest.skipUnless(os.path.isdir(os.path.join(P.DATA, "bddl_files", "libero_goal_task")), "LIBERO-PRO data")
class Tasks(unittest.TestCase):
    def test_ten_per_kind(self):
        for k in P.KINDS:
            ts = P.tasks(k)
            self.assertEqual(len(ts), 10)
            self.assertTrue(all(t["goal"] for t in ts))


class Instructions(unittest.TestCase):
    def test_patterns(self):
        from swm.instruct import ground
        self.assertEqual(ground("Open the top layer of the drawer and put the bowl inside"), [("in", "bowl", "top_drawer")])
        self.assertEqual(ground("slide open the top drawer and place the bowl in it"), [("in", "bowl", "top_drawer")])
        self.assertEqual(ground("Put the bowl on the top of the drawer"), [("on", "bowl", "cabinet_top")])
        self.assertEqual(ground("place the cream cheese inside the bowl"), [("in", "cheese", "bowl")])
        self.assertEqual(ground("move the plate to the stove’s front"), [("on", "plate", "stove_front")])
        self.assertEqual(ground("Turn off the stove"), [("not", "device_on", "stove")])
        self.assertEqual(ground("open the cabinet’s middle drawer"), [("open", "middle_drawer")])
        self.assertEqual(ground("sing a song"), [])


if __name__ == "__main__":
    unittest.main()
