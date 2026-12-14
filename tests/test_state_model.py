"""State model (DESIGN §17, docs/state-model.md v2; swm/state_model.py).

Pure parts (three-valued logic, names, stable resting faces, goal compilation) need numpy + scipy; the scene parts need
LIBERO (.venv-libero):
    MUJOCO_GL=disable .venv-libero/bin/python -m unittest tests.test_state_model
"""
import importlib.util
import math
import os
import unittest

os.environ.setdefault("MUJOCO_GL", "disable")
HAS_NP = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("scipy") is not None
HAS_LIBERO = HAS_NP and importlib.util.find_spec("libero") is not None and importlib.util.find_spec("robosuite") is not None


@unittest.skipUnless(HAS_NP, "numpy / scipy")
class Pure(unittest.TestCase):
    def setUp(self):
        from swm import state_model as S
        self.S = S

    def test_three_valued(self):
        S = self.S
        self.assertEqual(S.tri(0.02, 0.01), S.T)
        self.assertEqual(S.tri(-0.02, 0.01), S.F)
        self.assertEqual(S.tri(0.005, 0.01), S.U)
        self.assertEqual(S.tri(None, 0.01), S.U)
        self.assertEqual(S.t_and(S.T, S.U), S.U)
        self.assertEqual(S.t_and(S.T, S.U, S.F), S.F)
        self.assertEqual(S.t_or(S.F, S.U), S.U)
        self.assertEqual(S.t_not(S.U), S.U)

    def test_canonical_names(self):
        c = self.S.canonical
        self.assertEqual(c("yellow_cabinet_1_top_region"), "wooden_cabinet_1_top_region")
        self.assertEqual(c("white_bottle_1_main"), "wine_bottle_1_main")
        self.assertEqual(c("wine_rack_1_top_region"), "wine_rack_1_top_region")
        self.assertEqual(c("bigger_akita_black_bowl_1_main"), "akita_black_bowl_1_main")
        self.assertEqual(c("main_table_stove_front_region"), "main_table_stove_front_region")
        self.assertEqual(c("robot0_link1"), "robot0_link1")

    def _cyl(self, r, z0, z1, n=48):
        import numpy as np
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
        return np.concatenate([ring + [0, 0, z0], ring + [0, 0, z1]])

    def labels(self, pts, com):
        return [c["label"] for c in self.S.stable_pose_classes(pts, com)]

    def test_stable_faces_box(self):
        import numpy as np
        box = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * [0.04, 0.03, 0.015]
        self.assertEqual(self.labels(box, np.zeros(3)), ["upright", "side", "inverted"])

    def test_stable_faces_plate_has_no_edge_pose(self):
        import numpy as np
        disc = self._cyl(0.1, -0.007, 0.007)            # a plate on its rim is not a stable pose
        self.assertEqual(self.labels(disc, np.zeros(3)), ["upright", "inverted"])

    def test_stable_faces_bottle_cannot_stand_on_its_neck(self):
        import numpy as np
        body = self._cyl(0.035, 0.0, 0.18)
        neck = self._cyl(0.012, 0.18, 0.30)
        self.assertEqual(self.labels(np.concatenate([body, neck]), np.array([0, 0, 0.10])), ["upright", "side"])

    def test_rot_angle(self):
        import numpy as np
        a = math.radians(30)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        self.assertAlmostEqual(self.S.rot_angle(np.eye(3), Rz), a, places=6)

    def test_compile_goal(self):
        g = self.S.compile_goal([("on", "plate", "stove_front"), ("closed", "top_drawer"), ("not", "device_on", "stove"),
                                 ("in", "cheese", "bowl"), ("on", "wine", "rack"), ("on", "bowl", "plate")])
        self.assertEqual(g, [("at", "plate", "stove_front"), ("closed_strict", "top_drawer"),
                             ("device_off_strict", "stove"), ("in", "cheese", "bowl"), ("centered", "cheese", "bowl"),
                             ("at", "wine", "rack_region"), ("on", "wine", "rack"), ("on", "bowl", "plate"),
                             ("centered", "bowl", "plate")])

    def test_registry_kinds(self):
        S = self.S
        for name in ("on", "in", "in_hand", "pose", "open", "closed", "device_on", "device_off", "at", "anomaly"):
            self.assertEqual(S.PRED_KIND[name], "state", name)
        self.assertEqual(S.PRED_KIND["leaning"], "derived")
        self.assertEqual(S.PRED_KIND["open_enough"], "contract")
        with self.assertRaises(ValueError):
            S.register(S.Predicate("on", ("item", "support"), "state", "dup", lambda P, sc, a: (S.U, None, 0.0)))

    # every instance / region name in LIBERO's libero_goal and LIBERO-PRO's four goal perturbation BDDLs (26 names);
    # bowl_drainer_1 is only a region target in the swap BDDLs, never an object, so its mapping is never used
    BDDL_NAMES = {
        "akita_black_bowl_1": "akita_black_bowl_1", "bigger_akita_black_bowl_1": "akita_black_bowl_1",
        "bowl_drainer_1": "akita_black_bowl_1", "brown_rack_1": "wine_rack_1",
        "brown_rack_1_top_region": "wine_rack_1_top_region", "cream_cheese_1": "cream_cheese_1",
        "flat_stove_1": "flat_stove_1", "flat_stove_1_cook_region": "flat_stove_1_cook_region", "plate_1": "plate_1",
        "red_cream_cheese_1": "cream_cheese_1", "white_bottle_1": "wine_bottle_1", "wine_bottle_1": "wine_bottle_1",
        "wine_rack_1": "wine_rack_1", "wine_rack_1_top_region": "wine_rack_1_top_region",
        "wooden_cabinet_1": "wooden_cabinet_1", "wooden_cabinet_1_bottom_region": "wooden_cabinet_1_bottom_region",
        "wooden_cabinet_1_middle_region": "wooden_cabinet_1_middle_region",
        "wooden_cabinet_1_top_region": "wooden_cabinet_1_top_region",
        "wooden_cabinet_1_top_side": "wooden_cabinet_1_top_side", "yellow_cabinet_1": "wooden_cabinet_1",
        "yellow_cabinet_1_middle_region": "wooden_cabinet_1_middle_region",
        "yellow_cabinet_1_top_region": "wooden_cabinet_1_top_region",
        "yellow_cabinet_1_top_side": "wooden_cabinet_1_top_side", "yellow_plate_1": "plate_1",
        "yellow_stove_1": "flat_stove_1", "yellow_stove_1_cook_region": "flat_stove_1_cook_region"}

    def test_canonical_names(self):
        for name, canon in self.BDDL_NAMES.items():
            self.assertEqual(self.S.canonical(name), canon, name)
        self.assertEqual(self.S.canonical("main_table"), "main_table")

    def test_canonical_agrees_with_the_scene(self):
        """state_model.canonical and libero_scene.canonical (line/geom) must name every BDDL instance alike."""
        from swm import libero_scene
        if not hasattr(libero_scene, "canonical"):
            self.skipTest("libero_scene.canonical arrives with line/geom")
        for name in list(self.BDDL_NAMES) + ["main_table", "main_table_plate_region"]:
            self.assertEqual(self.S.canonical(name), libero_scene.canonical(name), name)


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class InScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from libero.libero import get_libero_path

        from swm import state_model as S
        from swm.libero_world import LiberoWorld
        cls.S = S
        cls.w = LiberoWorld(bddl_path=os.path.join(get_libero_path("bddl_files"), "libero_goal",
                                                   "push_the_plate_to_the_front_of_the_stove.bddl"),
                            seed=0, layout=False, pro=True)
        cls.sc = S.Scene.from_env(cls.w.env)
        cls.q0 = cls.sc.d.qpos.copy()

    def setUp(self):
        self.sc.d.qpos[:] = self.q0
        self.sc.d.qvel[:] = 0.0
        self.sc.d.qacc_warmstart[:] = 0.0
        self.sc.mj.mj_forward(self.sc.m, self.sc.d)
        import numpy as np
        self.rng = np.random.default_rng(1)

    def V(self, atom):
        return self.S.value(self.S.extract(self.sc), self.sc, atom)

    def test_binding(self):
        sc = self.sc
        self.assertEqual(sc.items, ("bowl", "plate", "cheese", "wine"))
        self.assertEqual(set(sc.jq), {"top_drawer", "middle_drawer", "bottom_drawer", "knob"})
        self.assertTrue({"stove_front", "stove_cook", "cabinet_top_side", "rack_region"} <= set(sc.site))
        self.assertGreaterEqual(sc.eef_site, 0)
        self.assertEqual([c["label"] for c in sc.pose_classes("plate")], ["upright", "inverted"])
        self.assertEqual([c["label"] for c in sc.pose_classes("wine")], ["upright", "side"])

    def test_reset_state(self):
        S, sc = self.S, self.sc
        P = S.extract(sc)
        self.assertTrue(S.settled(P, sc))
        for x in sc.items:
            self.assertIsNone(P.items[x].anomaly)
            self.assertEqual(S.value(P, sc, ("on", x, "table")), S.T, x)
            self.assertEqual(S.value(P, sc, ("pose", x, "upright")), S.T, x)
            self.assertEqual(S.value(P, sc, ("in_hand", "right", x)), S.F, x)
        for d in ("top_drawer", "middle_drawer", "bottom_drawer"):
            self.assertEqual(S.value(P, sc, ("closed", d)), S.T)         # a reset drawer (q = 0.000) is closed
            self.assertEqual(S.value(P, sc, ("closed_strict", d)), S.U)  # ... but not by LIBERO's strict q > 0
        self.assertEqual(S.value(P, sc, ("device_off", "stove")), S.T)
        out = S.evaluate(P, sc, S.vocabulary(sc))
        self.assertTrue(all(v in (True, False, None) for v, _, _ in out.values()))

    def test_open_enough_needs_open_and_fits(self):
        S, sc = self.S, self.sc
        try:
            self.assertTrue(S.set_atom(sc, ("open", "top_drawer")))
            self.assertEqual(self.V(("open_enough", "top_drawer", "bowl")), S.U)       # fit unknown
            sc.fits[("bowl", "top_drawer")] = True
            self.assertEqual(self.V(("open_enough", "top_drawer", "bowl")), S.T)
            sc.fits[("bowl", "top_drawer")] = False
            self.assertEqual(self.V(("open_enough", "top_drawer", "bowl")), S.F)
            sc.fits[("bowl", "top_drawer")] = True
            self.assertTrue(S.set_atom(sc, ("closed", "top_drawer")))
            self.assertEqual(self.V(("open_enough", "top_drawer", "bowl")), S.F)
        finally:
            sc.fits.clear()

    def test_joint_setters(self):
        S, sc = self.S, self.sc
        for atom in (("open", "top_drawer"), ("closed", "top_drawer"), ("closed_strict", "middle_drawer"),
                     ("device_on", "stove"), ("device_off_strict", "stove")):
            self.assertTrue(S.set_atom(sc, atom), atom)
            self.assertEqual(self.V(atom), S.T, atom)
        self.assertTrue(S.set_atom(sc, ("open", "top_drawer"), want=False))
        self.assertEqual(self.V(("open", "top_drawer")), S.F)

    def test_place_setters(self):
        S, sc = self.S, self.sc
        for atom in (("on", "bowl", "plate"), ("in", "cheese", "bowl"), ("on", "cheese", "floor"),
                     ("on", "bowl", "cabinet_top"), ("on", "wine", "rack")):
            self.setUp()
            self.assertTrue(S.set_atom(sc, atom, rng=self.rng), atom)
            self.assertEqual(self.V(atom), S.T, atom)

    def test_in_drawer(self):
        """An item put into an open drawer is in it by our definition and by LIBERO's In (its height in the box is
        set by the drawer's bottom, so the vertical margin gets the narrow band)."""
        S, sc, w = self.S, self.sc, self.w
        for x, inst in (("bowl", "akita_black_bowl_1"), ("cheese", "cream_cheese_1")):
            self.setUp()
            self.assertTrue(S.set_atom(sc, ("open", "top_drawer")))
            self.assertTrue(S.set_atom(sc, ("in", x, "top_drawer"), rng=self.rng), x)
            self.assertEqual(self.V(("in", x, "top_drawer")), S.T, x)
            self.assertTrue(w._p("in", inst, "wooden_cabinet_1_top_region"), x)

    def test_inside_through_a_bowl(self):
        """Cheese in a bowl that sits in the drawer: not directly in the drawer, but inside it (and LIBERO's In)."""
        S, sc, w = self.S, self.sc, self.w
        self.assertTrue(S.set_atom(sc, ("open", "top_drawer")))
        self.assertTrue(S.set_atom(sc, ("in", "bowl", "top_drawer"), rng=self.rng))
        self.assertTrue(S.set_atom(sc, ("in", "cheese", "bowl"), rng=self.rng))
        P = S.extract(sc)
        self.assertEqual(S.value(P, sc, ("in", "cheese", "top_drawer")), S.F)
        self.assertEqual(S.value(P, sc, ("inside", "cheese", "top_drawer")), S.T)
        self.assertEqual(S.old_vocabulary_value(P, sc, ("in", "cheese", "top_drawer")), S.T)
        self.assertTrue(w._p("in", "cream_cheese_1", "wooden_cabinet_1_top_region"))
        self.assertEqual(S.value(P, sc, ("inside", "plate", "top_drawer")), S.F)

    def test_bridging_two_supports(self):
        """A bottle lying on the table with its neck on the stove (B-runs / VLM task 2: 0.61 / 0.39): neither support
        is the decided main one, every other support is still false (on's band 0.5, user 2026-12-06)."""
        S, sc = self.S, self.sc
        P = S.extract(sc)
        for shares, want in (({"table": 0.61, "stove": 0.39}, (S.U, S.U, S.F)),
                             ({"table": 0.8, "stove": 0.2}, (S.T, S.F, S.F)),
                             ({"table": 1.0}, (S.T, S.F, S.F))):
            P.cache.clear()
            P.items["wine"].share = dict(shares)              # upward force per part / (m g)
            got = tuple(S.value(P, sc, ("on", "wine", s)) for s in ("table", "stove", "plate"))
            self.assertEqual(got, want, shares)

    def test_in_keeps_its_own_band(self):
        """B5: a bottle in the bowl with its tail on the table (0.72 / 0.28) is in the bowl, though the bowl is not its
        decided main support for on (band 0.5)."""
        S, sc = self.S, self.sc
        P = S.extract(sc)
        P.cache.clear()
        P.items["wine"].share = {"bowl": 0.72, "table": 0.28}
        P.items["wine"].margins["bowl_xy"] = 0.0                    # centre at the bowl's axis
        self.assertEqual(S.value(P, sc, ("on", "wine", "bowl")), S.U)
        self.assertEqual(S.value(P, sc, ("in", "wine", "bowl")), S.T)
        P.cache.clear()
        P.items["wine"].share = {"bowl": 0.52, "table": 0.48}
        self.assertEqual(S.value(P, sc, ("in", "wine", "bowl")), S.U)

    def test_pose_setter(self):
        S, sc = self.S, self.sc
        self.assertTrue(S.set_atom(sc, ("pose", "wine", "side"), rng=self.rng))
        P = S.extract(sc)
        self.assertEqual(S.value(P, sc, ("pose", "wine", "side")), S.T)
        self.assertEqual(S.value(P, sc, ("on", "wine", "table")), S.T)            # lying on the table is still on it

    def test_goal_soundness(self):
        """A compiled goal judged T implies LIBERO's own checker is true (docs/state-model.md §4.4)."""
        S, sc, w = self.S, self.sc, self.w
        self.assertTrue(S.set_atom(sc, ("at", "plate", "stove_front"), rng=self.rng))
        P = S.extract(sc)
        self.assertEqual(S.goal_value(P, sc, S.compile_goal([("on", "plate", "stove_front")])), S.T)
        self.assertTrue(w._p("on", "plate_1", "main_table_stove_front_region"))
        self.assertTrue(S.set_atom(sc, ("closed_strict", "top_drawer")))
        self.assertEqual(self.V(("closed_strict", "top_drawer")), S.T)
        self.assertTrue(w._p("close", "wooden_cabinet_1_top_region"))
        self.assertTrue(S.set_atom(sc, ("device_off_strict", "stove")))
        self.assertTrue(w.env.object_states_dict["flat_stove_1"].turn_off())

    def test_to_symbolic(self):
        S, sc = self.S, self.sc
        st = S.to_symbolic(S.extract(sc), sc)
        self.assertIn(("on", "bowl", "table"), st.relations)
        self.assertIn(("closed", "top_drawer"), st.relations)
        self.assertIn(("device_off", "stove"), st.relations)
        self.assertNotIn(("device_off_strict", "stove"), st.relations)   # a reset knob is not off by LIBERO's rule
        self.assertIn(("device_off_strict", "stove"), st.unknown)        # ... it sits in the band

    def test_anomaly_masks_atoms(self):
        S, sc = self.S, self.sc
        qa = sc.qadr["wine"]
        sc.d.qpos[qa:qa + 3] = [5.0, 5.0, 0.05]
        P = S.extract(sc)
        self.assertEqual(P.items["wine"].anomaly, "out_of_workspace")
        self.assertEqual(S.value(P, sc, ("anomaly", "wine")), S.T)
        self.assertEqual(S.value(P, sc, ("on", "wine", "floor")), S.U)
        self.assertEqual(S.value(P, sc, ("on", "bowl", "table")), S.T)              # other items unaffected

    def test_boundary_band(self):
        """An item centred 3 mm inside the stove-front region is undecided, 3 cm inside it is true."""
        S, sc = self.S, self.sc
        import numpy as np
        c, R, size = S._site_frame(sc, "stove_front")
        qa = sc.qadr["cheese"]
        for inset, want in ((0.003, S.U), (0.03, S.T)):
            self.setUp()
            sc.d.qpos[qa:qa + 2] = c[:2] + np.array([size[0] - inset, 0.0])
            sc.d.qvel[:] = 0.0
            P = S.extract(sc)
            self.assertEqual(S.value(P, sc, ("at", "cheese", "stove_front")), want, inset)


if __name__ == "__main__":
    unittest.main()
