"""The LIBERO-goal scene in our vocabulary (DESIGN §10.6): object names, types and static facts. No numpy and
no LIBERO here, so planning, repair and tests can use the scene without the simulator."""
from __future__ import annotations

LIB = {"bowl": "akita_black_bowl_1", "plate": "plate_1", "cheese": "cream_cheese_1", "wine": "wine_bottle_1"}

# LIBERO-PRO's object perturbation renames instances (yellow_cabinet_1, bigger_akita_black_bowl_1, white_bottle_1, ...);
# category keyword -> the original scene's instance name
CANON = (("cabinet", "wooden_cabinet_1"), ("stove", "flat_stove_1"), ("rack", "wine_rack_1"),
         ("bowl", "akita_black_bowl_1"), ("plate", "plate_1"), ("cheese", "cream_cheese_1"), ("bottle", "wine_bottle_1"))


def canonical(name: str) -> str:
    """A LIBERO name in the original scene's naming, by its instance's category keyword, keeping the suffix
    (yellow_cabinet_1_top_region -> wooden_cabinet_1_top_region). Original names pass through unchanged."""
    import re
    m = re.match(r"(.+?_1)(_.*)?$", name)
    if not m:
        return name
    for kw, canon in CANON:
        if kw in m.group(1):
            return canon + (m.group(2) or "")
    return name
DRAWERS = {"top_drawer": "top", "middle_drawer": "middle", "bottom_drawer": "bottom"}
SUPPORTS = {"plate": "plate_1", "stove": "flat_stove_1_cook_region", "cabinet_top": "wooden_cabinet_1_top_side",
            "rack": "wine_rack_1_top_region"}
OBJECTS = {"right": "hand", "bowl": "item", "plate": "item", "cheese": "item", "wine": "item", "table": "fixture",
           "top_drawer": "fixture", "middle_drawer": "fixture", "bottom_drawer": "fixture", "cabinet_top": "fixture",
           "stove": "fixture", "knob": "fixture", "rack": "fixture"}
ITEMS = ("bowl", "plate", "cheese", "wine")
# LIBERO-PRO's Goal-Task targets (docs/libero-pro-plan.md): the table region in front of the stove is a support
PRO_SUPPORTS = {"stove_front": "main_table_stove_front_region"}
PRO_OBJECTS = {**OBJECTS, "stove_front": "fixture"}
EXTRA_LIB = {"bowl_2": "akita_black_bowl_2", "cookies": "cookies_1", "ramekin": "glazed_rim_porcelain_ramekin_1"}
SPATIAL_OBJECTS = {**PRO_OBJECTS, "bowl_2": "item", "cookies": "item", "ramekin": "item"}


# state-model vocabulary (SWM_STATE_MODEL=1, docs/state-model-item10.md §2): named regions apart from the supports
# they lie on; the planner's goals put items in them with place_at
SM_REGIONS = {"stove_cook": "stove", "cabinet_top_side": "cabinet_top", "rack_region": "rack"}
SM_PRO_REGIONS = {**SM_REGIONS, "stove_front": "table"}
SM_OBJECTS = {**PRO_OBJECTS, **{r: "fixture" for r in SM_REGIONS}}
# fits_open(x, d): x goes into drawer d once d is open, from a physical placement test (tools/geom/fits_diag.py,
# ~/swm-artifacts/geom/fits-v1.json, rechecked by the state-model line with its own in() and anomaly,
# ~/swm-artifacts/state-model-v0/fits-sm-*.json, 2026-12-06). Top drawer: LIBERO's bowl 9/9, LIBERO-PRO's 1.5x bowl
# in 7 of 9 settings (tight at q = -0.142: it tilts ~20 deg and pushes the drawer open), and 3 closed-loop
# placements (obj-topbowl-b3, init 1-3). Middle / bottom drawers: dropped at the region centre the bowl mostly wedged
# under the drawer above (LIBERO's In still true: it only checks the centre point), so not given (undecided). The
# cheese box, much smaller than either bowl, is not measured; the plate and the bottle are not known.
FITS_OPEN = {("bowl", "top_drawer"), ("cheese", "top_drawer")}


def statics(pro: bool = False, prior: str = "strict", sm: bool = False) -> set:
    """The scene's static facts. `prior="strict"`: the hand-written ones every experiment so far used (the flat
    plate is not graspable; what fits where is listed). `prior="generic"`: type-level, every graspable item fits on
    every surface and in every container but itself — a permissive prior that over-generates. `pro` adds the
    LIBERO-PRO support in front of the stove (strict: nothing is known to fit there)."""
    st = {("graspable", x) for x in ("bowl", "cheese", "wine")}        # the flat plate is not graspable
    surfaces = ("table", "plate", "stove", "cabinet_top", "rack") + (("stove_front",) if pro else ())
    st |= {("surface", x) for x in surfaces}
    st |= {("openable", d) for d in DRAWERS} | {("containable", d) for d in DRAWERS} | {("containable", "bowl")}
    st |= {("turnable", "knob"), ("controls", "knob", "stove")}
    fits = {"bowl": ("table", "plate", "stove", "cabinet_top", "top_drawer", "middle_drawer", "bottom_drawer"),
            "cheese": ("table", "plate", "bowl", "cabinet_top", "top_drawer", "middle_drawer", "bottom_drawer"),
            "wine": ("table", "cabinet_top", "rack")}
    st |= {("can_place", x, d) for x, ds in fits.items() for d in ds}
    objects = PRO_OBJECTS if pro else OBJECTS
    st |= {("in_reach", "right", o) for o, t in objects.items() if t != "hand"}
    if prior == "generic":
        st |= {("graspable", "plate")}
        holders = surfaces + tuple(DRAWERS) + ("bowl",)
        st |= {("can_place", x, d) for x in ITEMS for d in holders if d != x}
    if sm:
        # a named region is not a support (the table region in front of the stove included): x can go into a
        # region if it can go onto the region's support; the region is as reachable as its support
        regions = SM_PRO_REGIONS if pro else SM_REGIONS
        st.discard(("surface", "stove_front"))
        st |= {("region", r) for r in regions} | {("region_of", r, s) for r, s in regions.items()}
        places = [a for a in st if a[0] == "can_place"]
        st |= {("can_place", a[1], r) for r, s in regions.items() if r != "stove_front" for a in places if a[2] == s}
        # stove_front keeps what it allowed as a support (generic prior: every item; strict: nothing listed)
        st |= {("in_reach", "right", r) for r in regions}
        st |= {("fits_open", x, d) for x, d in FITS_OPEN}
    return st
