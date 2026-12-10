"""s5 samplers of the Franka Panda (robot.kind panda; RobotPlugin.s5_samplers): the store samplers without an IRM
(create_bmk bmkgen/robots/g1_layouts.py) assume a robot that stands on the floor and walks between a grasp and a place
stance. The fixed mounts cannot move, so these samplers put the item AND the goal in front of one stance, and the
episode starts there (start = stance):

  pick       pick_lift   item (+ distractors) on src in front of the stance
  place_on   place_move  item and a goal spot >= GOAL_MIN_M away on the same surface, both in front of the stance
             place_on    PandaOmron only (src != dst): g1_layouts.s_place_on with the PandaOmron stance geometry
                         (drives from the grasp stance to the place stance); the fixed mounts need src == dst

Stances per mount (panda.py): table = the arm base on the surface top TABLE_INSET_M inside an edge, facing in (no floor
stance: the nav grid does not hold it); floor = s5's floor stance candidates at the surface (stance ring set in
plugin.s5_setup) FLOOR_EDGE_M from its edge, facing it; omron = the same with the Omron footprint.
"""
from __future__ import annotations

import math

from . import panda as P

TRIES = 60
GOAL_MIN_M = 0.30            # place_move: goal spot this far from the item (the card's displaced >= 10 cm, judge t0)
GOAL_MAX_M = 0.45
# item / goal position in the arm base frame (x ahead, y left), per mount
ITEM = {
    "table": {"X": (0.34, 0.58), "Y": (-0.30, 0.30)},
    "floor": {"X": (0.36, 0.62), "Y": (-0.30, 0.30)},
    "omron": {"X": (0.42, 0.68), "Y": (-0.28, 0.28)},
}
EDGE = {"floor": (P.FLOOR_EDGE_M - 0.02, P.FLOOR_EDGE_M + 0.06), "omron": (0.22, 0.34)}
BASE_CLEAR_M = 0.12          # table mount: no item / scene object within this of the arm base
# PandaOmron store geometry for g1_layouts (place_on between two surfaces)
GEOM_OMRON = {"ITEM_X": ITEM["omron"]["X"], "EDGE_MIN_M": EDGE["omron"][0], "EDGE_MAX_M": EDGE["omron"][1],
              "ITEM_Y": (-0.20, 0.20), "DROP_ABOVE_RIM_M": 0.15, "CART_ITEM_X": (0.45, 0.65), "CART_SIDE_GAP_M": 0.10,
              "CART_WALL_M": 0.012, "STANCE_NEED_AREA": 0.0}


def _S5():
    from bmkgen.stages import s5_layout as S5
    return S5


def _ahead(st, x, y):
    c, s = math.cos(st[2]), math.sin(st[2])
    return (st[0] + c * x - s * y, st[1] + s * x + c * y)


def _edges(poly):
    """(a, b, inward normal) per polygon edge (counter-clockwise or not: the normal points into the polygon)"""
    from shapely.geometry import Point, Polygon
    pg = Polygon(poly)
    pts = list(pg.exterior.coords)[:-1]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 0.15:
            continue
        n = (-dy / L, dx / L)
        mid = ((a[0] + b[0]) / 2 + n[0] * 0.01, (a[1] + b[1]) / 2 + n[1] * 0.01)
        if not pg.contains(Point(mid)):
            n = (-n[0], -n[1])
        out.append((a, b, n, L))
    return out


def table_stance(S, surf, removed):
    """the arm base on the surface top TABLE_INSET_M inside an edge, facing in; the base disc free of scene objects"""
    S5 = _S5()
    w = S.w
    reg = w.free_region(surf, removed)
    edges = _edges(surf.polygon)
    if not edges:
        raise S5.SampleError(f"{surf.name}: no edge for a table clamp")
    wts = [e[3] for e in edges]
    tot = sum(wts)
    for _ in range(TRIES):
        r = float(S.rng.uniform(0, tot))
        k = 0
        while r > wts[k] and k < len(wts) - 1:
            r -= wts[k]
            k += 1
        a, b, n, L = edges[k]
        t = float(S.rng.uniform(0.15, 0.85))
        e = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        base = (e[0] + n[0] * P.TABLE_INSET_M, e[1] + n[1] * P.TABLE_INSET_M)
        if not reg.contains(S5._pt(base).buffer(BASE_CLEAR_M)):
            continue
        return (base[0], base[1], math.atan2(n[1], n[0]))
    raise S5.SampleError(f"{surf.name}: no free table-edge spot for the arm base")


def floor_stance(S, surf, removed, radius):
    """s5 floor stance at the surface (pedestal / Omron), EDGE[mount] from its edge"""
    S5 = _S5()
    from shapely.geometry import Polygon
    lo, hi = EDGE[P.MOUNT]
    for _ in range(TRIES):
        st = S.stance(surf, need_area=0.0, removed=removed, radius=radius)
        de = S5._pt(st[:2]).distance(Polygon(surf.polygon))
        if lo <= de <= hi:
            return st
    raise S5.SampleError(f"no {P.MOUNT} stance {lo}-{hi} m from {surf.name}")


def stance(S, surf, removed, radius=0.05):
    return table_stance(S, surf, removed) if P.MOUNT == "table" else floor_stance(S, surf, removed, radius)


def _spot(S, st, reg, taken=(), r=0.05, near=None, dmin=0.0, dmax=9.0):
    S5 = _S5()
    I = ITEM[P.MOUNT]
    for _ in range(40):
        p = _ahead(st, float(S.rng.uniform(*I["X"])), float(S.rng.uniform(*I["Y"])))
        if not reg.contains(S5._pt(p)):
            continue
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < r + rq + S5.rules.OBJECT_GAP_M for q, rq in taken):
            continue
        if near is not None and not (dmin <= math.hypot(p[0] - near[0], p[1] - near[1]) <= dmax):
            continue
        return p
    return None


def _placement(S, surf, aid, p):
    S5 = _S5()
    a = S.w.asset(aid)
    z = S.w.plane_z(surf, p) - a.lo[2] + 0.002
    return S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)),
                        round(float(S.rng.uniform(-180, 180)), 2), surf.name)


def _region(S, surf, removed, r, st):
    S5 = _S5()
    reg = S.w.free_region(surf, removed).buffer(-(r + S5.rules.PLACE_EDGE_MARGIN_M))
    if P.MOUNT == "table":
        reg = reg.difference(S5._pt(st[:2]).buffer(BASE_CLEAR_M + r + 0.02))
    return reg


def _geo_mount(S, surf, st) -> dict:
    """where the fixed arm base sits (s6: robot root z, pedestal / clamp prims)"""
    g = {"mount": P.MOUNT, "mount_surface": surf.name, "mount_top_z": round(float(surf.top_z), 4),
         "base_z": round(P.base_z(surf.top_z), 4)}
    if P.MOUNT == "table":      # the arm base stands on the surface: the card's robot_hit_furniture (base within 10 cm
        g["furniture"] = []     # of $geo.furniture) would fire from t = 0; a clamped arm cannot drive into furniture
    return g


def s_pick(S, tp):
    """pick_lift: item (+ distractors) on src in front of the stance; start = stance"""
    from bmkgen import cap_tasks as C
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = b["obj"]
    distract = list(b.get("distractors") or [])
    removed = sum((w.scene_prims_of(a) for a in set([aid] + distract)), [])
    for _ in range(TRIES):
        st = stance(S, src, removed, w.asset(aid).radius)
        a = w.asset(aid)
        p = _spot(S, st, _region(S, src, removed, a.radius, st), r=a.radius)
        if p is None:
            continue
        plc = [_placement(S, src, aid, p)]
        taken = [(p, a.radius)]
        ok = True
        for d in distract:
            ad = w.asset(d)
            q = _spot(S, st, _region(S, src, removed, ad.radius, st), taken, ad.radius)
            if q is None:
                ok = False
                break
            plc.append(_placement(S, src, d, q))
            taken.append((q, ad.radius))
        if ok:
            break
    else:
        raise S5.SampleError(f"no {P.MOUNT} stance with the item in reach on {src.name}")
    geo = dict(C._common_geo(S, src, st), **_geo_mount(S, src, st))
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": [C._grasp_tg(S, plc[0])]}], geo, removed=removed,
                  primary=plc[0].xyz[:2])
    L.params["card_objs"] = {"obj": plc[0].prim, **{f"x{i}": p_.prim for i, p_ in enumerate(plc[1:], 1)}}
    L.params["stance_source"] = "panda_" + P.MOUNT
    L.params["fixed_mount"] = P.MOUNT != "omron"     # s5 clearance: the mount overlaps / touches the support by design
    return L


def s_place_on(S, tp):
    """place_move (src == dst): item and goal spot in front of one stance; place_on between surfaces: PandaOmron only
    (g1_layouts.s_place_on with GEOM_OMRON)"""
    from bmkgen import cap_tasks as C
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    try:
        dst = S.surf("dst")
    except Exception:  # noqa: BLE001 - place_move written without dst: the same surface
        dst = src
    if dst.name != src.name:
        if P.MOUNT != "omron":
            raise S5.SampleError(f"panda_{P.MOUNT} is fixed: src {src.name} and dst {dst.name} must be the same surface")
        from bmkgen.robots import g1_layouts
        L = g1_layouts.s_place_on(S, tp)
        L.params["geo"].update(mount="omron")
        L.params["stance_source"] = "panda_omron"
        return L
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    for _ in range(TRIES):
        st = stance(S, src, removed, a.radius)
        reg = _region(S, src, removed, a.radius, st)
        p = _spot(S, st, reg, r=a.radius)
        if p is None:
            continue
        g = _spot(S, st, reg, [(p, a.radius)], a.radius, near=p, dmin=GOAL_MIN_M, dmax=GOAL_MAX_M)
        if g is not None:
            break
    else:
        raise S5.SampleError(f"no {P.MOUNT} stance with the item and a goal spot in reach on {src.name}")
    pl = _placement(S, src, aid, p)
    gz = w.plane_z(dst, g)
    sites = [{"stance": S5._st(st), "targets": [C._grasp_tg(S, pl)]},
             {"stance": S5._st(st), "targets": [{"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - a.lo[2] + 0.01],
                                                 "approach": "top"}]}]
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(g[0], 4), round(g[1], 4)],
           "furniture": [src.polygon], **_geo_mount(S, src, st)}
    L = S._layout(st, [pl], sites, geo, removed=removed, primary=pl.xyz[:2])
    L.params["card_objs"] = {"obj": pl.prim}
    L.params["stance_source"] = "panda_" + P.MOUNT
    L.params["fixed_mount"] = P.MOUNT != "omron"     # s5 clearance: the mount overlaps / touches the support by design
    return L


SAMPLERS = {"pick": s_pick, "place_on": s_place_on}
