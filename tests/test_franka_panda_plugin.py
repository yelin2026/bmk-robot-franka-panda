"""plugin loads in create_bmk and its pure-python hooks work (no Isaac, no assets): run from the create_bmk checkout
    .venv/bin/python -m pytest -q robots/franka_panda/tests"""
import math

import numpy as np
import pytest

from bmkgen import robot_api, robot_presets


def test_plugin_is_found_and_owns_the_presets():
    p = robot_api.get("franka_panda")
    assert set(p.presets) == {"panda_table", "panda_floor", "panda_omron"} and p.kinds == ("panda",)
    for name, mount in (("panda_table", "table"), ("panda_floor", "floor"), ("panda_omron", "omron")):
        r = robot_presets.expand({"preset": name})
        assert r["kind"] == "panda" and r["mount"] == mount and r["mobile"] == (mount == "omron")
        assert r["usd"].endswith("panda_omron.usda" if mount == "omron" else "panda.usda")
        assert robot_api.plugin_for(r) is p and robot_presets.builds_here(r, "s6_build")
        assert not robot_presets.builds_here(r, "s7_physics")
    assert robot_presets.expand({"preset": "panda_table", "mount": "floor"})["mount"] == "floor"
    with pytest.raises(ValueError):
        robot_presets.expand({"preset": "panda_table", "hand": "wuji"})
    assert set(p.s5_samplers) == {"pick", "place_on"}


def test_kinematics_match_the_references():
    """LIBERO / robosuite init TCPs on the kinematic URDFs (matched to < 1 mm in Isaac by tools/panda_load_test.py)"""
    from bmk_robot_franka_panda import panda as P
    try:
        for m, tcp in (("table", (0.451, 0.0, 0.254)), ("omron", (0.460, 0.0, 1.061))):
            P.set_mount(m)
            ch = P.chain(P.urdf_local())
            T = ch.fk(ch.vec(P.init_joints()))
            assert np.allclose(T[:3, 3], tcp, atol=0.002), (m, T[:3, 3])
            assert T[2, 2] < -0.99                      # hand pointing down
        P.set_mount("table")
        assert P.link_path("panda_rightfinger").startswith("Geometry/panda_link0/") and \
            P.link_path("panda_rightfinger").endswith("panda_hand/panda_rightfinger")
        assert P.base_z(0.9) == 0.9
        P.set_mount("floor")
        assert math.isclose(P.base_z(0.9), 0.912)
        cfg = P.runner_cfg()
        assert cfg["base_joints"] is None and cfg["grip_open"] == "upper" and cfg["types"]["power"]["open"]["panda_finger_joint1"] == 0.04
    finally:
        P.set_mount("table")


def test_reach_check_top_grasp():
    """a 5.7 cm cube 0.35 m in front of a table-mounted arm: top grasp reachable"""
    from bmk_robot_franka_panda import panda as P, panda_reach as R
    P.set_mount("table")
    plan = {"sites": [{"key": "grasp", "stance": [0.0, 0.0, 0.0]}], "base_z": 0.75, "bottom_offset_m": 0.0285,
            "size_m": [0.057, 0.057, 0.057],
            "grasps": [{"kind": "top", "pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "width_m": 0.057}]}
    To = R.planar_T(0.35, 0.05, 0.0, 0.75 + 0.0285)
    r = R.check(P.urdf_local(), plan, To)
    assert r["ok"] and r["grasp_cost"] < R.MAX_COST


def test_digest_is_stable():
    p = robot_api.get("franka_panda")
    assert p.digest() == p.digest() and len(p.digest()) == 16
    assert any(f.name == "oracle_server.py" for f in p.code_files())
