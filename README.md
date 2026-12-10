# bmk-robot-franka-panda

create_bmk (generative-sim-bmk) robot plugin `franka_panda`: the **Franka Emika Panda + Franka Hand** in three mounts.

| preset | mount | base | follows |
|---|---|---|---|
| `panda_table` | table mount: arm base (panda_link0) on the work surface top, 0.14 m inside its edge, facing into the surface | fixed | LIBERO `MountedPanda` (init qpos, table-top arm) |
| `panda_floor` | floor pedestal next to the surface: arm base 0.012 m above the surface top, 0.20 m outside its edge (robosuite RethinkMount column r 0.18 m) | fixed | LIBERO `OnTheGroundPanda` / robosuite mounts |
| `panda_omron` | PandaOmron: Omron LD-60 mobile base on virtual x / y / yaw joints, torso lift 0..0.34 m, arm base at 0.70 m + lift | holonomic | robosuite / RoboCasa `PandaOmron` (init qpos, torso 0.2) |

```yaml
robot: {preset: panda_table}
robot: {preset: panda_floor}
robot: {preset: panda_omron}
robot: {preset: panda_table, mount: floor}      # robot.mount overrides the preset's mount
```

Only the Franka Hand (`robot.hand: gripper`) is supported. The Franka Hand opens 2 x 0.04 m: objects up to
0.075 m wide (an apple of 8.2 cm does not fit; the projects use a 5.7 cm Rubik's cube).

## Layout

```
bmk_robot_franka_panda/
  plugin.py          hooks (create_bmk bmkgen/robot_api.py): presets, s1b rig, s3, s5, s6, export
  panda.py           robot facts: joints, TCP (franka_ros 0.1034 m), init postures, mounts, footprints, runner config
  panda_reach.py     the reference solution's arm (+ torso) IK model: s5 plan check, oracle grasp / place poses
  panda_layouts.py   s5 samplers (pick_lift, place_move, place_on): the stance is the mount at the surface edge
  panda_task.py      s6: task USDs (robot placed at the mount, init joints), manifest_panda.json, plans
  oracle_server.py   reference-solution policy server (websocket, panda-bmk/0.1)
  panda_export.py    evaluation package bmkgen-eval-panda/1
  data/panda.urdf, data/panda_omron.urdf     kinematic URDFs (tools/build_panda_urdf.py; no meshes)
  data/*_s1b_rig.usda  s1b gripper-rig layers (tools/build_panda_rig_layer.py): joint4 limit, arm colliders off
tools/
  build_panda_urdf.py    kinematic URDFs (plugin data) + sim URDFs with meshes (<assets>/robot/franka_panda)
  build_panda_usd.py     robot USDs (Isaac Sim 6.2 URDF importer + drive / root / gravity / friction layer)
  panda_load_test.py     Isaac load test of the robot USDs (T1-T5 with pass criteria)
  build_panda_rig_layer.py  s1b rig layers from the built USDs
  oracle_dry_run.py      kinematic dry run of the reference solution (no simulator)
  panda_episode.sh       one episode on a sim host (oracle server + evaluate_sim_bmk tools/panda/run_episode.py)
  panda_accept.py        s7-s9 equivalent: oracle episodes per layout, null policies, t_max, report
projects/                7 project templates (GRS / PLC per mount, PandaOmron base motion)
tests/                   pure-python plugin tests (.venv/bin/python -m pytest -q robots/franka_panda/tests)
examples/site.example.yaml   site config shape (hosts, accept environment)
docs/PANDA.md            interface contract (runner, manifest, plans) and design notes
```

The repo holds code, build scripts and small json only. The robot USDs and meshes are generated into
`<assets_root>/robot/franka_panda/` (franka_description: Apache-2.0, via Isaac Sim's URDF importer data;
Omron base meshes: robosuite, MIT):

```bash
# 1. URDFs (create_bmk venv): franka_description from the Isaac Sim URDF importer extension, Omron meshes from robosuite
python tools/build_panda_urdf.py \
  --franka ~/.local/share/ov/data/exts/v2/isaacsim.asset.importer.urdf-*/data/urdf/robots/franka_description/robots/panda_arm_hand.urdf \
  --omron <robosuite>/robosuite/models/assets/bases/meshes/omron_mobile_base \
  --out <assets_root>/robot/franka_panda
# 2. USDs (Isaac Sim 6.2 python, e.g. $SIM/bin/geniesim-host-env.sh python3)
python tools/build_panda_usd.py --out <assets_root>/robot/franka_panda --gpu 0
# 3. load test (T1 one articulation on the root joint, T2 placement, T3 init posture, T4 fingers, T5 Omron base / lift)
python tools/panda_load_test.py --usd <assets_root>/robot/franka_panda/panda.usda --mount table
python tools/panda_load_test.py --usd <assets_root>/robot/franka_panda/panda_omron.usda --mount omron --pose 1,-2,0,90
# 4. s1b rig layers (pxr): rebuild after the USDs change (collider paths)
python tools/build_panda_rig_layer.py --usd-dir <assets_root>/robot/franka_panda
```

## Pipeline

```bash
.venv/bin/python -m bmkgen.cli run robots/franka_panda/projects/panda_table_grs.yaml --until s6_build
# episodes (sim hosts in host mode, shared filesystem; out dir synced there first)
SIM=<sim root> MAP_FROM=<assets root here> MAP_TO=<assets root there> BMKGEN_CODE=<create_bmk copy there> \
EVAL_CODE=<evaluate_sim_bmk there, branch panda-runner> PANDA_CLI_HOST=<host> \
  .venv/bin/python robots/franka_panda/tools/panda_accept.py run robots/franka_panda/projects/panda_table_grs.yaml --slots <host>:0,1
.venv/bin/python robots/franka_panda/tools/panda_accept.py report robots/franka_panda/projects/panda_table_grs.yaml --apply-tmax
.venv/bin/python -m bmkgen.cli export robots/franka_panda/projects/panda_table_grs.yaml
```

evaluate_sim_bmk (branch `panda-runner`): `tools/panda/run_episode.py`, `bmk/adapters/isaac_panda.py`,
`configs/panda.json`, `configs/panda_omron.json`, package format `bmkgen-eval-panda/1` in `tools/bmk_package.py`.

## s1b gripper rig (physics_tests) on the Panda

`s1b_rig` drives both fingers (open 0.04 m at the upper limit, closed 0), pins the robot at panda_link0 and needs two
things the other robots do not (found 12-10 by sub-tests on the rig alone):

- `keep_link_xforms: true` (core rig key): the Isaac importer nests every link below its parent link; Isaac's
  RigidPrim rewrites the hand link's xformOpOrder after play, PhysX re-parses the finger bodies below it and drops its
  tensor views ("finger_1 ... was deleted while being used by a shape") -> every grasp test errored.
- `physics_layer` `data/<usd>_s1b_rig.usda`: the rig holds every joint at 0, outside the joint4 range (<= -4 deg): the
  limit snaps the arm ~10 mm after placement (cube pushed 13 cm); and at q = 0 the arm stands above the hand, so a top
  grasp puts link0 inside the table. The layer moves the joint4 limit to +1 deg and turns the arm / base colliders off.

Known: per run, one grasp type of the rig still blows up (table USD: pinch / side, PandaOmron USD: top); the other
type holds, so grasp_hold / carry pass and the object physics are verified. Not seen in the episodes.
