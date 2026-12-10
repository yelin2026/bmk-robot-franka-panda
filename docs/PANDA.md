# Franka Panda plugin: interface contract and design notes

## Robot (panda.py)

- Arm `panda_joint1..7`, fingers `panda_finger_joint1/2` (prismatic, 0 closed .. 0.04 m open each, both driven, no
  mimic in the USD), EE link `panda_hand`, TCP 0.1034 m along the hand z (franka_ros `panda_hand_tcp`; z = approach,
  y = closing). Max object width 0.075 m.
- Init postures: LIBERO `[0, -0.161, 0, -2.4446, 0, 2.2268, pi/4]` (table / floor), robosuite PandaOmron
  `[0, pi/16 - 0.2, 0, -5pi/6, 0, pi - 0.4, pi/4]` + torso 0.2 m.
- PandaOmron: `base_footprint -> base_x_joint -> base_y_joint -> base_yaw_joint -> base_link (Omron) ->
  torso_lift_joint (z 0.70, 0..0.34 m) -> panda_link0`. Base joints are virtual (relative to the `/World/Robot` Xform),
  as the R1 Pro plugin's base.
- Chain base of the IK: `panda_link0` (fixed mounts), Omron `base_link` (PandaOmron, torso searched).

## Mounts (s5 samplers, panda_layouts.py)

| mount | stance | layout params |
|---|---|---|
| table | arm base on the surface polygon, 0.14 m inside an edge, facing in; no item / object within 0.12 m of the base | `fixed_mount: true`, geo `base_z` = surface top |
| floor | `S.stance` on the floor, 0.18-0.26 m from the edge (pedestal r 0.18 m); base z = top + 0.012 | `fixed_mount: true`, geo `base_z` |
| omron | store samplers without IRM (create_bmk g1_layouts with `GEOM_OMRON`): base 0.22-0.34 m from the edge | -- |

`fixed_mount` (core s5_layout): the robot footprint clearance against the scene is skipped (the mount overlaps /
touches the support by design). Fixed mounts start at the stance: no navigation; `place_on` between two surfaces is
PandaOmron only.

PandaOmron nav legs: the s3 card footprint is `[front, back, width]` = [0.15, 0.55, 0.50] (core
`nav.footprint_from_card`), and `s5_setup` raises the A* erosion radius to `NAV_RADIUS_OMRON` = 0.45 m (G2 0.37 m;
the far chassis corner 0.60 m leaves no stance next to a counter). 12-10: with the init arm posture, the half width as
the width and the s5 blended route yaws, 9 of 20 mov episodes drove into the store shelves.

## s6 task USD (panda_task.py)

- `/World/Robot` references `robot/franka_panda/panda.usda` | `panda_omron.usda`, translate (x, y, base_z), rotateZ yaw.
  Floor mount: a pedestal cylinder collider `/World/Mount` under the base.
- Root layer `customLayerData.init_joint_positions` {joint: rad | m}, `layout_json`, `robot`, `mount`.
- `manifest_panda.json` per layout: task, task_id, layout, template, spec, contract, bindings, robot [x, y, yaw],
  mount, base_z, base (fixed | holonomic), hand_cfg (configs/panda.json | panda_omron.json), scene_usd, t_max_steps,
  control_hz 30, physics_hz 120, objects, plan.
- Plan `<layout>_plan_panda.json`: kind pick | pick_place, obj, grasps (object frame, width <= 0.075 m, top grasps
  first unless the item is tall), sites [{key grasp, stance}, {key place, stance, xyz}], ceiling_z, routes (omron),
  ik_hint (s5 joints).

## Runner (evaluate_sim_bmk tools/panda/run_episode.py, interface panda-bmk/0.1)

- obs: `joint_names, q, dq, base_pose [x, y, yaw_deg], ee_pose.right (panda_hand), base_link_pose (chain base),
  images (--cams), truth (--truth)`.
- action: `joint_names + q` rows (absolute arm / torso / finger targets), `hand` rows (closure 0..1), `base` rows
  [x, y, yaw_deg] (PandaOmron, rate-limited), `done`.
- Judge hook: grip joint `panda_finger_joint1`, open end upper, closed when > 0.003 m below 0.04.
- The OSC convention of LIBERO / robosuite (OSC_POSE, delta, base frame, kp 150) is not the runner's action space:
  like the other plugins the episodes take absolute joint targets; an OSC policy wraps them itself
  (`control.osc_reference` on the robot card).

## Reference solution (oracle_server.py)

tuck -> nav (PandaOmron) -> grasp -> tuck -> nav -> place -> hold. Tuck (`carry` step, before every drive that
is needed): TCP at `TUCK_TCP` (0.10, 0, 1.15) in the Omron `base_link` frame, torso searched, the hand turned about the
vertical (0, +-30 ... 180 deg) until the IK closes; every arm joint then stays inside the chassis front (0.15 m). Nav:
base rows along the s5 route, waypoints position only, heading = direction of travel (nose first, the 0.55 m tail
trails on the cleared path), the stance yaw only at the end; up to 4 tries (later ones straight). Grasp: grasp options ranked by the pose cost (grasp / pre-grasp / lift IK), the first
of the best 8 whose straight approach and lift track within 1 cm (IK every 1 cm) is taken; transit to the pre-grasp /
pre-place keeps the hand high (up to max(start, end) + 5 cm under the ceiling, across with the orientation slerped,
down), joint move only when that IK path is not clean; close, `check_grip` (one retry when the fingers closed on
nothing), straight lift. Place: object 1.2 cm over the target, pre-place 8 cm above (yaw options), straight down, open, up 0.10 m,
home. Lessons (12-10 accept): a joint-space move from the init posture to a far pre-grasp swept the cube off the table
(table_grs L5 / L7); a grasp chosen by pose cost alone had a 4 cm approach error at the reach limit (table_plc L15).

## Robot USD (tools/build_panda_usd.py)

Isaac Sim 6.2 URDF importer (variant Physics = physx) + a wrapper layer: articulation root on the root fixed joint
(body0 = the robot root Xform, so the robot is where the task USD places it; the importer's `ArticulationRootAPI` and
`NewtonArticulationRootAPI` on the root link removed), drives kp 1e7 / kd 1e5 SI (angular x pi/180) with max force =
effort x 3, fingers kp 2000 / kd 100 / 70 N, base joint velocity caps, no gravity and sleep threshold 0 on the robot links (Isaac's RigidPrim would create the attribute after play: USD resync, PhysX drops its views), meshes de-instanced, finger
friction 1.0. The Omron root link `base_footprint` has an inertial so the importer fixes it (a root link without one
is no rigid body and the importer leaves the next link floating).

Load test 12-10 (tools/panda_load_test.py, mm-dev4): both USDs T1-T5 pass; TCP from the sim hand pose matches
bmkgen.kin to < 1 mm (table init (0.451, 0, 0.254), PandaOmron init (0.460, 0, 1.061) in the chain base frame).
