"""Evaluation package of a Franka Panda BMK (robot presets panda_table / panda_floor / panda_omron; copy of the Galaxea
R1 Pro plugin's r1pro_export.py): one package per task, layouts whose reference solution succeeded in
tools/panda_accept.py (artifacts/panda_accept/report.json), in L order, at most --max-layouts.

    PYTHONPATH=robots/franka_panda .venv/bin/python -m bmk_robot_franka_panda.panda_export robots/franka_panda/projects/panda_table_grs.yaml [--task grs_pick_cube] [--max-layouts 5] [--dest DIR]
    (or: .venv/bin/python -m bmkgen.cli export <project>)

Package eval_package_<project>__<task_id>/ (format bmkgen-eval-panda/1):
  repo/configs/bmkgen/<project>__<task_id>/manifest.json   one entry per layout: task, task_id, layout, template, spec,
                                                         contract (relative to the evaluate_sim_bmk checkout), bindings,
                                                         robot start, scene_usd (relative to the assets root),
                                                         t_max_steps, control_hz, instruction(_zh), platform
                                                         franka_panda_<mount>, mount, base_z, base (fixed |
                                                         holonomic), hand_cfg (configs/panda.json | panda_omron.json),
                                                         ref (reference-solution result), plan (ref/plans/...)
  repo/configs/bmkgen/<project>__<task_id>/cards/<task_id>.yaml, contract.yaml
  genie_sim_assets/<out rel>/panda_tasks/...                 task USDs + the layers they reference inside the out dir
                                                         (objects layer, scene wrappers, s0 layers)
  ref/plans/<task>.json                                  reference-solution plans (bmk_robot_franka_panda/oracle_server.py --plan)
  BMK_PACKAGE.json, README.md, SHA256SUMS
evaluate_sim_bmk runs a layout with tools/panda/run_episode.py --scene /geniesim_assets/<scene_usd> --robot-cfg <hand_cfg>
(branch panda-runner, also copied into repo/) with BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT from the manifest;
the reference solution with bmk-robot-franka-panda tools/panda_episode.sh <manifest_panda.json> <task> ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

from bmkgen.export_eval import _Closure, _code_version, _roots, _sha

FORMAT = "bmkgen-eval-panda/1"


def build(project_path: str, task_id: str, max_layouts: int = 5, dest: str = "", log=print) -> dict:
    from bmkgen.pipeline import Ctx, Project
    from . import panda as P
    p = Project.load(project_path)
    P.set_mount(P.mount_of(p.robot))
    ctx = Ctx(p, llm_enabled=False)
    out = ctx.out
    assets, _ = _roots(p)
    man = [e for e in json.loads((out / "manifest_panda.json").read_text()) if e["task_id"] == task_id]
    rep = json.loads((out / "artifacts" / "panda_accept" / "report.json").read_text())[task_id]
    layouts = rep["accepted_layouts"][:max_layouts]
    if not layouts:
        raise RuntimeError(f"{p.name} {task_id}: no layout with a successful reference solution")
    name = f"{p.name}__{task_id}"
    root = Path(dest) / f"eval_package_{name}" if dest else out / "eval_package" / f"eval_package_{name}"
    if root.exists():
        shutil.rmtree(root)
    rel = Path("configs") / "bmkgen" / name
    pdir = root / "repo" / rel
    (pdir / "cards").mkdir(parents=True)
    (root / "ref" / "plans").mkdir(parents=True)
    shutil.copy2(out / "contract.yaml", pdir / "contract.yaml")
    clo = _Closure(assets, out)
    entries = []
    for e in man:
        if e["layout"] not in layouts:
            continue
        card = Path(e["spec"])
        shutil.copy2(card, pdir / "cards" / f"{task_id}.yaml")
        clo.add(assets / e["scene_usd"], e["task"])
        for o in e.get("objects") or []:
            if o.get("usd"):
                clo.add(clo.host(o["usd"], out), e["task"])
        shutil.copy2(e["plan"], root / "ref" / "plans" / f"{e['task']}.json")
        lr = rep["layouts"][e["layout"]]
        ok_runs = [r for r in lr["runs"] if r.get("success")]
        entries.append({
            "task": e["task"], "task_id": task_id, "layout": e["layout"], "template": e["template"],
            "card_id": e.get("card_id"), "spec": str(rel / "cards" / f"{task_id}.yaml"), "contract": str(rel / "contract.yaml"),
            "platform": e["platform"], "base": e.get("base", "fixed"), "bindings": e["bindings"], "robot": e["robot"], "arm": e["arm"],
            "mount": e.get("mount"), "base_z": e.get("base_z"),
            # the runner's robot config (run_episode.py --robot-cfg)
            "end_effector": e.get("end_effector", "franka_hand"), "hand_cfg": e.get("hand_cfg", "configs/panda.json"),
            "instruction": e["instruction"], "instruction_zh": e.get("instruction_zh"), "scene_usd": e["scene_usd"],
            "t_max_steps": e["t_max_steps"], "control_hz": e["control_hz"], "physics_hz": e.get("physics_hz"),
            "objects": e.get("objects"), "plan": f"ref/plans/{e['task']}.json",
            "ref": {"ok": True, "tries": lr["tries"], "successes": lr["successes"],
                    "duration_s": round(float(ok_runs[0]["steps_used"]) / float(e["control_hz"]), 1) if ok_runs else None},
            "source": "generative-sim-bmk", "project": name})
    entries.sort(key=lambda x: int(x["layout"].lstrip("L").split("_")[0]))
    for f in clo.inside:
        d = root / "genie_sim_assets" / f.relative_to(clo.assets)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
    # runner / adapter / robot config: PANDA_EVAL_CODE, else the evaluate_sim_bmk the site config names (bmk_repo)
    from bmkgen import sitecfg
    from . import panda as P
    RUN_SRC = Path(os.environ.get("PANDA_EVAL_CODE") or sitecfg.get("paths.bmk_repo"))
    hand_cfg = P.robot_cfg_name()
    for f in ("tools/panda/run_episode.py", "bmk/adapters/isaac_panda.py", hand_cfg):
        d = root / "repo" / f
        d.parent.mkdir(parents=True, exist_ok=True)
        if (RUN_SRC / f).exists():
            shutil.copy2(RUN_SRC / f, d)
        elif f == hand_cfg:                     # an evaluate_sim_bmk without the config: write it from this plugin
            d.write_text(json.dumps(P.runner_cfg(), indent=1))
        else:
            raise FileNotFoundError(f"{RUN_SRC / f}: set PANDA_EVAL_CODE to an evaluate_sim_bmk with the Panda runner "
                                    "(branch panda-runner)")
    (pdir / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    REPO = Path(__file__).resolve().parents[1]                 # this plugin repo
    import bmkgen
    CORE = Path(bmkgen.__file__).resolve().parents[1]          # the create_bmk checkout
    mdesc = {"table": "table mount (arm base on the work surface)", "floor": "floor pedestal next to the work surface",
             "omron": "Omron mobile base on virtual joints + torso lift (PandaOmron)"}[P.MOUNT]
    info = {"format": FORMAT, "project": name, "robot": f"franka_panda + franka_hand, {mdesc}; {P.usd_rel()}",
            "mount": P.MOUNT, "end_effector": "franka_hand", "hand_cfg": hand_cfg,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest": str(rel / "manifest.json"),
            "task_id": task_id, "template": rep["template"], "layouts": [x["layout"] for x in entries],
            "ref_success": f"{len(entries)}/{len(entries)}",
            "ref_success_all_layouts": f"{rep['n_accepted']}/{rep['n_layouts']}",
            "null_policies": {k: {"ok": v["ok"], "end_reason": v.get("end_reason"), "failure_tags": v.get("failure_tags"),
                                  "layout": v.get("layout")} for k, v in rep["nulls"].items()},
            "card_validate": rep["validate"], "card_compile": rep["compile"], "t_max_s": rep.get("t_max_s"),
            "oracle_max_s": rep.get("oracle_max_s"),
            "runner": ("evaluate_sim_bmk tools/panda/run_episode.py --scene /geniesim_assets/<scene_usd> --robot-cfg "
                       f"{hand_cfg} (branch panda-runner; copy in repo/)"),
            "generator": {"repo": "create_bmk", "commit": _code_version(CORE),
                          "plugin": {"repo": "bmk-robot-franka-panda", "commit": _code_version(REPO)}},
            "requires": sorted(clo.outside)}
    (root / "BMK_PACKAGE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (root / "README.md").write_text(readme(info, entries))
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(root)}\n" for f in files))
    tgz = root.parent / f"eval_package_{name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(root, arcname=root.name)
    info.update(dir=str(root), tarball=str(tgz))
    log(f"[panda export] {name}: {len(entries)} layouts {info['layouts']}, {len(clo.inside)} files, "
        f"{len(clo.outside)} base assets required -> {tgz} ({tgz.stat().st_size / 1e6:.1f} MB)")
    return info


def readme(info: dict, entries: list) -> str:
    rows = "\n".join(f"| {e['layout']} | {e['task']} | {e['ref']['duration_s']} | {e['ref']['successes']}/{e['ref']['tries']} |"
                     for e in entries)
    nulls = "、".join(f"{k}：{'判失败' if v['ok'] else '未判失败'}（{v.get('end_reason')}）" for k, v in info["null_policies"].items())
    task = entries[0].get("instruction_zh") or entries[0]["instruction"]
    mz = {"table": "桌面安装（机械臂底座在工作台面上，LIBERO MountedPanda）", "floor": "落地立柱（台面旁，底座略高于台面）",
          "omron": "Omron 移动底盘 + 升降躯干（robosuite / RoboCasa PandaOmron，底盘为虚拟关节）"}[info["mount"]]
    return f"""# {info['project']}（Franka Panda 评测包）

- 机器人：Franka Emika Panda + Franka Hand 二指夹爪，{mz}；模型 `{info['robot'].split('; ')[-1]}`（由 franka_description URDF 经 Isaac Sim URDF importer 生成，Omron 底盘网格来自 robosuite）。
- 任务：{task}
- 模板：{info['template']}；layout：{', '.join(info['layouts'])}（参考解全部成功；该任务全部 layout 中参考解成功 {info['ref_success_all_layouts']}）。
- 空策略：{nulls}。判定卡 validate {info['card_validate']}，compile {info['card_compile']}；t_max {info['t_max_s']} s（参考解最长 {info['oracle_max_s']} s）。
- 生成代码：generative-sim-bmk 分支 `robot-panda`，{info['generator']['commit']}（插件 bmk-robot-franka-panda {info['generator']['plugin']['commit']}）；回放程序：evaluate_sim_bmk 分支 `panda-runner`（`repo/` 里有拷贝）。

| layout | 任务名 | 参考解用时 (s) | 参考解成功 / 次数 |
|---|---|---|---|
{rows}

## 安装
- `genie_sim_assets/` 下的文件拷到评测机的资产根目录（容器里是 `/geniesim_assets`）；场景底图、物体基础资产和机器人目录 `robot/franka_panda/`（`BMK_PACKAGE.json` 的 `requires`）评测机上要已有（bmk-robot-franka-panda `tools/build_panda_urdf.py` + `tools/build_panda_usd.py` 生成）。
- `repo/` 拷到 evaluate_sim_bmk 仓库根目录下（`configs/bmkgen/...`、`tools/panda/run_episode.py`、`bmk/adapters/isaac_panda.py`、`{info['hand_cfg']}`）。

## 运行
- 单个 layout（自己的策略服务在 `<host:port>`，接口 panda-bmk/0.1，见 run_episode.py 文件头）：
  `BMK_SPEC=<spec> BMK_CONTRACT=<contract> BMK_BINDINGS='<bindings json>' python3 tools/panda/run_episode.py --task <task> --scene /geniesim_assets/<scene_usd> --robot-cfg {info['hand_cfg']} --policy <host:port> --max-s <t_max_steps / control_hz>`
- 参考解：bmk-robot-franka-panda `tools/panda_episode.sh <manifest_panda.json> <task> <out_dir> <port> oracle <gpu>`，计划文件在 `ref/plans/`。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", default="")
    ap.add_argument("--max-layouts", type=int, default=5)
    ap.add_argument("--dest", default="")
    a = ap.parse_args()
    from bmkgen.pipeline import Ctx, Project
    out = Ctx(Project.load(a.project), llm_enabled=False).out
    rep = json.loads((out / "artifacts" / "panda_accept" / "report.json").read_text())
    for tid in ([a.task] if a.task else sorted(rep)):
        try:
            build(a.project, tid, a.max_layouts, a.dest)
        except RuntimeError as e:
            print(f"[panda export] {e}")


if __name__ == "__main__":
    main()
