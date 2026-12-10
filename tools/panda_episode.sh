#!/usr/bin/env bash
# One Franka Panda episode of a generated task (create_bmk robot presets panda_table / panda_floor / panda_omron, plugin
# franka_panda) on a sim host, host mode:
#   panda_episode.sh <manifest_panda.json> <task> <out_dir> <port> [policy] [gpu]
# Starts bmk_robot_franka_panda/oracle_server.py (policy oracle | stand_still | declare_done | flail) on <port>, then
# evaluate_sim_bmk tools/panda/run_episode.py --scene <task USD> --truth --policy localhost:<port>, judged online with
# the manifest's card / bindings / contract. MAP_FROM / MAP_TO rewrite the manifest's host paths (tools/g1_episode.sh).
# env: SIM, EVAL_CODE, BMKGEN_CODE, MAP_FROM, MAP_TO, MAX_S (default: manifest t_max), VIDEO (default 1)
set -uo pipefail
MAN=$1; TASK=$2; W=$3; PORT=$4; POLICY=${5:-oracle}; GPU=${6:-0}
SIM=${SIM:?sim root on this host (bin/geniesim-host-env.sh)}
PLUGIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # this plugin repo
EVAL_CODE=${EVAL_CODE:?}; BMKGEN_CODE=${BMKGEN_CODE:?}
MAP_FROM=${MAP_FROM:?assets root of the manifest paths}; MAP_TO=${MAP_TO:-$SIM/genie_sim_assets}
mkdir -p "$W"
read -r SCENE SPEC CONTRACT PLAN TMAX STANCE < <(/usr/bin/python3.12 "$BMKGEN_CODE/tools/g1_episode_args.py" "$MAN" "$TASK" "$W/bindings.json" "$MAP_FROM" "$MAP_TO")
[ -n "${STANCE:-}" ] || { echo "manifest lookup failed for $TASK" > "$W/preflight_failed"; exit 3; }
MAX_S=${MAX_S:-$TMAX}
# robot config of the runner (manifest hand_cfg: configs/panda.json | configs/panda_omron.json)
HAND_CFG=$(/usr/bin/python3.12 -c 'import json,sys; m=json.load(open(sys.argv[1])); e=[x for x in m if x["task"]==sys.argv[2]]; print((e[0] if e else {}).get("hand_cfg") or "configs/panda.json")' "$MAN" "$TASK")
printf '{"task": "%s", "policy": "%s", "scene": "%s", "max_s": %s, "gpu": "%s", "port": %s}\n' \
  "$TASK" "$POLICY" "$SCENE" "$MAX_S" "$GPU" "$PORT" > "$W/episode.json"
date +%s > "$W/start_epoch"
"$SIM/bin/geniesim-host-env.sh" env SIM="$SIM" ASSETS_ROOT="$MAP_TO" bash -c "cd '$BMKGEN_CODE' && exec env BMKGEN_CODE='$BMKGEN_CODE' python3 '$PLUGIN_ROOT/bmk_robot_franka_panda/oracle_server.py' --plan '$PLAN' --port $PORT --policy $POLICY --log '$W/oracle.jsonl'" > "$W/oracle.log" 2>&1 &
SRV=$!
for _ in $(seq 60); do grep -q "listening on" "$W/oracle.log" 2>/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! grep -q "listening on" "$W/oracle.log"; then
  echo "oracle server did not start" > "$W/preflight_failed"; tail -20 "$W/oracle.log" >> "$W/preflight_failed"; kill $SRV 2>/dev/null; exit 3
fi
VID=(); [ "${VIDEO:-1}" = 1 ] && VID=(--video "$W/video")
"$SIM/bin/geniesim-host-env.sh" env BMK_GPU="$GPU" BMK_OUT="$W/hook" BMK_SPEC="$SPEC" BMK_CONTRACT="$CONTRACT" \
  BMK_BINDINGS="$(cat "$W/bindings.json")" \
  bash -c 'cd "$0" && exec python3 tools/panda/run_episode.py "$@"' \
  "$EVAL_CODE" --task "$TASK" --scene "$SCENE" --truth --robot-cfg "$HAND_CFG" --policy "127.0.0.1:$PORT" --max-s "$MAX_S" "${VID[@]}" > "$W/sim.log" 2>&1
echo $? > "$W/sim_rc"
date +%s > "$W/end_epoch"
kill $SRV 2>/dev/null
grep -E "RESULT_DIR|done:" "$W/sim.log" | tail -2
