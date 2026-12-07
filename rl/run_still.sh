#!/usr/bin/env bash
# Variant K (docs/rl_design_v2.md section 16): "mostly still, move only when needed".
# Movement cost on every nonzero PWM, no stop penalty, no threat gate; cats pursue only after seeing
# the toy move. Five situations: approach/rest/continuous/empty/watch = 0.35/0.15/0.2/0.1/0.2.
# Movement cost x1 (K), x0.5 (KL), x2 (KH); PPO x 3 seeds, 3M decisions each (3 runs in parallel).
#   bash rl/run_still.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
MIX="0.35,0.15,0.2,0.1,0.2"
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random stop --reward-variant K > runs/rl/logs/baselines_K.log 2>&1
for v in K KL KH; do
  tag=still_${v}
  for s in 0 1 2; do
    ( "$PY" -m rl.ppo --seed $s --tag $tag --reward-variant $v --episode-mix "$MIX" --total-steps 3000000 > runs/rl/logs/ppo_${tag}_seed$s.log 2>&1 &&
      "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/$tag/seed$s >> runs/rl/logs/ppo_${tag}_seed$s.log 2>&1
      echo "done ppo $tag seed$s" ) &
  done
  wait
done
