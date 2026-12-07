#!/usr/bin/env bash
# Ablation of variant G (docs/rl_design_v2.md section 12): no chase episodes; mix chase/idle/continuous/empty
# = 0/0.45/0.35/0.2, 3M decisions, PPO x 3 seeds. Cats still lunge in continuous and idle (ambush) episodes.
#   bash rl/run_no_chase.sh       (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant G > runs/rl/logs/baselines_G.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag no_chase --reward-variant G --episode-mix "0,0.45,0.35,0.2" --total-steps 3000000 > runs/rl/logs/ppo_no_chase_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/no_chase/seed$s >> runs/rl/logs/ppo_no_chase_seed$s.log 2>&1
    echo "done ppo no_chase seed$s" ) &
done
wait
