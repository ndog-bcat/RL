#!/usr/bin/env bash
# Reward variant J (docs/rl_design_v2.md section 15): H plus no stop penalty while no cat is detected
# (stop timer restarts whenever neither cat is in view). Same mix as H: 0.35/0.25/0.2/0.2,
# 3M decisions. PPO x 3 seeds.
#   bash rl/run_stop_free.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant J > runs/rl/logs/baselines_J.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag stop_free --reward-variant J --episode-mix "0.35,0.25,0.2,0.2" --total-steps 3000000 > runs/rl/logs/ppo_stop_free_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/stop_free/seed$s >> runs/rl/logs/ppo_stop_free_seed$s.log 2>&1
    echo "done ppo stop_free seed$s" ) &
done
wait
