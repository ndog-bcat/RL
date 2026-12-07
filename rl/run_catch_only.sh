#!/usr/bin/env bash
# Reward variant I (docs/rl_design_v2.md section 14): catches only. No speed / reversal / stop / budget
# cost; hard limits kept: reversal gaps (hardware) and the high-speed budget (> 1 lap at PWM >= 210 loses
# the cat). Resting / ambushing cats as in G. No cat-free episodes (no catch, no learning signal):
# mix chase/idle/continuous = 0.4/0.3/0.3, 3M decisions, PPO x 3 seeds.
#   bash rl/run_catch_only.sh      (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant I > runs/rl/logs/baselines_I.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag catch_only --reward-variant I --episode-mix "0.4,0.3,0.3" --total-steps 3000000 > runs/rl/logs/ppo_catch_only_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/catch_only/seed$s >> runs/rl/logs/ppo_catch_only_seed$s.log 2>&1
    echo "done ppo catch_only seed$s" ) &
done
wait
