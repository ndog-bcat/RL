#!/usr/bin/env bash
# Reward variant E ("strict", docs/rl_design_v2.md section 10): D + requested-direction gap,
# 0.4 s command hold, and cat-free episodes. PPO x 3 seeds, mix chase/idle/continuous/empty
# = 0.5/0.2/0.2/0.1. Evaluation: 60 s continuous (rl.evaluate).
#   bash rl/run_strict.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant E > runs/rl/logs/baselines_E.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag strict_mix --reward-variant E --episode-mix "0.5,0.2,0.2,0.1" > runs/rl/logs/ppo_strict_mix_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/strict_mix/seed$s >> runs/rl/logs/ppo_strict_mix_seed$s.log 2>&1
    echo "done ppo strict_mix seed$s" ) &
done
wait
