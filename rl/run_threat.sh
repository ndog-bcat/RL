#!/usr/bin/env bash
# Reward variant H (docs/rl_design_v2.md section 13): G plus the threat gate (PWM >= 210 only while a detected cat
# is within 1.2, or within 2.0 and itself approaching at >= 0.3/s; 1 s hold). Mix 0.35/0.25/0.2/0.2,
# 3M decisions. PPO x 3 seeds.
#   bash rl/run_threat.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant H > runs/rl/logs/baselines_H.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag threat_mix --reward-variant H --episode-mix "0.35,0.25,0.2,0.2" --total-steps 3000000 > runs/rl/logs/ppo_threat_mix_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/threat_mix/seed$s >> runs/rl/logs/ppo_threat_mix_seed$s.log 2>&1
    echo "done ppo threat_mix seed$s" ) &
done
wait
