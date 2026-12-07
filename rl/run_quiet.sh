#!/usr/bin/env bash
# Reward variant F (docs/rl_design_v2.md section 11): E with PWM >= 210 twice as dear, 20% cat-free
# episodes (mix chase/idle/continuous/empty = 0.45/0.15/0.2/0.2), 3M decisions. PPO x 3 seeds.
#   bash rl/run_quiet.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
mkdir -p runs/rl/logs
"$PY" -m rl.evaluate --episodes 30 --baselines random --reward-variant F > runs/rl/logs/baselines_F.log 2>&1
for s in 0 1 2; do
  ( "$PY" -m rl.ppo --seed $s --tag quiet_mix --reward-variant F --episode-mix "0.45,0.15,0.2,0.2" --total-steps 3000000 > runs/rl/logs/ppo_quiet_mix_seed$s.log 2>&1 &&
    "$PY" -m rl.evaluate --episodes 30 --runs runs/rl/ppo/quiet_mix/seed$s >> runs/rl/logs/ppo_quiet_mix_seed$s.log 2>&1
    echo "done ppo quiet_mix seed$s" ) &
done
wait
