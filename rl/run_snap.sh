#!/usr/bin/env bash
# Variant S / SN (docs/rl_design_v2.md section 17): "dodge quick and short".
# Flat movement cost (4 catches/min, any nonzero PWM) + dodge-distance penalty (laps since the toy last
# stood still >= 0.5 s: free up to 0.3 lap, then quadratic, capped at 1/s); approach episodes 20-30 s.
# S keeps the 0.4 s command hold, SN drops it (0.7 s reversal gaps stay in both).
# Same five-situation mix as K. PPO x 3 seeds, 3M decisions each (3 runs in parallel), then the
# per-situation evaluation (rl/eval_situations.py) for each run and for the stop/random baselines.
#   bash rl/run_snap.sh            (from the repository root)
set -u
PY=${PY:-$HOME/miniconda3/envs/rl_proj/python.exe}
MIX="0.35,0.15,0.2,0.1,0.2"
mkdir -p runs/rl/logs
"$PY" -m rl.eval_situations --baselines stop random --variant S > runs/rl/logs/baselines_S_situations.log 2>&1 &
for v in S SN; do
  tag=snap_${v}
  for s in 0 1 2; do
    ( "$PY" -m rl.ppo --seed $s --tag $tag --reward-variant $v --episode-mix "$MIX" --total-steps 3000000 > runs/rl/logs/ppo_${tag}_seed$s.log 2>&1 &&
      "$PY" -m rl.eval_situations --runs runs/rl/ppo/$tag/seed$s >> runs/rl/logs/ppo_${tag}_seed$s.log 2>&1
      echo "done ppo $tag seed$s" ) &
  done
  wait
done
echo "all done: grep -A6 'runs/rl/ppo/snap' runs/rl/logs/ppo_snap_*.log"
