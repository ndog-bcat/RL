# 주요 영상

공유용으로 줄인 영상입니다(mp4v 코덱, VLC나 Windows 미디어 플레이어로 재생).
영상과 이미지는 git에 올리지 않습니다(`.gitignore`). 파일은 로컬 `media/`에만 있습니다.

| 파일 | 내용 | 원본 |
|---|---|---|
| `01_rl_ppo_vs_random.mp4` | 시뮬레이터 시연. 왼쪽 PPO, 오른쪽 랜덤, 같은 에피소드 seed(10009) | `runs/rl/ppo/main/seed0/demo_vs_random_seed10009.mp4` |
| `02_dynamics_tracked_90s.mp4` | 동역학 데이터 수집 녹화(추적 오버레이). 장난감이 움직이고 고양이가 소파에 있다. 115–205 s 구간 | `datasets/dynamics/raw/20261205_214343_466738/tracked.avi` |
| `03_cat_pose_analysis.mp4` | 고양이 포즈 검출 결과 | `runs/predict/cat_pose_huge_clean_video_9/clean_video_9.avi` |
| `04_real_robot_run.mp4` | 2026-12-07 실기 시험 원본 녹화 | `runs/rl/real/20261207_080812/raw.avi` |

02–04는 1280 또는 960 폭으로 줄여 다시 인코딩했습니다.
