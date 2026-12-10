# 고양이 놀아주기 — 강화학습 고양이 장난감

천장 카메라로 고양이와 장난감을 인식하고, 직접 구현한 PPO 정책이 ESP32 모터의 속도와 방향을 정해 고양이와 놀아 주는 프로젝트입니다.

## 학습된 모델

| 모델 | 파일 | 설명 |
|---|---|---|
| 강화학습 정책 (PPO, 최종 S2 버전) | [runs/rl/ppo/snap_S2/seed1/model.pt](runs/rl/ppo/snap_S2/seed1/model.pt) | 실기 시연에 쓴 정책. 같은 설정의 다른 시드: [seed0](runs/rl/ppo/snap_S2/seed0/model.pt), [seed2](runs/rl/ppo/snap_S2/seed2/model.pt) |
| 고양이·장난감 인식 (YOLO11n-pose) | [runs/pose/cat_pose_camera300_ft/weights/best.pt](runs/pose/cat_pose_camera300_ft/weights/best.pt) | 고양이 2마리(reo, oz)와 장난감을 찾는 모델 |
| 장난감 동역학 모델 | [runs/dynamics/train/transition_context_v3/best_model.pt](runs/dynamics/train/transition_context_v3/best_model.pt) | 가상 환경에서 현재 위치·속도와 PWM 명령으로 다음 위치·속도를 예측 |
| 가상 환경 시작 데이터 | [datasets/dynamics/train_sets/transition_context_v3](datasets/dynamics/train_sets/transition_context_v3) | 동역학 모델 학습 데이터. 가상 환경이 에피소드 시작 상태를 여기서 가져옵니다 |

각 정책 폴더의 `config.json`에 학습 설정이 있고, `situations.json`에 상황별 평가 결과가 있습니다.

## 폴더 구조

```
rl/          PPO·DQN 구현, 가상 환경, 평가, 실기 실행기 (real_runner.py)
dynamics/    카메라·모터 처리, 동역학 데이터 수집과 학습
cat_sim/     가상 고양이 행동 모델
control/     ESP32 통신
scripts/     가상 장난감 시뮬레이터(run_cat_toy_sim.py), YOLO 학습
HW/          ESP32 펌웨어 (PlatformIO)
config/      모터 보정값
```

## 환경 설치

Windows, conda, NVIDIA GPU 기준입니다.

```
conda env create -f environment.yml
conda activate rl_proj
python -m pip install -r requirements-cuda.txt --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m pip install -r requirements-rl.txt
```

아래 명령은 모두 저장소 최상위 폴더에서 실행합니다.

## 1. 가상 환경에서 정책 학습

최종 S2 버전 PPO 학습 (시드 1개, 결과는 `runs/rl/ppo/<tag>/seed<번호>/`):

```
python -m rl.ppo --seed 1 --tag snap_S2 --reward-variant S2 --episode-mix "0.35,0.15,0.2,0.1,0.2" --total-steps 3000000
```

- `--reward-variant`: 보상 버전 (A, K, S, S2 등. 최종은 S2).
- `--episode-mix`: 가상 에피소드 상황 비율.
- 그 밖의 하이퍼파라미터는 `rl/ppo.py`의 `PPOConfig`에 있고, 모두 `--이름 값`으로 바꿀 수 있습니다 (예: `--lr 3e-4 --n-envs 8`).

알고리즘 비교(PPO vs DQN)에 쓴 설정:

```
python -m rl.ppo --seed 0 --tag main
python -m rl.dqn --seed 0 --tag main
```

## 2. 학습된 정책 평가 (가상 환경)

```
python -m rl.eval_situations --runs runs/rl/ppo/snap_S2/seed1 --variant S2
python -m rl.evaluate --runs runs/rl/ppo/snap_S2/seed1 --episodes 30
```

`eval_situations`는 상황별(고양이 없음, 쉬는 중, 구경, 다가옴, 계속 놀기) 지표를 출력하고 `situations.json`으로 저장합니다.

## 3. 실제 장치에서 실행

### 준비

1. **ArUco 마커**: `python mark_generate.py`로 ID 0~3 마커(DICT_4X4_50)를 만들어 출력합니다. 마커는 장난감 이동 경로의 직사각형 네 꼭짓점에 둡니다. 카메라 화면에서 보는 배치는 ID 2 왼쪽 위, 3 오른쪽 위, 1 오른쪽 아래, 0 왼쪽 아래입니다 (`scripts/run_cat_toy_sim.py`의 `PLANE`).
2. **카메라**: 천장에 고정한 카메라를 PC 카메라 입력으로 연결합니다 (기본 `--camera 0`).
3. **ESP32 펌웨어** (PlatformIO, `HW` 폴더에서):
   - USB 유선 연결 (권장): `pio run -e usbver -t upload`
   - WiFi 연결: `HW/.env`에 `WIFI_SSID=...`, `WIFI_PASSWORD=...`를 적은 뒤 `pio run -e esp32dev -t upload`
   - `platformio.ini`의 `upload_port`는 자기 PC의 COM 포트로 바꿉니다.

### 실행

```
python -m rl.real_runner --run runs/rl/ppo/snap_S2/seed1 --usbver COM10 --seconds 500 --periodic-s 30 --periodic-pwm 210
```

- WiFi로 연결했다면 `--usbver COM10` 대신 `--ip <ESP32 IP>`를 씁니다.
- 모터 없이 인식만 확인하려면 `--dry-run`을 붙입니다. 녹화 영상으로 확인하려면 `--source 영상.mp4`를 씁니다.
- 마커 네 개가 인식되면 `F`(또는 Enter)로 시작하고, `Q`나 `Esc`로 멈춥니다.
- `--periodic-s 30 --periodic-pwm 210`: 30초마다 정해진 동작(scripted routine)으로 고양이 관심을 끄는 옵션입니다. 학습된 정책이 아닌 규칙 동작이며, 화면에 따로 표시됩니다.

기록은 `runs/rl/real/<시각>/`에 저장됩니다.
- `decisions.csv`: 결정마다 한 줄
- `transitions.npz`: 실기에서 모은 전이 데이터. 실기 데이터로 추가학습하는 것(오프폴리시 PPO 등)은 향후 과제이고, 지금은 그때 리플레이 버퍼로 쓸 수 있도록 필요한 정보를 함께 기록만 해 둡니다.
  - `obs`, `act`, `rew`, `next_obs`, `done`: DQN 리플레이 버퍼와 같은 형식의 (상태, 행동, 보상, 다음 상태, 종료)
  - `pi_probs`: 그 결정에서 정책의 행동 확률 분포 (마스크 적용)
  - `behavior_prob`: 기록된 행동을 실제로 고른 확률. 오프폴리시 PPO에서 확률 비율 π_θ(a|s) / behavior_prob의 분모로 씁니다.
  - `mask`: 그 결정의 행동 마스크
  - `segment_end`: 통신 끊김이나 실행 종료로 기록이 끊긴 마지막 전이(1). 다음 전이와 이어서 가치를 계산하지 않습니다.
  - `control`: 그 결정을 누가 내렸는지 (0 정책, 1 고정 루틴, 2 opener, 3 대기). 정책이 아닌 구간을 학습에서 걸러낼 때 씁니다.
  - `override`: 고른 행동이 마스크에 걸려 정지로 바꿔 보냈는지(1). 이때 `behavior_prob`은 원래 고른 행동의 확률이라 기록된 행동과 맞지 않으므로, 확률 비율 보정에서는 뺍니다.
  - 학습에 쓸 때 주의: `obs`, `next_obs`는 정규화 전 값이라 정책 체크포인트(`model.pt`)의 `obs_rms`로 정규화해야 합니다. `rew`는 결정 시점마다(7.5Hz) 계산해서 시뮬레이션 보상과 스케일이 조금 다를 수 있습니다.

  기본 실행은 확률이 가장 높은 행동만 고르므로(greedy) `behavior_prob`이 항상 1이고, 상태마다 한 가지 행동만 기록됩니다. 이 데이터는 Q-learning(DQN)처럼 행동 확률이 필요 없는 학습에는 쓸 수 있지만, 확률 비율로 보정하는 오프폴리시 PPO에는 맞지 않습니다. 오프폴리시 PPO용 데이터는 `--sample-actions`를 붙여 정책 분포에서 행동을 뽑아 모읍니다 (이때 `behavior_prob` = `pi_probs[act]`).
- `raw.avi`: 원본 영상

## 4. 장난감 동역학 모델 (가상 환경의 장난감)

동역학 모델 재학습 (결과는 `runs/dynamics/train/<run-name>/`):

```
python -m dynamics.train_dynamics --dataset datasets/dynamics/train_sets/transition_context_v3 --representation pivot_transition_v1 --validation-sessions 20261206_213618_736975 --run-name my_dynamics
```

PWM 단계별 이동 데이터 새로 수집 (카메라와 ESP32 필요, `datasets/dynamics/raw/`에 저장):

```
python -m dynamics.record_actions --profile transitions
```

## 5. 인식 모델 학습 (YOLO)

```
python -m scripts.train_pose_camera300
```

학습 이미지(`datasets/cat_pose_camera300`, 1,195장)는 용량 때문에 저장소에 포함하지 않았습니다.
이 데이터가 있어야 재학습할 수 있으며, 시작 가중치는 `runs/pose/cat_pose_huge/weights/best.pt`입니다.
