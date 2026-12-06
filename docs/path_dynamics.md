# 경로상 위치·속도 모델

기존 `relative_transitions_v1` 모델은 유지한다. 새 모델은 정규화된 피벗 중심 좌표에서
학습 세션의 장난감 관측만 이용해 닫힌 경로를 추정한다. 각도 64구간별 반지름 중앙값으로
경로를 구성하므로 중심에서 봤을 때 각 방향에 하나의 경로가 있다는 가정이 있다.
검증 관측은 경로 추정에 사용하지 않는다. 준비 결과의 `path_fit.png`에서 이 가정을 확인한다.

모델 상태는 경로를 따라 한 바퀴를 1로 표현한 위치와 부호 있는 이동 속도다.
31개 입력은 최근 5프레임의 위치 sin/cos·경로 속도·액션·시간 간격·속도 관측 나이와
다음 시간 간격이다. 64×64 소형 신경망 하나가 다음 구간의 경로 속도를 예측하고,
`다음 위치 = 현재 위치 + 시간 간격 × 경로 속도`로 이동한다. Cartesian 좌표는 경로에서 복원한다.
관성을 강제로 0으로 만들지 않는다. 액션 0의 감속과 반전 반응은 기록에서 학습한다.

준비만 하기:

```cmd
python -m dynamics.train_path_model --run-name path_speed_preparation_v1 --prepare-only
```

학습:

```cmd
python -m dynamics.train_path_model --run-name path_speed_v1
```

기본 데이터는 `datasets/dynamics/train_sets/relative_transitions_v1`, 검증 세션은
`20261205_214343_466738`로 기존 실험과 같다. 기본 120에폭, 5스텝 연속 손실이며
검증 손실이 가장 낮은 모델을 저장한다. 10에폭마다 진행을 출력한다.
평가 오차는 실제 관측 Cartesian 좌표에 대해 픽셀로 계산하므로 경로 모양 자체의 오차도 포함한다.
`projection_validation`은 실제 검증 좌표와 가장 가까운 경로점 사이 거리로, 속도를 완벽히
맞춰도 남을 수 있는 횡방향 오차를 보여준다. 이 값으로 경로 가정의 적합성을 먼저 확인한다.

학습 후 동일한 실제 영상·액션 비교:

```cmd
python -m dynamics.compare_recording --model runs/dynamics/train/path_speed_v1/best_model.pt --out runs/dynamics/model_preview/path_speed_recorded_60s
```

학습 후 60초 자유 동작:

```cmd
python -m dynamics.preview_model --model runs/dynamics/train/path_speed_v1/best_model.pt --seconds 60 --playback-speed 4
```

기존 모델과 새 모델은 별도 체크포인트다. 경로 가정이 틀리면 성능이 제한되므로
추가 에폭보다 경로 적합 오차와 동일 검증 세션의 1/5/10스텝·60초 결과로 비교한다.
