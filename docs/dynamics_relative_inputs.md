# 피벗 상대 좌표 동역학 입력

기존 원본 영상·CSV는 그대로 두고 학습 시 `pivot_relative_v1` 표현으로 변환한다.
피벗 4개 중심을 원점, 피벗 0→1을 기준 축으로 사용하는 기존 회전 변환을 유지한다.
각 세션의 피벗 쌍 6개 사이 거리의 평균 L을 공통 길이로 사용한다. 위치와 속도,
피벗 좌표를 모두 같은 L로 나눈다. 시간은 초, 액션은 signed PWM/255이다.

최근 5프레임 각각에서 `(장난감−피벗0..3)` 상대 벡터 8개, 속도 2개,
액션·직전 시간 간격·속도 관측 나이 3개를 사용한다. 다음 시간 간격과 정규화된
피벗 배치 8개 및 유효 표시를 더해 총 75개 입력이다. 상대 벡터는 매 rollout 스텝의
예측 위치에서 다시 계산하므로 미래 관측 위치를 입력하지 않는다.

이 표현에서는 입력 항목별 경험적 표준편차로 다시 나누지 않는다. 저장된 입력 scaler는
평균 0·나눗값 1이며, 기하학적 길이 정규화가 실제 공간 단위를 정한다.
예측 상태·학습 정답은 L 단위 좌표와 L/초 속도이고, 손실의 출력 변화율 스케일은
학습 세션으로만 계산한다. 검증 RMSE와 궤적 그림은 각 세션의 L을 곱해 픽셀로 복원한다.
카메라 영상의 평면 좌표 표현이며 렌즈·원근 보정이나 실제 길이 측정을 추가하지 않는다.

```cmd
python -m dynamics.train_dynamics --dataset datasets/dynamics/raw --validation-sessions 20261205_214343_466738 --run-name relative_pivots_v1
```

검증 세션을 명시해서 이후 새 녹화 세션이 추가되어도 기존 비교 대상을 유지한다.
데이터 검사만 하려면 별도 run-name과 `--prepare-only`를 사용한다. 실제 학습 없이
`preparation.json`에 세션별 L, 입력 순서, 분할, 표본 개수를 저장한다.
피벗 4개가 없는 세션은 오류로 알리고 임의의 피벗을 만들지 않는다.

`best_model.pt`에 표현 버전과 전처리 명세를 함께 저장한다. 새 모델은 과거의 45입력
모델과 다르므로 시뮬레이터 연결 시에도 같은 전처리를 적용해야 한다.
기존 표현은 `--representation legacy`로 선택할 수 있다. 기존 run 폴더는 덮어쓰지 않는다.

## 명령과 영상의 시간 정렬 비교

`--action-lag 0.2`는 시각 t의 영상 상태에 ACK 기록 t−0.2초의 액션을 대응시킨다.
관측 시각·좌표·속도는 그대로 유지한다. 원래 프레임과 지연된 명령 시각 모두에서
통신 불확실·완료되지 않은 측정·명령 적용 중 구간을 제외한다. 기존 카메라 반복 화면
마스크도 유지하며, 이 추가 제외 때문에 비교 가능한 표본 수는 달라질 수 있다.

학습 세션만으로 동결된 기존 모델의 시간 정렬 민감도를 조사한 보고서를 사용할 수 있다.
이는 실제 카메라 지연의 독립 측정이 아닌 정렬 하이퍼파라미터 선택이다.
`train_only_v2.json`은 검증 CSV를 읽거나 점수화하지 않고 4개 학습 세션의 공통 관측
11,668개 중 전환 관측 2,939개에서 후보 0~0.4초를 비교하여 0.2초를 선택했다.
보고서는 후보별 같은 관측을 쓰며 세션별 상대 MSE를 균등 평균한다.

```cmd
python -m dynamics.train_dynamics --dataset datasets/dynamics/train_sets/relative_transitions_v1 --alignment-report runs/dynamics/alignment/train_only_v2.json --run-name relative_aligned_v1
```

보고서와 데이터 경로·학습 세션·제외된 검증 세션이 일치하는지 검사한다.
학습 체크포인트의 `preprocessing.action_lag_s`에 지연을 기록하고 미리보기·실제 영상
비교도 같은 지연을 적용한다. 영상은 원래 시간대로 표시하며 모터의 0.2초 반전 대기를
추가하지 않는다. 이미 실제 ACK 로그에 포함돼 있기 때문이다.

```cmd
python -m dynamics.compare_recording --model runs/dynamics/train/relative_aligned_v1/best_model.pt --out runs/dynamics/model_preview/aligned_recorded_60s
```

60초 비교 시 `--start-frame`으로 초기 프레임의 하한을 지정할 수 있다.
최종 비교는 두 모델에 같은 초기 프레임·영상 구간을 사용하고, 짧은 구간 평가는
지연 보정 후에도 유효한 공통 프레임에서 별도로 비교해야 한다.
