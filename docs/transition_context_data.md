# 기존 녹화의 반전·정지 이력 복원

`transition_context_v1`은 원본 CSV를 바꾸지 않은 별도 스냅샷이다. 기존 녹화 12개를
검사해 분석 좌표와 안정적인 피벗이 있는 9개를 포함하고, 분석되지 않은 중단 녹화
3개는 제외했다. 세션별 판단과 원본 해시는 데이터셋 `preparation.json`에 저장한다.
원래 검증 세션 `20261205_214343_466738`은 그대로 분리한다.

기존 로더는 명령 전환의 한 불확실한 프레임 때문에 속도 지지 구간과 입력 이력까지
다시 모았다. 새 `pivot_transition_v1`은 실제 관측 이력을 유지하고 다음을 적용한다.

- 통신 두절·복구 미확인·폐기된 측정 시도·관측 누락·반복 화면은 이력을 끊는다.
- 정상 HTTP 전환의 전송~응답 사이 상태는 이력에 보존하지만 해당 시간 구간에 걸친
  다음 상태에는 손실을 부여하지 않는다. 전송~ACK 사이의 정확한 물리적 명령을
  아는 것처럼 정답화하지 않는다.
- 완료 측정의 타이머 사이에 생긴 틈, 정상 반전 대기, 정상 정지 기록은 관측·명령
  신뢰 조건을 만족하면 사용할 수 있다. 관측 좌표를 보간하거나 생성하지 않는다.
- 요청 액션, 마지막 ACK 출력 변경 후 시간(최대 2초), 출력 변경 적용 중 표시를
  이력에 더한다. 이 문맥은 그 시각까지의 요청·응답으로만 계산한다.

총 입력은 최근 5프레임 × 16개 + 다음 시간 간격 + 피벗 8개와 표시 = 90개다.
좌표 정규화와 160×2 MLP 앙상블은 기존과 같다. 비교 요인을 줄이기 위해 별도의
0.2초 지연 보정은 적용하지 않는다. 손실 마스크는 1스텝과 다중 스텝·검증에 모두 적용한다.

```cmd
python -m dynamics.train_dynamics --dataset datasets/dynamics/train_sets/transition_context_v1 --representation pivot_transition_v1 --validation-sessions 20261205_214343_466738 --run-name transition_context_v1
```

데이터 재구성과 오래된 세션 추가를 함께 수행했으므로, 개선 시 둘의 기여를 별도로
확정할 수는 없다. 기존 모델과 비교할 때는 공통으로 유효한 프레임과 동일 초기 상태의
실제 액션 재현을 사용한다. 검증 세션은 훈련에 포함하지 않는다.

```cmd
python -m dynamics.compare_recording --model runs/dynamics/train/transition_context_v1/best_model.pt --start-frame 21 --out runs/dynamics/model_preview/transition_context_recorded_60s
```

새 체크포인트는 문맥 90입력을 요구하므로 미리보기와 비교 코드도 요청/ACK 이력을
사용한다. 가상 실행은 동일 반전 제어기와 이상적인 즉시 ACK를 가정해 문맥을 만든다.
실제 카메라·모터 지연을 별도로 측정했다는 의미는 아니다.
