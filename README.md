## 실물 장난감 동역학 수집

새 수집은 `record_dynamics.cmd` 실행 → 영상 확인 → `F`로 PWM 180~255 자동 촬영 시작.
촬영 중 추론 없이 원본 영상과 프레임·명령 시각을 저장하고, 이후 좌표·속도를 분석합니다.
기본 순서는 PWM 180/195/210/225/240/255, 양방향, 유지시간 1/2/3/5초입니다.
`Space`, `Q`, `Esc`로 정지 및 저장합니다. 자세한 방법은 [영상·PWM 기록 안내](docs/video_action_recording.md)를 참고하세요.
기존 장난감 시뮬레이터는 삭제했으며 새 상태 전이 모델의 학습은 아직 구현하지 않았습니다.
`preview_dynamics.cmd`는 HTTP 제어 없이 영상만 확인합니다.

## 환경세팅
```
conda env create -f environment.yml
conda activate rl_proj

python -m pip install -r requirements-cuda.txt --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## 카메라 / ArUco 인식 확인

프로젝트 폴더의 `check_aruco.cmd`를 더블클릭합니다. 기존 `rl_proj` conda 환경을
사용하며 이 PC에서 확인한 Camo 입력(카메라 0)을 엽니다. 카메라 1은 Windows 휴대전화
가상 카메라입니다. `--camera`로 바꿀 수 있으며,
Python 스크립트 직접 실행 시에는 0~4를 자동 탐색하고 검은 입력을 건너뜁니다. 다른 프로그램이 카메라를 사용 중이면
종료한 뒤 실행하세요. Windows 설정에서 데스크톱 앱의 카메라 액세스도 허용해야 합니다.

```powershell
.\check_aruco.cmd
.\check_aruco.cmd --camera 1
.\check_aruco.cmd --dictionary DICT_4X4_50
```

더블클릭 실행 파일은 현재 확인한 마커에 맞춰 `DICT_4X4_50`을 사용합니다.
다른 사전은 `--dictionary`로 지정하고, 종류를 모르면 `--dictionary auto`로 탐색하세요.
Python 스크립트의 기본값은 ArUco 4x4~7x7, Original, MIP 사전 자동 탐색입니다. 자동 탐색 시
50/100/250 사전도 포함하는 1000 사전 이름으로 표시됩니다. 사용한 사전을 알고
있으면 `--dictionary`로 지정하세요. 사용자 정의 사전과 AprilTag는 자동 탐색 대상이 아닙니다.

5cm와 6cm 마커 모두 인식 크기를 입력할 필요가 없습니다. 인식된 마커에는 초록색
테두리, ID, 영상에서의 한 변 길이(px)가 표시됩니다. 같은 ID를 두 크기로 출력한
경우 ID도 같게 표시됩니다. 실제 크기 구분과 거리·자세 측정은 하지 않습니다.

- `Q` 또는 `Esc`: 종료
- `S`: 현재 화면 저장
- 최근 화면과 인식 상태: `runs/aruco/latest.jpg`, `runs/aruco/status.json`

마커의 검은 테두리와 주변 흰 여백이 모두 보이게 카메라에 제시하세요.

## 바닥 좌표 확인

> 현재 실측 기반 가상 환경은 [실측 동역학 안내](docs/dynamics.md)를 사용합니다.
> 아래 직사각형 바닥 보정은 별도 실험 도구이며 가상 환경의 필수 단계가 아닙니다.

`check_floor.cmd`를 실행합니다. ID 0, 1, 2, 3 마커의 **중심**을 같은 바닥면의
직사각형 네 꼭짓점에 배치하고 카메라를 고정합니다. 네 마커가 연속 15프레임 동안
안정적으로 보이면 중심점을 기준으로 바닥 평면의 투영 변환을 고정합니다.
좌표 원점은 보정 당시 화면의 왼쪽 위 마커 중심이며 오른쪽이 +X, 아래쪽이 +Y입니다.
마커와 카메라 위치를 바꾸면 `C`로 다시 보정합니다. 기준점 이동 또는 누락 시
좌표 표시는 무효 처리됩니다. `Q` 또는 `Esc`로 종료합니다.

기본 단위는 각 축의 0~1 상대좌표입니다. 영상 위에서 마우스를 움직이면 바닥
좌표를 볼 수 있고, 별도 창에 위에서 내려다본 정규화 영상을 표시합니다.
실제 길이 비율은 실측값 입력 전까지 반영되지 않습니다.

```powershell
.\check_floor.cmd
# 예시: 마커 중심 사이 직사각형의 가로 120cm, 세로 80cm를 실제로 측정했을 때만 사용
.\check_floor.cmd --width-cm 120 --height-cm 80
```

이 단계는 렌즈 왜곡 보정이나 3D 자세 추정이 아닌 바닥 평면 좌표 변환입니다.
바닥에서 떠 있는 고양이의 머리·등에 적용하면 높이에 따른 오차가 생깁니다.
카메라 렌즈, 줌, 회전, 해상도를 변경한 뒤에도 다시 보정해야 합니다.
상태와 변환 행렬은 `runs/floor/status.json`, 화면은 `runs/floor/latest.jpg`,
정규화 영상은 `runs/floor/top_view.jpg`에 저장합니다.
