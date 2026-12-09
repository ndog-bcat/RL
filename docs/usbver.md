# usbver: USB 케이블로 ESP32 제어 (WiFi 대신)

WiFi 끊김(실기 시간의 약 20%)을 없애기 위해 만든 버전이다. ESP32가 충전기 대신 PC USB에서 전원을 받고, 명령도 같은 케이블로 주고받는다.
모터 전원은 지금처럼 배터리를 쓴다. WiFi(HTTP) 버전(`HW/src/main.cpp`, 환경 `esp32dev`)은 그대로 남아 있어서, 펌웨어만 바꿔 올리면 언제든 돌아갈 수 있다.

## 준비물
- **데이터 전송이 되는 USB 케이블.** 충전 전용 케이블은 안 된다. ESP 보드 쪽 단자는 업로드할 때 쓴 케이블과 같은 모양이다.
- **길이**
  - 3m 이내면 일반 케이블로 된다.
  - 더 멀면 USB 액티브 연장 케이블(리피터 내장)을 쓴다.

## 순서 (cmd, conda `rl_proj`)
1. ESP를 PC에 USB로 꽂는다. 충전기는 빼도 된다.
2. 포트를 확인한다. 보드는 보통 CP210x나 CH340으로 보인다.
   ```
   set PYTHONPATH=.
   python -m scripts.usbver_check
   ```
3. usbver 펌웨어를 올린다. `HW` 폴더에서 실행하고, 포트가 COM7이 아니면 `platformio.ini`의 `upload_port`를 고친다.
   ```
   %USERPROFILE%\.platformio\penv\Scripts\pio.exe run -e usbver -t upload
   ```
4. 연결을 점검한다.
   ```
   python -m scripts.usbver_check COM7
   ```
   - 상태 왕복 100회의 지연을 잰다. 모터는 움직이지 않는다.
   - `--spin`을 붙이면 210으로 앞 1초, 뒤 1초 돌고 멈춘다.
   - 업로드 직후에는 보드가 다운로드 모드에 머물러 응답하지 않을 수 있다. EN 버튼을 누르거나 `--reset`을 붙인다.
   - 이 보드(CH340)는 업로드 때 다운로드 모드로 자동 전환되지 않을 수 있다. 그러면 `Connecting...`이 나올 때 BOOT 버튼을 누르고 있는다.
5. 실기를 돌린다. 기존 명령에 `--usbver COM7`만 붙인다.
   ```
   python -m rl.real_runner --run runs/rl/ppo/snap_S2/seed1 --seconds 500 --periodic-s 30 --periodic-pwm 210 --usbver COM7
   ```
   `config.json`의 `esp_link`에 `usb:COM7`이 기록된다.

WiFi 버전으로 돌아가려면 `pio run -e esp32dev -t upload`로 올리고 `--usbver` 없이 실행한다.

## 동작과 안전장치 (WiFi 버전과 같음)
- **명령 형식:** 한 줄 명령을 보내면 `@번호 200 응답` 한 줄이 돌아온다.
  - `M speed dir`: 구동
  - `X`: 정지
  - `S`: 상태 JSON
  - 속도는 460800 baud다. 상태 JSON(약 500바이트)도 약 10ms에 오간다.
- **PC 쪽 검사는 HTTP 버전의 `MeasuredClient`를 그대로 쓴다.** 시간 예산, 재시도, 부팅 ID 확인, 출력·ACK 일치, 복구 정지 검증이 모두 같다.
- **ESP 쪽 안전장치도 같다.**
  - 명령이 1.5초 끊기면 모터를 정지한다(워치독).
  - 역회전 전에 200ms 동안 출력을 끊는다(coast).
  - 물리 버튼도 그대로 동작한다.
- **WiFi와 자체 재시작(링크 워치독)은 없다.**
  - 케이블이 빠지면 워치독이 모터를 세운다. PC는 통신 끊김(`COMM_UNAVAILABLE`)으로 넘어간다.
  - 다시 꽂으면 포트를 새로 연다. 이때 보드가 리셋되면 재부팅 보류(`REBOOT_HOLD`)를 거쳐 자동으로 재개한다.
- 포트를 열 때 DTR/RTS를 내려 둔다. 보드의 자동 리셋 회로가 EN을 건드리지 않게 하기 위해서다.
  2026-12-09 COM10(CH340)에서 확인했다. 포트를 다시 열어도 boot_id가 바뀌지 않았다.
- 실측(2026-12-09, COM10, 460800 baud): 상태 왕복 중간값 10ms, 최대 11ms, 실패 0회.

## 문제 해결
- **`FAIL: no usbver reply`가 나올 때**
  - usbver 펌웨어가 올라갔는지 확인한다.
  - 포트를 다른 프로그램이 쓰고 있지 않은지 확인한다. 실기 러너나 시리얼 모니터는 한 번에 하나만 포트를 열 수 있다.
  - 충전 전용 케이블이 아닌지 확인한다.
- **응답이 깨질 때:** baud를 낮춘다. `platformio.ini`의 `-DUSB_BAUD=115200`과 `--usb-baud 115200`을 같이 바꾼다.
- **PC USB에서도 끊김이 남을 때:** 모터 노이즈가 USB로 넘어오는 경우다. USB 아이솔레이터를 끼우고, 모터 단자에 콘덴서를 단다.

## 테스트
보드 없이 펌웨어 동작을 흉내 낸 가짜 포트로 시험한다. 구동, 역회전, 무응답 시간 초과, 케이블 분리·재연결, 리셋 후 재개를 확인한다.
```
python -m unittest dynamics.test_usbver
```
