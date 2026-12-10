# PPE 웹캠 실험 · 공개 코드

사람·안전모·안전조끼를 탐지하는 웹캠 프로젝트다. 이 저장소는 코드와 문서만 공유한다. 사진과 라벨, 실제 녹화, 학습 가중치와 Windows x64 런타임은 소유자가 별도로 전달하는 비공개 ZIP을 사용한다.

## Claude에서 이어가기

프로젝트의 세부 목표, 실행 순서, 복사할 첫 요청은 [CLAUDE.md](CLAUDE.md)에 있다. PC 웹캠과 ZIP을 함께 사용하려면 ZIP이 저장된 PC에서 Claude Code를 실행하거나 그 세션을 Remote Control로 연다.

1. 이 저장소를 별도 폴더에 복제한다. Windows에서는 짧은 경로(예: C:\PPE-code)를 권장한다.
2. 복제한 폴더에서 아래 명령으로 ZIP의 SHA-256을 확인하고 필요한 자료를 로컬에 복원한다. 여러 번 실행하면 이미 있는 파일은 유지한다.

```powershell
python restore_private.py "C:\자료\PPE_Claude_프로젝트_인계.zip" --full
```

3. 동봉한 Python으로 후보 평가를 재현한 다음 PC 앱을 실행한다.

```powershell
.\PPE_team\runtime\python.exe -B -X utf8 evaluate_vest.py --confidence 0.5
.\START_BUNDLED_WEBCAM.cmd
```

서버가 출력한 로컬 주소 끝에 `wear`를 붙여 카메라 화면을 연다. 기본 PC 모드는 **손에 든 안전모까지 탐지**다. 조끼 후보 단독 평가는 `--full`을 생략해도 가능하다. 이 경우 Python 환경에 CPU용 PyTorch, Ultralytics, OpenCV, NumPy가 필요하다. 복원 도구는 Python 3.9 이상에서 동작한다.

## 코드 지도

- `outputs/PPE-iPad/webcam_engine.py` — PC 사람·조끼 결합과 실시간 표시, 헬멧 전용 추론. 브라우저 카메라와 사진은 별도 진입점을 사용한다.
- `outputs/PPE-iPad/ensemble.py` — 모델 결합과 클래스 매핑. 외부 PPE 모델의 사람 후보를 읽을 수 있으나 기본 앱에 연결하는 것은 후속 실험이다.
- `work/train_vest.py`, `evaluate_vest.py` — 조끼 후보 훈련과 분리 영상 평가. 실행은 저장소 루트에서 한다.
- `work/clip_live_pipeline.py`, `work/gear2_replay.py` — 비공개 녹화 재생. Windows 내장 Python으로 work 모듈을 찾지 못할 때는 `-c "import sys,runpy;sys.path.insert(0,'work');runpy.run_path('work/gear2_replay.py')"`로 실행한다.
- 비공개 ZIP에서 복원되는 `CLAUDE_HANDOFF.md`에는 기존 PC 기준 실험 이력이 있다. 이전 절대 경로를 사용하는 예시는 현재 체크아웃 경로로 바꾼다.
