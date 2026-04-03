# Vote-AI Project

이 폴더는 기존 노트북('ipynb') 중심 팀 프로젝트를 `py` 파일 중심으로 다시 정리한 작업 공간입니다.

핵심 목적은 단순합니다. 실험 로그를 모두 남기는 것이 아니라, 팀 프로젝트가 어떤 흐름으로 진행되었고 어떤 결과에 도달했는지를 읽기 쉬운 형태로 다시 보여주는 것입니다.

특히 팀 프로젝트 당시 누적된 많은 노트북 실험을 그대로 두기보다, 이력서와 깃허브에서 팀 프로젝트의 흐름과 결과를 설명할 수 있도록 핵심 스크립트만 남기는 방향으로 정리했습니다.

## 구성

- `src/`
  - EDA, 모델링, 앙상블 흐름을 다시 정리한 Python 스크립트
- `results/`
  - 실행 결과 저장 경로

## 참고 자료

- 발표 자료 [2조.pptx](/Users/louis/Louis_workplace/vote-AI-main/2%E1%84%8C%E1%85%A9.pptx)
- [notebooks/reference](/Users/louis/Louis_workplace/vote-AI-main/notebooks/reference)

## 읽는 순서

1. `000_project_setup.py`
2. `001_data_overview.py`
3. `002_eda_summary.py`
4. `004_train_baseline_mlp.py`
5. `006_train_dfe_model.py`
6. `007_ensemble_rank_average.py`
