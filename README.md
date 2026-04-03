# vote-AI
이 프로젝트는 데이콘에서 진행된 심리 성향 예측 AI 해커톤을 바탕으로 하며, 성향 문항 응답, 응답 시간, 인구통계 정보를 활용해 `voted`를 예측하는 문제를 다뤘습니다.

심리 설문 기반 정형 데이터를 활용해 투표 여부를 예측한 팀 프로젝트 정리 저장소입니다.

원래 프로젝트는 노트북 중심으로 실험이 많이 쌓여 있었고, 팀 단위로 다양한 EDA, 모델링, 앙상블 시도가 병렬적으로 진행되었습니다. 이 저장소는 팀 프로젝트의 전체 결과를 개인 프로젝트처럼 다시 쓰는 것이 아니라, 팀이 함께 도출한 결과와 핵심 흐름이 보이도록 정리한 버전입니다.

즉, 팀 프로젝트 당시 수행한 다양한 실험을 다시 나열하는 대신, 발표 자료와 최종 결과를 기준으로 핵심 흐름만 재구성한 결과물 저장소를 목표로 했습니다.



## 프로젝트 개요

- 문제 유형: 이진 분류
- 데이터 유형: 심리 설문 기반 정형 데이터
- 데이터 규모: Train 45,532 / Test 11,383
- 평가 지표: AUC
- 주요 흐름: EDA → Feature Engineering → MLP/FT-Transformer 실험 → DFE → 최종 앙상블
- 결과: 팀 단위 실험과 전략 통합을 통해 목표 점수를 달성하고 수상 결과로 이어짐

## 진행 내용

- 팀 단위로 무응답, 이상치, 인구통계 변수, 심리 문항 패턴을 분석했습니다.
- MLP, FT-Transformer, 앙상블 등 여러 실험을 병렬적으로 진행했습니다.
- 중간 단계 이후에는 모델 복잡화보다 데이터 정제와 파생 피처 설계가 더 중요하다고 판단했습니다.
- DFE 기반 피처와 rank/geometric ensemble 전략을 통해 최종 성능을 끌어올렸습니다.

## 핵심 결과

- FT-Transformer 계열 validation AUC 약 `0.7707`
- 초기 앙상블 Public LB `0.778`
- 수동 스케일링 기반 MLP Public LB `0.78116`
- 최종 최고 성능 `0.78151`
- 목표 점수 `0.7800` 달성 및 수상 결과로 연결

## 주요 폴더

- `project/src`
  - 재구성한 Python 스크립트
- `notebooks/reference`
  - 정리 과정에서 참고한 핵심 노트북
- `project/results`
  - 실행 결과 저장 경로

## 대표 파일

- [000_project_setup.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/000_project_setup.py)
- [001_data_overview.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/001_data_overview.py)
- [002_eda_summary.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/002_eda_summary.py)
- [004_train_baseline_mlp.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/004_train_baseline_mlp.py)
- [006_train_dfe_model.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/006_train_dfe_model.py)
- [007_ensemble_rank_average.py](/Users/louis/Louis_workplace/vote-AI-main/project/src/007_ensemble_rank_average.py)

## 프로젝트에서 한 일

- 팀 프로젝트에서 사용한 데이터 구조와 무응답, 이상치 패턴을 정리했습니다.
- EDA 결과를 바탕으로 피처 정리와 전처리 기준을 다시 읽을 수 있게 구성했습니다.
- MLP와 FT-Transformer 계열 모델 흐름, DFE, 최종 앙상블 전략을 핵심만 남겨 재구성했습니다.
- 노트북 중심 결과물을 다시 정리해, 팀 프로젝트의 핵심 결과가 `py` 파일 중심으로 보이도록 구성했습니다.

## 저장소 정리 방향

- 원래 팀 프로젝트에는 실험용 노트북과 중간 산출물이 많이 남아 있었습니다.
- 이 저장소에서는 반복 실험과 임시 결과물은 덜어내고, 팀 프로젝트가 어떤 과정을 거쳐 최종 결과에 도달했는지만 남겼습니다.
- 즉, 모든 기록을 보관하는 저장소가 아니라, 팀이 어떤 실험을 했고 무엇이 최종 결과로 이어졌는지를 보여주는 결과물 저장소를 목표로 정리했습니다.

## 회고 및 트러블슈팅

- 노트북 중심으로 누적된 실험이 많아, 결과 도달 과정을 한 번에 파악하기 어려웠습니다.
- 그래서 발표 자료와 최종 산출물을 기준으로 EDA, 모델링, 전략 전환, 최종 앙상블 흐름만 다시 정리했습니다.
- 환경 재현 과정에서는 의존성 충돌과 실행 경로 문제가 있었고, 이를 `.venv-vote`, `Path` 기반 경로 처리, 핵심 패키지 버전 고정으로 정리했습니다.
- 일부 스크립트는 선택 패키지나 추가 결과 파일이 있어야 실행되므로, 완전한 실험 로그 복원이 아니라 핵심 흐름 중심의 정리 저장소라는 방향을 유지했습니다.

## 실행 환경

재현 환경은 `.venv-vote` 기준으로 정리했습니다.

```bash
source .venv-vote/bin/activate
```

핵심 패키지 버전:

- `torch==2.1.0`
- `pandas==2.1.1`
- `numpy==1.26.0`
- `optuna==3.3.0`

## 참고 자료

- 발표 자료 [2조.pptx](/Users/louis/Louis_workplace/vote-AI-main/2%E1%84%8C%E1%85%A9.pptx)
- [project/README.md](/Users/louis/Louis_workplace/vote-AI-main/project/README.md)
- [notebooks/reference](/Users/louis/Louis_workplace/vote-AI-main/notebooks/reference)
