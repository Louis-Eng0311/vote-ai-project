"""
[003_feature_engineering]

이 파일은 EDA 이후 어떤 피처가 실제로 의미 있었는지 확인하는 보조 분석 단계입니다.

이 파일에서 하는 일:
- PyCaret 기반 feature importance를 확인합니다.
- 중요한 피처를 선별합니다.
- 이후 모델링에 참고할 FEATURES_TO_USE 초안을 정리합니다.

참고 자료:
- 발표 자료 `2조.pptx` 슬라이드 7, 8, 14
- notebooks/reference/01_Feature_Selection_PyCaret.ipynb
- notebooks/reference/experiments.md

참고:
- 이 파일은 최종 학습 파이프라인이라기보다
  피처 선택 근거를 정리하는 보조 분석 파일입니다.
- pycaret 설치가 필요합니다. 필요 시 requirements-optional.txt를 참고합니다.
"""

from pathlib import Path

import os
import pandas as pd
from pycaret.classification import compare_models, get_config, plot_model, setup


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"

print("[003_feature_engineering]")
print(f"DATA_PATH: {DATA_PATH}")

pd.set_option("display.max_rows", None)

# [1] 원본 학습 데이터를 불러오고 타깃을 0/1 형태로 정리합니다.
train = pd.read_csv(os.path.join(DATA_PATH, "train.csv"))
train["voted"] = train["voted"].map({1: 0, 2: 1})

# [2] PyCaret 분류 실험 환경을 구성합니다.
s = setup(
    data=train,
    target="voted",
    session_id=42,
    ignore_features=["index"],
    categorical_features=["age_group", "gender", "race", "religion"],
    numeric_imputation="median",
    iterative_imputation_iters=5,
    html=False,
    log_experiment=False,
    system_log=False,
)

# [3] AUC 기준으로 가장 좋은 기본 모델을 고르고 피처 중요도를 시각화합니다.
best_model = compare_models(sort="AUC", n_select=1)
plot_model(best_model, plot="feature")

# [4] 전처리 이후 실제 피처 이름과 중요도를 맞춰 확인합니다.
final_pipeline = get_config("pipeline")
X_transformed = final_pipeline.transform(train.drop(["voted", "index"], axis=1))
feature_names = X_transformed.columns.tolist()
feature_importances = best_model.feature_importances_

if len(feature_names) == len(feature_importances):
    ft_importance = pd.DataFrame({"Feature": feature_names, "Importance": feature_importances})
    ft_importance = ft_importance.sort_values(by="Importance", ascending=False)
    print("--- 최종 피처 중요도 상위 100개 ---")
    print(ft_importance.head(100))
else:
    print(f"매칭 실패: 피처명 {len(feature_names)}개 / 중요도 {len(feature_importances)}개")
    print("모델 내장 피처 리스트를 시도합니다...")
    ft_importance = pd.DataFrame(
        {"Feature": best_model.feature_names_, "Importance": best_model.feature_importances_}
    ).sort_values(by="Importance", ascending=False)
    print(ft_importance.head(50))

# [5] 이후 모델링에서 우선적으로 검토할 피처 후보 목록입니다.
FEATURES_TO_USE = [
    "education",
    "age_group",
    "race",
    "married",
    "familysize",
    "engnat",
    "gender",
    "religion",
    "urban",
    "QaE",
    "QbE",
    "QcE",
    "QdE",
    "QeE",
    "QfE",
    "QgE",
    "QhE",
    "QiE",
    "QjE",
    "QkE",
    "QlE",
    "QmE",
    "QnE",
    "QoE",
    "QpE",
    "QqE",
    "QrE",
    "QsE",
    "QtE",
    "tp01",
    "tp02",
    "tp03",
    "tp04",
    "tp05",
    "tp06",
    "tp07",
    "tp08",
    "tp09",
    "tp10",
    "QcA",
    "QrA",
    "QqA",
    "QpA",
    "QeA",
    "QdA",
    "QtA",
    "QjA",
    "QfA",
    "QhA",
]

print("FEATURES_TO_USE count:", len(FEATURES_TO_USE))
