"""
[007_ensemble_rank_average]

이 파일은 여러 모델의 OOF와 제출 결과를 정렬한 뒤,
최종 앙상블 점수를 계산하여 submission을 만드는 단계입니다.

이 파일에서 하는 일:
- OOF 예측값을 정렬합니다.
- 모델 방향성을 보정합니다.
- rank averaging을 적용합니다.
- arithmetic / geometric / power mean을 비교합니다.
- 최종 submission 파일을 생성합니다.

참고 자료:
- 발표 자료 `2조.pptx` 슬라이드 19, 20
- notebooks/reference/17_OOF_Generation_m1_m2_m4.ipynb
- notebooks/reference/45_The_Grand_Trinity.ipynb
- notebooks/reference/47_Golden_Trinity.ipynb
- notebooks/reference/48_final_Geometric_Mean.ipynb
- notebooks/reference/result.md

핵심 메시지:
- 단일 모델 최고점이 아니라,
  역할이 다른 모델의 앙상블이 최종 성능을 만들었다는 점입니다.
"""

from pathlib import Path

import numpy as np
import os
import pandas as pd
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"
RESULT_ROOT = PROJECT_ROOT / "project" / "results"
NPY_PATH = RESULT_ROOT / "oof_data"
SUB_PATH = RESULT_ROOT / "submissions"

print("[007_ensemble_rank_average]")

# [1] 비교할 OOF 예측 파일 이름을 지정합니다.
npy_m1 = "exp11_sota_AUC_0.77212.npy"
npy_m2 = "exp12_auc_AUC_0.77233.npy"
npy_m7 = "exp25_m7_Refined_AUC_0.77375.npy"

# [2] 원본 학습 데이터 기준으로 앙상블 평가용 정답 구간을 맞춥니다.
train = pd.read_csv(os.path.join(DATA_PATH, "train.csv"))
mask_family = train["familysize"] <= 50
a_cols = [col for col in train.columns if col.endswith("A") and col.startswith("Q")]

# [3] OOF 예측값을 불러옵니다.
p1 = np.load(os.path.join(NPY_PATH, npy_m1)).ravel()
p2 = np.load(os.path.join(NPY_PATH, npy_m2)).ravel()
p7 = np.load(os.path.join(NPY_PATH, npy_m7)).ravel()

df_family_filtered = train[mask_family]
mask_final_sync = df_family_filtered[a_cols].std(axis=1) > 0

p1 = p1[mask_final_sync.values]
p2 = p2[mask_final_sync.values]
y_true = train[mask_family][mask_final_sync]["voted"].values


def check_flip(pred, true):
    # [4] AUC가 0.5보다 낮으면 방향이 뒤집힌 것으로 보고 자동 반전합니다.
    score = roc_auc_score(true, pred)
    return (1 - pred) if score < 0.5 else pred


# [5] 각 모델의 방향을 맞춘 뒤 rank 기반 점수로 변환합니다.
p1 = check_flip(p1, y_true)
p2 = check_flip(p2, y_true)
p7 = check_flip(p7, y_true)

r1 = pd.Series(p1).rank(pct=True)
r2 = pd.Series(p2).rank(pct=True)
r7 = pd.Series(p7).rank(pct=True)

w1, w2, w7 = 0.33, 0.33, 0.34

# [6] 여러 평균 방식을 비교해 어떤 앙상블 방식이 더 안정적인지 확인합니다.
score_arith = (r1 * w1) + (r2 * w2) + (r7 * w7)
auc_arith = roc_auc_score(y_true, score_arith)

score_geo = (r1 ** w1) * (r2 ** w2) * (r7 ** w7)
auc_geo = roc_auc_score(y_true, score_geo)

score_power = (w1 * (r1 ** 2)) + (w2 * (r2 ** 2)) + (w7 * (r7 ** 2))
auc_power = roc_auc_score(y_true, score_power)

print("=" * 40)
print(f"1. 산술 평균 (Arithmetic): {auc_arith:.6f}")
print(f"2. 기하 평균 (Geometric) : {auc_geo:.6f}")
print(f"3. 제곱 평균 (Power Mean): {auc_power:.6f}")
print("=" * 40)

if max(auc_arith, auc_geo, auc_power) == auc_arith:
    print("추천: 기존 산술 평균 (Arithmetic)")
elif max(auc_arith, auc_geo, auc_power) == auc_geo:
    print("추천: 기하 평균 (Geometric) - 의견 일치 강화")
else:
    print("추천: 제곱 평균 (Power Mean) - 상위권 변별력 강화")

METHOD = "geometric"
sample_sub = pd.read_csv(os.path.join(DATA_PATH, "sample_submission.csv"))


def load_and_align(filename):
    # [7] 제출 파일 인덱스를 sample_submission 기준으로 다시 맞춥니다.
    df = pd.read_csv(os.path.join(SUB_PATH, filename))
    if "index" in df.columns:
        df = df.set_index("index").reindex(sample_sub["index"]).reset_index()
    elif "id" in df.columns:
        df = df.set_index("id").reindex(sample_sub["id"]).reset_index()
    return df["voted"].values


print(">>> 데이터 로딩 중...")
s1 = load_and_align("0130-1923.csv")
s2 = load_and_align("Pure_0781_AUC_0.77322.csv")
s7 = load_and_align("m7_Refined_test_preds.csv")

# [8] 제출 파일도 rank로 변환한 뒤 최종 앙상블 점수를 계산합니다.
if np.corrcoef(s1, s7)[0, 1] < 0:
    print(">>> m7 역방향 감지 -> 자동 반전 적용")
    r7_raw = 1.0 - pd.Series(s7).rank(pct=True)
else:
    r7_raw = pd.Series(s7).rank(pct=True)

r1 = pd.Series(s1).rank(pct=True)
r2 = pd.Series(s2).rank(pct=True)
r7 = r7_raw

w1, w2, w7 = 0.33, 0.33, 0.34

print(">>> [GEOMETRIC MEAN] 방식으로 앙상블 생성 중...")
final_score = (r1 ** w1) * (r2 ** w2) * (r7 ** w7)

# [9] 최종 rank를 기준으로 기준 모델 분포에 다시 매핑하여 제출값을 만듭니다.
m1_sorted = np.sort(s1)
indices = final_score.rank(method="first").astype(int).values - 1
final_voted = m1_sorted[indices]

# [10] 최종 submission 파일을 저장합니다.
submission = sample_sub.copy()
submission["voted"] = final_voted
output_name = os.path.join(SUB_PATH, "48_FINAL_GEOMETRIC_SHOT.csv")
submission.to_csv(output_name, index=False)

print("-" * 30)
print(f"파일 생성 완료: {output_name}")
print("전략: 기하 평균 (Geometric Mean)")
print("근거: 로컬 시뮬레이션 1위 (0.773635)")
print("목표: Noise Filtering 효과를 통한 0.7817+ 돌파")
print("-" * 30)
