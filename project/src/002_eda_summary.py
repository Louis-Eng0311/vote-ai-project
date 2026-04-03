"""
[002_eda_summary]

이 파일은 팀 프로젝트의 EDA 흐름을 기준으로,
전처리와 Feature Engineering으로 이어지는 핵심 판단을 정리하는 단계입니다.

이 파일에서 하는 일:
- Q_A 역채점과 mach_score 생성을 확인합니다.
- Q_E 이상치 처리와 로그 변환을 적용합니다.
- familysize와 age_group 정리 방향을 확인합니다.
- 범주형 변수 인코딩 시도를 정리합니다.

참고 자료:
- 발표 자료 `2조.pptx`
- notebooks/reference/01_EDA.ipynb
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# [1] 프로젝트 경로와 데이터 경로를 설정합니다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"


# [2] 시각화가 깨지지 않도록 기본 옵션을 설정합니다.
plt.rc('font', family='AppleGothic')
plt.rc('axes', unicode_minus=False)
pd.set_option('display.max_columns', None)

print("[002_eda_summary]")
print(f"DATA_PATH: {DATA_PATH}")

# [3] 원본 학습 데이터를 불러온 뒤 타깃과 index 컬럼을 정리합니다.
train = pd.read_csv(DATA_PATH / "train.csv")
train["voted"] = train["voted"].replace({1: 1, 2: 0})
train.drop("index", axis=1, inplace=True)

# [4] 설문 응답값(Q_A)과 응답시간(Q_E) 컬럼 목록을 정리합니다.
qa_cols = [f"Q{i}A" for i in "abcdefghijklmnopqrst"]
qe_cols = [f"Q{i}E" for i in "abcdefghijklmnopqrst"]

# [5] Q_A 문항의 상관 구조를 확인하고 역채점을 준비합니다.
plt.figure(figsize=(16, 6))
plt.subplot(1, 2, 1)
sns.heatmap(train[qa_cols].corr(), cmap="RdBu", center=0, cbar=False)
plt.title("Q_A 역채점 전 (혼란스러운 방향)")

# [6] 문항 방향을 통일한 뒤 평균값을 mach_score로 요약합니다.
correlations = train[qa_cols].corr()
reference_col = correlations.sum().idxmax()
to_flip = correlations[reference_col][correlations[reference_col] < 0].index.tolist()
for col in to_flip:
    train[col] = 6 - train[col]

plt.subplot(1, 2, 2)
sns.heatmap(train[qa_cols].corr(), cmap="RdBu", center=0, cbar=False)
plt.title("Q_A 역채점 후 (일관된 방향)")
plt.show()

train["mach_score"] = train[qa_cols].mean(axis=1)

# [7] Q_E 응답 시간은 clipping과 log 변환으로 분포를 안정화합니다.
plt.figure(figsize=(16, 6))
plt.subplot(1, 2, 1)
train[qe_cols].boxplot()
plt.yscale("log")
plt.title("Q_E 처리 전 (비정상적 극단치)")
plt.xticks(rotation=45)

for col in qe_cols:
    train[col] = train[col].clip(upper=train[col].quantile(0.99))
train[qe_cols] = np.log1p(train[qe_cols])

plt.subplot(1, 2, 2)
train[qe_cols].boxplot()
plt.title("Q_E 처리 후 (정상 범위 분포)")
plt.xticks(rotation=45)
plt.show()

# [8] familysize는 상위 1% 기준으로 잘라 이상치 영향을 줄입니다.
plt.figure(figsize=(16, 6))
plt.subplot(1, 2, 1)
sns.histplot(train["familysize"], bins=100, color="gray")
plt.title("FamilySize 처리 전 (극단치로 인한 비정상 분포)")

f_limit = train["familysize"].quantile(0.99)
train["familysize"] = train["familysize"].clip(upper=f_limit)

plt.subplot(1, 2, 2)
sns.histplot(train["familysize"], bins=int(f_limit) + 1, color="gray")
plt.axvline(f_limit, color="red", linestyle="--", linewidth=2, label=f"Top 1% ({f_limit})")
plt.title("FamilySize 분포와 상위 1% 경계선 (처리 후)")
plt.xlabel("가족 수 (Family Size)")
plt.ylabel("인원 수")
plt.legend()
plt.show()

# [9] age_group별 분포와 투표율을 비교해 정리 방향을 확인합니다.
age_map = {val: i for i, val in enumerate(sorted(train["age_group"].unique()))}
train["age_group"] = train["age_group"].map(age_map)

plt.figure(figsize=(12, 6))
ax1 = sns.countplot(data=train, x="age_group", palette="pastel", order=sorted(train["age_group"].unique()))
plt.title("연령대별 인원수 및 투표율(Mean) 분포 (최초 탐색)", fontsize=15)

ax2 = ax1.twinx()
age_voted_mean = train.groupby("age_group")["voted"].mean().reindex(sorted(train["age_group"].unique()))
sns.lineplot(x=range(len(age_voted_mean)), y=age_voted_mean.values, color="red", marker="o", linewidth=2, ax=ax2, label="투표율")
ax2.set_ylim(0, 1)
plt.show()

age_mach_comparison = train.groupby("age_group")["mach_score"].mean()
print("--- 연령대별 평균 mach_score 비교 ---")
print(age_mach_comparison)

train["age_group_cleaned"] = train["age_group"].replace({0: 6})
train["age_encoded"] = train["age_group_cleaned"].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6})

plt.figure(figsize=(10, 6))
final_trend = train.groupby("age_encoded")["voted"].mean()
sns.lineplot(x=final_trend.index, y=final_trend.values, marker="o", color="blue", linewidth=3)
plt.title("연령대 정제 후 투표율 트렌드 (Ordinal)", fontsize=14)
plt.xticks(ticks=[1, 2, 3, 4, 5, 6], labels=["10s", "20s", "30s", "40s", "50s", "60s+"])
plt.xlabel("인코딩된 연령대 (순서)")
plt.ylabel("평균 투표율")
plt.grid(True, axis="y", linestyle="--", alpha=0.7)
plt.show()

print("--- 0번 그룹(age_group=0) 상세 정보 ---")
age_0 = train[train["age_group"] == 0]
print(age_0["voted"].value_counts())
print("\n--- 0번 그룹 주요 변수 통계 ---")
print(age_0[["familysize", "mach_score"]].describe())


def apply_smoothed_target_encoding(df, target_col, encode_cols, m=10):
    df_encoded = df.copy()
    overall_mean = df[target_col].mean()

    for col in encode_cols:
        stats = df.groupby(col)[target_col].agg(["count", "mean"])
        smooth_values = (stats["count"] * stats["mean"] + m * overall_mean) / (stats["count"] + m)
        df_encoded[f"{col}_enc"] = df[col].map(smooth_values)
        print(f"{col}: {len(stats)}개 범주 인코딩 완료 (Smoothing m={m})")

    return df_encoded


# [10] 주요 범주형 변수에 smoothed target encoding을 적용합니다.
print("--- 범주형 변수 target encoding 적용 ---")
train["gender"] = train["gender"].map({"Male": 0, "Female": 1})
target_encode_list = ["race", "religion", "urban", "education", "hand", "married", "engnat"]
train = apply_smoothed_target_encoding(train, "voted", target_encode_list, m=10)

print("[002_eda_summary] completed")
