"""
[001_data_overview]

이 파일은 팀 프로젝트에서 사용한 원본 데이터를 가장 먼저 확인하는 단계입니다.

이 파일에서 하는 일:
- train/test 데이터 크기를 확인합니다.
- 타깃 분포와 컬럼 구조를 점검합니다.
- 결측 및 무응답 후보를 빠르게 확인합니다.

참고 자료:
- 발표 자료 `2조.pptx`
- notebooks/reference/01_EDA.ipynb
"""

from pathlib import Path
import pandas as pd


# [1] 프로젝트 경로와 데이터 경로를 설정합니다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"

print("[001_data_overview]")

# [2] 원본 학습/테스트 데이터를 불러옵니다.
train = pd.read_csv(DATA_PATH / "train.csv")
test = pd.read_csv(DATA_PATH / "test_x.csv")

# [3] 데이터 크기를 확인합니다.
print("train shape:", train.shape)
print("test shape:", test.shape)

# [4] 타깃 컬럼 voted의 실제 값을 확인합니다.
print("\n unique voted values:")
print(sorted(train["voted"].unique().tolist()))

# [5] train/test 컬럼 구조 차이를 확인합니다.
print("\n column difference:")
print("train only:", sorted(set(train.columns) - set(test.columns)))
print("test only:", sorted(set(test.columns) - set(train.columns)))

# [6] 전체 컬럼 목록을 확인합니다.
print("\n train columns:")
print(train.columns.tolist())

# [7] 타깃 분포를 확인합니다.
print("\n target distribution:")
print(train["voted"].value_counts(normalize=True))

# [8] 결측치가 많은 컬럼을 확인합니다.
print("\n missing values (top 20):")
print(train.isna().sum().sort_values(ascending=False).head(20))
