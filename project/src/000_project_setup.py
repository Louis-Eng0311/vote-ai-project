from pathlib import Path
import torch
import numpy as np
import pandas as pd
import optuna




# 버전 확인
print(f"PyTorch 버전: {torch.__version__}")
print(f"Pandas 버전: {pd.__version__}")
print(f"Optuna 버전: {optuna.__version__}")
print(f"M1 GPU 가속 가능 여부: {torch.backends.mps.is_available()}")
print(f"NumPy 버전: {np.__version__}") # PyTorch와 일부 라이브러리는 NumPy 2.x 환경에서 호환 이슈가 있을 수 있음

# PyTorch/Scikit-learn가 numpy 2. x대량 출동이 생김
tensor = torch.rand(3, 3).numpy()
print("텐서가 넘파이 배열로 정상 변환되었습니다.")

# 경로 설정
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"

print("DATA_PATH:", DATA_PATH)
train = pd.read_csv(DATA_PATH / "train.csv")
print("train shape:", train.shape)
