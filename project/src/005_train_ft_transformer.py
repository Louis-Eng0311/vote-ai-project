"""
[005_train_ft_transformer]

이 파일은 팀 프로젝트에서 수행한 FT-Transformer 실험 흐름을 정리한 파일입니다.

이 파일에서 하는 일:
- 범주형 / 수치형 입력을 분리합니다.
- FT-Transformer 입력 형식을 구성합니다.
- Optuna로 주요 하이퍼파라미터를 탐색합니다.
- validation AUC를 기준으로 성능을 비교합니다.

참고 자료:
- 발표 자료 `2조.pptx` 슬라이드 9, 11, 13
- notebooks/reference/03_FTTransformer_Optuna_v1.ipynb
- notebooks/reference/experiments.md

핵심 메시지:
- FT-Transformer가 초기 성능 향상에는 기여했지만
  최종 전략은 아니었다는 흐름을 보여주는 파일입니다.
"""

from pathlib import Path
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from rtdl_revisiting_models import FTTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"
SUB_PATH = PROJECT_ROOT / "project" / "results"
SUB_PATH.mkdir(parents=True, exist_ok=True)

SEED = 42


def seed_everything(seed):
    # [1] 재현성을 위해 시드를 고정합니다.
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


seed_everything(SEED)
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def preprocess_pipeline(train_path, test_path):
    # [2] 학습/테스트 데이터를 불러온 뒤 FT-Transformer 입력 형태로 정리합니다.
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train["voted"] = train["voted"].replace({2: 1, 1: 0})
    cat_cols = ["age_group", "race", "religion", "urban", "education", "hand", "married", "engnat", "gender"]

    def engineering(df):
        # [3] EDA에서 사용한 간단한 요약 피처와 이상치 처리를 반영합니다.
        qa_cols = [f"Q{i}A" for i in "abcdefghijklmnopqrst"]
        df["mach_score"] = df[qa_cols].mean(axis=1)

        qe_cols = [f"Q{i}E" for i in "abcdefghijklmnopqrst"]
        for col in qe_cols:
            df[col] = np.log1p(df[col].clip(upper=df[col].quantile(0.99)))
        df["familysize"] = df["familysize"].clip(upper=df["familysize"].quantile(0.99))
        return df

    train = engineering(train)
    test = engineering(test)

    # [4] 학습/테스트를 합쳐 같은 인코딩 기준을 적용합니다.
    all_df = pd.concat([train.drop(columns=["voted"]), test], axis=0).reset_index(drop=True)
    cat_cardinalities = []
    for col in cat_cols:
        le = LabelEncoder()
        all_df[col] = le.fit_transform(all_df[col].astype(str))
        cat_cardinalities.append(all_df[col].nunique())

    # [5] 범주형은 정수 인코딩, 수치형은 표준화하여 모델 입력을 만듭니다.
    train_cat = all_df.iloc[: len(train)][cat_cols].to_numpy()
    test_cat = all_df.iloc[len(train) :][cat_cols].to_numpy()
    num_cols = [
        col
        for col in train.columns
        if col not in cat_cols + ["voted", "index"] and pd.api.types.is_numeric_dtype(train[col])
    ]
    scaler = StandardScaler()
    train_num = scaler.fit_transform(train[num_cols].fillna(train[num_cols].mean()))
    test_num = scaler.transform(test[num_cols].fillna(train[num_cols].mean()))
    train_y = train["voted"].to_numpy()
    return train_num, train_cat, train_y, test_num, test_cat, cat_cardinalities


train_num, train_cat, train_y, test_num, test_cat, cardinalities = preprocess_pipeline(
    DATA_PATH / "train.csv", DATA_PATH / "test_x.csv"
)


def objective(trial):
    # [6] Optuna로 FT-Transformer 주요 하이퍼파라미터를 탐색합니다.
    lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [256, 512, 1024])
    n_blocks = trial.suggest_int("n_blocks", 2, 4)
    d_token = trial.suggest_categorical("d_token", [64, 128])
    attention_dropout = trial.suggest_float("attention_dropout", 0.1, 0.3)
    ffn_dropout = trial.suggest_float("ffn_dropout", 0.1, 0.3)
    residual_dropout = trial.suggest_float("residual_dropout", 0.0, 0.2)

    # [7] 5-fold 기준으로 validation AUC 평균을 계산합니다.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_auc = []

    for train_idx, val_idx in skf.split(train_num, train_y):
        x_num_train = torch.tensor(train_num[train_idx], dtype=torch.float32)
        x_cat_train = torch.tensor(train_cat[train_idx], dtype=torch.long)
        y_train = torch.tensor(train_y[train_idx], dtype=torch.float32).view(-1, 1)
        x_num_val = torch.tensor(train_num[val_idx], dtype=torch.float32).to(DEVICE)
        x_cat_val = torch.tensor(train_cat[val_idx], dtype=torch.long).to(DEVICE)
        y_val = train_y[val_idx]

        loader = DataLoader(TensorDataset(x_num_train, x_cat_train, y_train), batch_size=batch_size, shuffle=True)

        # [8] 범주형과 수치형을 함께 받는 FT-Transformer를 구성합니다.
        model = FTTransformer(
            n_cont_features=train_num.shape[1],
            cat_cardinalities=cardinalities,
            d_out=1,
            _is_default=False,
            n_blocks=n_blocks,
            d_block=d_token,
            attention_n_heads=8,
            ffn_d_hidden_multiplier=4 / 3,
            attention_dropout=attention_dropout,
            ffn_dropout=ffn_dropout,
            residual_dropout=residual_dropout,
        ).to(DEVICE)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

        # [9] 각 fold마다 짧은 epoch으로 학습한 뒤 validation AUC를 기록합니다.
        for _ in range(10):
            model.train()
            for xx_num, xx_cat, yy in loader:
                optimizer.zero_grad()
                pred = model(xx_num.to(DEVICE), xx_cat.to(DEVICE))
                loss = criterion(pred, yy.to(DEVICE))
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            model.eval()
            logits = model(x_num_val, x_cat_val).squeeze()
            probs = torch.sigmoid(logits).cpu().numpy()
            cv_auc.append(roc_auc_score(y_val, probs))

    return float(np.mean(cv_auc))


print("[005_train_ft_transformer]")
print(f"DEVICE: {DEVICE}")
# [10] Optuna 탐색을 시작하고 가장 높은 validation AUC 조합을 확인합니다.
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=15)
print(f"\nBest Validation AUC: {study.best_value:.4f}")
optuna.visualization.matplotlib.plot_optimization_history(study)
plt.show()
