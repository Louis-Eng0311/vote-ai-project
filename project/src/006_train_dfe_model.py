"""
[006_train_dfe_model]

이 파일은 설문 원문항을 그대로 사용하는 대신,
심리 패턴을 요약한 파생 피처를 만들어 DFE 기반 모델을 학습하는 단계입니다.

이 파일에서 하는 일:
1. 학습/테스트 데이터를 불러옵니다.
2. 명백한 이상치와 비정상 응답을 제거합니다.
3. Q_A 역채점, Q_E 정리, 파생 심리 피처를 생성합니다.
4. DFE 입력을 기준으로 MLP 모델을 반복 교차검증으로 학습합니다.
5. OOF 예측값과 최종 submission 파일을 저장합니다.

참고 자료:
- 발표 자료 `2조.pptx` 슬라이드 18, 19
- notebooks/reference/24_Deep_Feature_Engineering_v1.ipynb
- notebooks/reference/25_Refined_Deep_Feature_Engineering.ipynb
- notebooks/reference/result.md 의 m7 / DFE 설명
"""

from pathlib import Path
import gc
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"
OOF_PATH = PROJECT_ROOT / "project" / "results" / "oof_data"
SUB_PATH = PROJECT_ROOT / "project" / "results" / "submissions"
OOF_PATH.mkdir(parents=True, exist_ok=True)
SUB_PATH.mkdir(parents=True, exist_ok=True)

# [1] 재현에 필요한 경로, 장치, 시드를 먼저 고정합니다.
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True

# [2] 원본 학습/테스트 데이터를 불러오고, 명백한 이상치를 먼저 제거합니다.
train_df = pd.read_csv(DATA_PATH / "train.csv")
test_df = pd.read_csv(DATA_PATH / "test_x.csv")

train_df = train_df[train_df["familysize"] <= 50]
a_cols = [col for col in train_df.columns if col.endswith("A") and col.startswith("Q")]
train_df = train_df[train_df[a_cols].std(axis=1) > 0]


def apply_deep_fe(df):
    # [3] 응답시간, 성격 문항, tp 컬럼을 기준으로 DFE용 파생 피처를 만듭니다.
    e_cols = [col for col in df.columns if col.endswith("E")]
    tp_cols = [f"tp{i:02d}" for i in range(1, 11)]
    reverse_cols = ["QaA", "QdA", "QeA", "QfA", "QgA", "QiA", "QkA", "QnA", "QqA", "QrA", "QtA"]

    # [4] Q_E 응답시간은 상위 극단값을 자르고 하한을 두어 분포를 안정화합니다.
    for col in e_cols:
        limit = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=25, upper=limit)

    # [5] 방향이 반대인 Q_A 문항은 역채점하여 같은 방향으로 맞춥니다.
    for col in a_cols:
        if col in reverse_cols:
            df[col + "_rev"] = 6 - df[col]
        else:
            df[col + "_rev"] = df[col]
    rev_a_cols = [col + "_rev" for col in a_cols]

    # [6] 발표 흐름에서 사용한 심리 요약 피처를 생성합니다.
    views_cols = ["QcA_rev", "QfA_rev", "QgA_rev", "QjA_rev", "QlA_rev", "QqA_rev"]
    df["Views_Score"] = df[views_cols].mean(axis=1)
    tactics_cols = ["QaA_rev", "QbA_rev", "QdA_rev", "QeA_rev", "QiA_rev", "QmA_rev", "QnA_rev", "QoA_rev", "QsA_rev", "QtA_rev"]
    df["Tactics_Score"] = df[tactics_cols].mean(axis=1)
    df["Conflict_Index"] = np.abs(df["QqA_rev"] - df["QcA_rev"])

    # [7] 총 응답시간 대비 문항별 비율과 요약 통계를 추가합니다.
    df["Total_E_Time"] = df[e_cols].sum(axis=1)
    for col in e_cols:
        df[f"{col}_Relative"] = df[col] / (df["Total_E_Time"] + 1e-7)

    df["E_Mean"] = df[e_cols].mean(axis=1)
    df["E_Std"] = df[e_cols].std(axis=1)
    df["TP_Mean"] = df[tp_cols].mean(axis=1)

    # [8] 원본 세부 문항 대신 파생 피처 중심 입력을 만들고 범주형은 더미화합니다.
    drop_list = e_cols + ["index", "hand"] + rev_a_cols + ["Total_E_Time"]
    if "voted" in df.columns:
        drop_list.append("voted")

    cat_cols = ["education", "urban", "gender", "engnat", "married"]
    df[cat_cols] = df[cat_cols].astype(str)
    res = df.drop(drop_list, axis=1)
    return pd.get_dummies(res)


# [9] train/test에 같은 DFE 규칙을 적용한 뒤 컬럼을 정렬합니다.
train_x = apply_deep_fe(train_df)
test_x = apply_deep_fe(test_df)
test_x = test_x.reindex(columns=train_x.columns, fill_value=0)

# [10] 모델 입력용 텐서로 변환하고 표준화합니다.
train_y = (2 - train_df["voted"].to_numpy()).astype(np.float32)
train_x_t = torch.tensor(train_x.to_numpy().astype(np.float32))
test_x_t = torch.tensor(test_x.to_numpy().astype(np.float32))

mean = train_x_t.mean(dim=0)
std = train_x_t.std(dim=0) + 1e-7
train_x_std = (train_x_t - mean) / std
test_x_std = (test_x_t - mean) / std


class M6_DeepMLP(nn.Module):
    # [11] DFE 입력을 받는 기본 MLP 구조입니다.
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 288), nn.BatchNorm1d(288), nn.LeakyReLU(), nn.Dropout(0.4),
            nn.Linear(288, 64), nn.BatchNorm1d(64), nn.LeakyReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def run_m6_process():
    # [12] 반복 교차검증으로 OOF와 테스트 예측을 안정적으로 만듭니다.
    n_repeat, n_skfold, n_epoch, batch_size = 5, 7, 60, 72
    oof_preds = np.zeros(len(train_x_std))
    test_preds = np.zeros(len(test_x_std))

    for r in range(n_repeat):
        skf = StratifiedKFold(n_splits=n_skfold, random_state=42 + r, shuffle=True)
        for f, (t_idx, v_idx) in enumerate(skf.split(train_x_std, train_y)):
            t_loader = DataLoader(TensorDataset(train_x_std[t_idx], torch.tensor(train_y[t_idx])), batch_size=batch_size, shuffle=True, drop_last=True)
            v_loader = DataLoader(TensorDataset(train_x_std[v_idx]), batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(TensorDataset(test_x_std), batch_size=batch_size, shuffle=False)

            model = M6_DeepMLP(train_x_std.shape[1]).to(DEVICE)
            optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
            criterion = nn.BCEWithLogitsLoss()

            # [13] 각 fold에서 가장 높은 validation AUC를 기준으로 예측값을 저장합니다.
            best_auc = 0
            best_v = None
            best_test = None
            for _ in range(n_epoch):
                model.train()
                for xx, yy in t_loader:
                    optimizer.zero_grad()
                    criterion(model(xx.to(DEVICE)).view(-1), yy.to(DEVICE)).backward()
                    optimizer.step()

                model.eval()
                v_p = []
                with torch.no_grad():
                    for vx in v_loader:
                        v_p.extend(torch.sigmoid(model(vx[0].to(DEVICE)).view(-1)).cpu().numpy())

                auc = roc_auc_score(train_y[v_idx], v_p)
                if auc > best_auc:
                    best_auc = auc
                    best_v = v_p
                    t_p = []
                    with torch.no_grad():
                        for tx in test_loader:
                            t_p.extend(torch.sigmoid(model(tx[0].to(DEVICE)).view(-1)).cpu().numpy())
                    best_test = t_p

            oof_preds[v_idx] += np.array(best_v) / n_repeat
            test_preds += np.array(best_test) / (n_repeat * n_skfold)
            print(f"R{r} F{f} | Best AUC: {best_auc:.5f}")
            del model
            gc.collect()

    final_auc = roc_auc_score(train_y, oof_preds)
    print(f"\n[m6 결과] 최종 OOF AUC: {final_auc:.5f}")
    np.save(OOF_PATH / f"exp24_m6_DFE_AUC_{final_auc:.5f}.npy", oof_preds)
    sub = pd.read_csv(DATA_PATH / "sample_submission.csv")
    sub["voted"] = test_preds
    sub.to_csv(SUB_PATH / "m6_DeepFE_test_preds.csv", index=False)


# [14] 실행 환경을 출력한 뒤 전체 학습 과정을 시작합니다.
print("[006_train_dfe_model]")
print(f"DEVICE: {DEVICE}")
run_m6_process()
