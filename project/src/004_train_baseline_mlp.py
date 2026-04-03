"""
이 파일은 EDA와 전처리 결과를 바탕으로,
가장 안정적인 baseline MLP 모델을 학습하는 단계입니다.

이 파일에서 하는 일:
- 학습/테스트 데이터를 불러옵니다.
- 불필요한 컬럼을 제거합니다.
- 범주형 변수를 더미 변수로 변환합니다.
- 수동 스케일링을 적용합니다.
- 반복 교차검증으로 MLP를 학습합니다.
- 최종 예측값을 평균내어 submission 파일을 생성합니다.

참고 자료:
- 발표 자료 `2조.pptx` 슬라이드 15, 16
- notebooks/reference/11_Standard_Base.ipynb
- notebooks/reference/experiments.md
- notebooks/reference/result.md
"""

from datetime import datetime
from pathlib import Path
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# [1] 프로젝트 경로와 결과 저장 경로를 설정합니다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw"
SUB_PATH = PROJECT_ROOT / "project" / "results"
SUB_PATH.mkdir(parents=True, exist_ok=True)

# [2] 재현성을 위해 random seed를 고정합니다.
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# [3] 실행 장치를 설정합니다. Mac 환경에서는 mps, 아니면 cpu를 사용합니다.
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# [4] baseline 입력에서 제외할 컬럼을 정의합니다.
drop_list = [
    "QaE", "QbE", "QcE", "QdE", "QeE", "QfE", "QgE", "QhE", "QiE", "QjE",
    "QkE", "QlE", "QmE", "QnE", "QoE", "QpE", "QqE", "QrE", "QsE", "QtE",
    "index", "hand",
]
replace_dict = {"education": str, "engnat": str, "married": str, "urban": str}

print("[004_train_baseline_mlp]")
print(f"DATA_PATH: {DATA_PATH}")
print(f"DEVICE: {DEVICE}")

# [5] 원본 학습/테스트 데이터를 불러옵니다.
train_data = pd.read_csv(DATA_PATH / "train.csv")
test_data = pd.read_csv(DATA_PATH / "test_x.csv")

# [6] familysize 이상치를 제거합니다.
train_data = train_data.drop(train_data[train_data.familysize > 50].index)

# [7] 입력과 타깃을 분리하고, baseline에 사용할 컬럼만 남깁니다.
train_y = train_data["voted"]
train_x = train_data.drop(drop_list + ["voted"], axis=1)
test_x = test_data.drop(drop_list, axis=1)

# [8] 범주형 컬럼을 문자열로 바꾼 뒤 더미 변수로 변환합니다.
train_x = train_x.astype(replace_dict)
test_x = test_x.astype(replace_dict)

train_x = pd.get_dummies(train_x)
test_x = pd.get_dummies(test_x)

# [9] 타깃을 모델 학습용 0/1 형식으로 변환합니다.
train_y = 2 - train_y.to_numpy()
train_x = train_x.to_numpy().astype(float)
test_x = test_x.to_numpy().astype(float)

# [10] 텐서로 변환합니다.
train_y_t = torch.tensor(train_y, dtype=torch.float32)
train_x_t = torch.tensor(train_x, dtype=torch.float32)
test_x_t = torch.tensor(test_x, dtype=torch.float32)

# [11] 도메인 기준으로 수동 스케일링을 적용합니다.
train_x_t[:, :20] = (train_x_t[:, :20] - 3.0) / 2.0
test_x_t[:, :20] = (test_x_t[:, :20] - 3.0) / 2.0

train_x_t[:, 20] = (train_x_t[:, 20] - 5.0) / 4.0
test_x_t[:, 20] = (test_x_t[:, 20] - 5.0) / 4.0

train_x_t[:, 21:31] = (train_x_t[:, 21:31] - 3.5) / 3.5
test_x_t[:, 21:31] = (test_x_t[:, 21:31] - 3.5) / 3.5

# [12] 반복 횟수, fold 수, epoch 수, batch size를 설정합니다.
test_len = len(test_x_t)
N_REPEAT = 5
N_SKFOLD = 7
N_EPOCH = 48
BATCH_SIZE = 72

LOADER_PARAM = {"batch_size": BATCH_SIZE, "num_workers": 0, "pin_memory": True}

# [13] fold별 예측을 누적할 배열을 준비합니다.
prediction = np.zeros((test_len, 1), dtype=np.float32)

# [14] 반복 교차검증을 수행합니다.
for repeat in range(N_REPEAT):
    skf = StratifiedKFold(n_splits=N_SKFOLD, random_state=repeat, shuffle=True)
    tot = 0.0

    for skfold, (train_idx, valid_idx) in enumerate(skf.split(train_x, train_y)):
        # [15] 학습/검증/테스트 DataLoader를 구성합니다.
        train_loader = DataLoader(
            TensorDataset(train_x_t[train_idx, :], train_y_t[train_idx]),
            shuffle=True,
            drop_last=True,
            **LOADER_PARAM,
        )
        valid_loader = DataLoader(
            TensorDataset(train_x_t[valid_idx, :], train_y_t[valid_idx]),
            shuffle=False,
            drop_last=False,
            **LOADER_PARAM,
        )
        test_loader = DataLoader(
            TensorDataset(test_x_t, torch.zeros((test_len,), dtype=torch.float32)),
            shuffle=False,
            drop_last=False,
            **LOADER_PARAM,
        )

        # [16] baseline MLP 모델 구조입니다. (91 -> 180 -> 32 -> 1)
        model = nn.Sequential(
            nn.Dropout(0.05),
            nn.Linear(91, 180, bias=False),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(180, 32, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        ).to(DEVICE)

        # [17] BCEWithLogitsLoss, AdamW, scheduler를 사용해 학습합니다.
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.20665], device=DEVICE))
        optimizer = optim.AdamW(model.parameters(), lr=5e-3, weight_decay=7.8e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=N_EPOCH // 6, eta_min=4e-4)

        prediction_t = np.zeros((test_len, 1), dtype=np.float32)
        loss_t = 1.0

        # [18] validation loss가 가장 낮은 시점의 test prediction을 저장합니다.
        for epoch in tqdm(range(N_EPOCH), desc=f"Repeat {repeat + 1} Fold {skfold + 1:02d}/{N_SKFOLD}"):
            model.train()
            for idx, (xx, yy) in enumerate(train_loader):
                optimizer.zero_grad()
                xx, yy = xx.to(DEVICE), yy.to(DEVICE)
                pred = model(xx).squeeze()
                loss = criterion(pred, yy)
                loss.backward()
                optimizer.step()
                scheduler.step(epoch + idx / len(train_loader))

            with torch.no_grad():
                model.eval()
                running_loss, running_count = 0.0, 0
                for xx, yy in valid_loader:
                    xx, yy = xx.to(DEVICE), yy.to(DEVICE)
                    pred = model(xx).squeeze()
                    loss = criterion(pred, yy)
                    running_loss += loss.item() * len(yy)
                    running_count += len(yy)

                if running_loss / running_count < loss_t:
                    loss_t = running_loss / running_count
                    for idx, (xx, _) in enumerate(test_loader):
                        xx = xx.to(DEVICE)
                        pred = (2.0 - torch.sigmoid(model(xx).detach().to("cpu"))).numpy()
                        prediction_t[BATCH_SIZE * idx : min(BATCH_SIZE * (idx + 1), len(prediction)), :] = pred[:, :].copy()

        prediction[:, :] += prediction_t[:, :].copy() / (N_REPEAT * N_SKFOLD)
        tot += loss_t

    print(f"Repeat {repeat + 1} Average Loss -> {tot / N_SKFOLD:6.4f}")

# [19] 최종 평균 prediction을 submission 형식으로 저장합니다.
df = pd.read_csv(DATA_PATH / "sample_submission.csv")
df.iloc[:, 1:] = prediction
output_name = SUB_PATH / f"{datetime.now().strftime('%m%d-%H%M')}.csv"
df.to_csv(output_name, index=False)
print("saved:", output_name)
