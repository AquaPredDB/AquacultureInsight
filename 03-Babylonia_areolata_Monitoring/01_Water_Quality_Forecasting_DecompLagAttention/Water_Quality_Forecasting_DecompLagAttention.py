
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

from matplotlib import pyplot as plt


# ============================================================
# 0. 基础设置
# ============================================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print(f"当前使用设备: {device}")


seed = 42

np.random.seed(seed)
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ============================================================
# 模型名称和保存路径
# ============================================================

model_name = "DecompLagAttention_MultiScale_3_9_17_25_MIMO"

run_dir = Path("runs") / model_name

ckpt_dir = run_dir / "checkpoint"
result_dir = run_dir / "results"
image_dir = run_dir / "images"
pred_dir = result_dir / "predictions"

ckpt_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)
image_dir.mkdir(parents=True, exist_ok=True)
pred_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. 参数
# ============================================================

file_path = r'data\data7.csv'


# ------------------------------------------------------------
# 统一预测任务
# ------------------------------------------------------------

w = 48

length_size = 48

sample_interval_min = 5


# ------------------------------------------------------------
# 统一训练参数
# ------------------------------------------------------------

n_epochs = 150

batch_size = 256

learning_rate = 1e-4


# ------------------------------------------------------------
# 数据划分
# ------------------------------------------------------------

train_ratio = 0.7

val_ratio = 0.2

test_ratio = 0.1


# ------------------------------------------------------------
# 模型自身参数
# ------------------------------------------------------------

d_model = 32

n_heads = 2

num_layers = 2

dropout = 0.1


# ------------------------------------------------------------
# 多尺度分解窗口
# ------------------------------------------------------------

decomp_kernels = [3, 9, 17, 25]


# ============================================================
# 2. 数据读取
# ============================================================

def read_csv_with_fallback(path):

    encodings = [
        'utf-8',
        'gbk',
        'gb18030',
        'latin1'
    ]

    for enc in encodings:

        try:

            df = pd.read_csv(
                path,
                encoding=enc
            )

            print(
                f"CSV读取成功，使用编码: {enc}"
            )

            return df

        except UnicodeDecodeError:

            continue

    raise ValueError(
        "CSV读取失败，请检查文件编码"
    )


data_raw = read_csv_with_fallback(
    file_path
)


# ============================================================
# 3. 数据预处理
# ============================================================



data = data_raw.iloc[:, 1:].copy()


data = data.apply(
    pd.to_numeric,
    errors='coerce'
)


data = data.replace(
    [np.inf, -np.inf],
    np.nan
)


print(
    "\n原始数据各变量缺失值数量："
)

print(
    data.isna().sum()
)




data = data.interpolate(
    method='linear',
    axis=0,
    limit_area='inside'
)


# ============================================================
# 4. 时间划分位置
# ============================================================

total_len = len(
    data
)


train_end = int(
    total_len
    *
    train_ratio
)


val_end = (
    train_end
    +
    int(
        total_len
        *
        val_ratio
    )
)


if data.isna().sum().sum() > 0:

    print(
        "\n仍存在NaN的变量："
    )

    print(
        data.isna().sum()[
            data.isna().sum() > 0
        ]
    )

    raise ValueError(
        "数据中仍存在NaN，"
        "请检查首尾缺失值或未处理的长时间数据中断；"
        "本脚本仅对序列内部缺失值进行线性插值。"
    )


# ============================================================
# 5. 定义输入变量与预测变量
# ============================================================

feature_names = list(
    data.columns
)


target_names = list(
    data.columns
)


n_features = len(
    feature_names
)


n_targets = len(
    target_names
)


target_indices = [

    data.columns.get_loc(
        name
    )

    for name in target_names
]


print(
    "\n=============================="
)

print(
    "Decomp-LagAttention MIMO预测任务"
)

print(
    "=============================="
)


print(
    f"输入变量数: {n_features}"
)


print(
    f"输出变量数: {n_targets}"
)


print(
    f"输入变量: {feature_names}"
)


print(
    f"预测变量: {target_names}"
)


print(
    f"\n历史窗口: "
    f"{w}步 "
    f"({w * sample_interval_min} min)"
)


print(
    f"预测窗口: "
    f"{length_size}步 "
    f"({length_size * sample_interval_min} min)"
)


# ============================================================
# 6. Train / Validation / Test
# ============================================================

data_train_raw = data.iloc[
    :train_end,
    :
].copy()


data_val_raw = data.iloc[
    train_end:val_end,
    :
].copy()


data_test_raw = data.iloc[
    val_end:,
    :
].copy()


print(
    f"\n训练集长度: "
    f"{len(data_train_raw)}"
)


print(
    f"验证集长度: "
    f"{len(data_val_raw)}"
)


print(
    f"测试集长度: "
    f"{len(data_test_raw)}"
)


# ============================================================
# 7. MinMax归一化
# ============================================================

scaler = MinMaxScaler()


data_train = scaler.fit_transform(
    data_train_raw
)


data_val = scaler.transform(
    data_val_raw
)


data_test = scaler.transform(
    data_test_raw
)


target_min = scaler.data_min_[
    target_indices
]


target_max = scaler.data_max_[
    target_indices
]


print(
    "\n归一化完成。"
)


# ============================================================
# 8. 构建 MIMO 序列
# ============================================================

def build_sequences(
    data_array,
    w,
    length_size,
    target_indices
):

    """
    X:
        [w, n_features]

    Y:
        [length_size, n_targets]
    """

    sequences = []


    max_start = (
        len(data_array)
        -
        w
        -
        length_size
        +
        1
    )


    for i in range(
        max_start
    ):

        seq_x = data_array[
            i:i + w,
            :
        ]


        seq_y = data_array[
            i + w:
            i + w + length_size,
            target_indices
        ]


        sequences.append(
            (
                seq_x,
                seq_y
            )
        )


    if len(sequences) == 0:

        raise ValueError(

            f"样本数不足："
            f"当前数据长度={len(data_array)}，"
            f"至少需要 "
            f"{w + length_size}"
        )


    return sequences


# ============================================================
# Train
# ============================================================

train_seq = build_sequences(

    data_train,

    w,

    length_size,

    target_indices
)


# ============================================================
# Validation
# ============================================================

val_data_with_history = np.vstack(
    [
        data_train[-w:],
        data_val
    ]
)


val_seq = build_sequences(

    val_data_with_history,

    w,

    length_size,

    target_indices
)


# ============================================================
# Test
# ============================================================

test_data_with_history = np.vstack(
    [
        data_val[-w:],
        data_test
    ]
)


test_seq = build_sequences(

    test_data_with_history,

    w,

    length_size,

    target_indices
)


print(
    f"\n训练样本数: "
    f"{len(train_seq)}"
)


print(
    f"验证样本数: "
    f"{len(val_seq)}"
)


print(
    f"测试样本数: "
    f"{len(test_seq)}"
)


# ============================================================
# 9. DataLoader
# ============================================================

def create_dataloader(
    sequences,
    batch_size,
    shuffle=True
):

    X = np.array(

        [
            x
            for x, y in sequences
        ],

        dtype=np.float32
    )


    y = np.array(

        [
            y
            for x, y in sequences
        ],

        dtype=np.float32
    )


    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )


    y_tensor = torch.tensor(
        y,
        dtype=torch.float32
    )


    dataset = torch.utils.data.TensorDataset(
        X_tensor,
        y_tensor
    )


    return torch.utils.data.DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=shuffle
    )


train_loader = create_dataloader(

    train_seq,

    batch_size,

    shuffle=True
)


val_loader = create_dataloader(

    val_seq,

    batch_size,

    shuffle=False
)


test_loader = create_dataloader(

    test_seq,

    batch_size,

    shuffle=False
)


# ------------------------------------------------------------
# Shape检查
# ------------------------------------------------------------

X_check, y_check = next(
    iter(train_loader)
)


print(
    "\n=============================="
)

print(
    "数据维度检查"
)

print(
    "=============================="
)


print(
    f"X shape: "
    f"{X_check.shape}"
)


print(
    f"y shape: "
    f"{y_check.shape}"
)


# ============================================================
# 10. Multi-Scale Series Decomposition
# ============================================================

class MultiScaleDecomp(nn.Module):

    """
    多尺度趋势—波动分解

    输入:
        [B,L,D]

    输出:
        trend [B,L,D]
        fluct [B,L,D]
    """

    def __init__(
        self,
        kernels=(3, 9, 17, 25),
        d_model=32
    ):

        super().__init__()

        self.pools = nn.ModuleList(
            [
                nn.AvgPool1d(
                    kernel_size,
                    stride=1,
                    padding=kernel_size // 2
                )
                for kernel_size in kernels
            ]
        )

        self.fusion = nn.Linear(
            len(kernels) * d_model,
            d_model
        )


    def forward(
        self,
        x
    ):

        x_t = x.transpose(
            1,
            2
        )


        trends = [

            pool(
                x_t
            ).transpose(
                1,
                2
            )

            for pool in self.pools
        ]


        multi_scale_trend = torch.cat(
            trends,
            dim=-1
        )


        trend = self.fusion(
            multi_scale_trend
        )


        fluct = (
            x
            -
            trend
        )


        return (
            trend,
            fluct
        )


# ============================================================
# 11. Lag-Aware Attention
# ============================================================

class LagAwareAttention(nn.Module):

    """
    Lag-Aware Self Attention

    输入:
        [B,L,D]

    输出:
        [B,L,D]
    """

    def __init__(
        self,
        d_model,
        n_heads,
        seq_len
    ):

        super().__init__()


        self.attn = nn.MultiheadAttention(

            embed_dim=d_model,

            num_heads=n_heads,

            batch_first=True
        )


        self.time_bias = nn.Parameter(

            torch.zeros(
                seq_len,
                seq_len
            )
        )


        self.norm = nn.LayerNorm(
            d_model
        )


    def forward(
        self,
        x
    ):

        B, L, D = x.shape


        lag_bias = self.time_bias[
            :L,
            :L
        ]


        x2, _ = self.attn(

            x,
            x,
            x,

            attn_mask=lag_bias
        )


        x = self.norm(
            x + x2
        )


        return x


# ============================================================
# 12. Decomp-LagAttention
#     + Single-Layer Transformer Decoder
# ============================================================

class DecompLagAttentionTransformer(nn.Module):

    """
    Decomposition
    + Lag-Aware Attention Encoder
    + Single-Layer Transformer Decoder
    + MIMO

    输入:
        [B,L,F]

    输出:
        [B,H,C]
    """

    def __init__(
        self,
        n_features,
        length_size,
        n_targets,
        d_model,
        n_heads,
        num_layers,
        seq_len,
        decomp_kernels=(3, 9, 17, 25),
        dropout=0.1
    ):

        super().__init__()


        self.length_size = (
            length_size
        )


        self.n_targets = (
            n_targets
        )


        # ====================================================
        # 1. Input Projection
        #
        # F -> D
        # ====================================================

        self.input_proj = nn.Linear(

            n_features,

            d_model
        )


        # ====================================================
        # 2. Multi-Scale Series Decomposition
        # ====================================================

        self.decomp = MultiScaleDecomp(

            kernels=decomp_kernels,

            d_model=d_model
        )


        # ====================================================
        # 3. Trend Lag-Aware Attention
        # ====================================================

        self.trend_layers = nn.ModuleList(
            [

                LagAwareAttention(

                    d_model=d_model,

                    n_heads=n_heads,

                    seq_len=seq_len
                )

                for _ in range(
                    num_layers
                )
            ]
        )


        # ====================================================
        # 4. Fluctuation Lag-Aware Attention
        # ====================================================

        self.fluct_layers = nn.ModuleList(
            [

                LagAwareAttention(

                    d_model=d_model,

                    n_heads=n_heads,

                    seq_len=seq_len
                )

                for _ in range(
                    num_layers
                )
            ]
        )


        # ====================================================
        # 5. Transformer Decoder
        #
        # Trend:
        #     [B,L,D]
        #
        # Fluct:
        #     [B,L,D]
        #
        # Concat:
        #     [B,L,2D]
        #
        # 因此 Decoder 的 d_model = 2D
        # ====================================================

        self.decoder_d_model = (
            d_model
            *
            2
        )


        # ----------------------------------------------------
        # Future Query Embedding
        #
        # 每个未来预测步对应一个可学习Query
        #
        # [1,H,2D]
        # ----------------------------------------------------

        self.future_queries = nn.Parameter(

            torch.randn(

                1,

                length_size,

                self.decoder_d_model

            )

            *

            0.02
        )


        # ----------------------------------------------------
        # 单层经典 Transformer Decoder
        #
        # 包含：
        #
        # 1. Self-Attention
        # 2. Cross-Attention
        # 3. Feed Forward Network
        # 4. Residual + LayerNorm
        # ----------------------------------------------------

        decoder_layer = nn.TransformerDecoderLayer(

            d_model=self.decoder_d_model,

            nhead=n_heads,

            dim_feedforward=(
                self.decoder_d_model
                *
                4
            ),

            dropout=dropout,

            activation='gelu',

            batch_first=True
        )


        self.decoder = nn.TransformerDecoder(

            decoder_layer,

            num_layers=1
        )


        # ====================================================
        # 6. Prediction Projection
        #
        # 原模型：
        #
        # [B,2D]
        #     ↓
        # Linear
        #     ↓
        # [B,H*C]
        #
        #
        # 当前：
        #
        # Decoder:
        # [B,H,2D]
        #
        #     ↓
        #
        # Linear(2D -> C)
        #
        #     ↓
        #
        # [B,H,C]
        # ====================================================

        self.fc_out = nn.Linear(

            self.decoder_d_model,

            n_targets
        )


    def forward(
        self,
        x
    ):

        # ====================================================
        # Input Projection
        #
        # [B,L,F]
        #    ↓
        # [B,L,D]
        # ====================================================

        x_proj = self.input_proj(
            x
        )


        # ====================================================
        # Multi-Scale Decomposition
        # ====================================================

        trend, fluct = self.decomp(
            x_proj
        )


        # ====================================================
        # Trend Encoder
        # ====================================================

        for layer in self.trend_layers:

            trend = layer(
                trend
            )


        # ====================================================
        # Fluctuation Encoder
        # ====================================================

        for layer in self.fluct_layers:

            fluct = layer(
                fluct
            )


        # ====================================================
        # Encoder Memory
        #
        # 原代码：
        #
        # trend_feat = trend[:, -1, :]
        # fluct_feat = fluct[:, -1, :]
        #
        # 这里取消只取最后时刻。
        #
        # 保留完整历史序列。
        #
        # Trend:
        #     [B,L,D]
        #
        # Fluct:
        #     [B,L,D]
        #
        # Concat:
        #     [B,L,2D]
        # ====================================================

        memory = torch.cat(

            [
                trend,
                fluct
            ],

            dim=-1
        )


        # ====================================================
        # Future Query
        #
        # [1,H,2D]
        #
        #      ↓ expand
        #
        # [B,H,2D]
        # ====================================================

        future_query = self.future_queries.expand(

            x.size(0),

            -1,

            -1
        )


        # ====================================================
        # Transformer Decoder
        #
        # tgt:
        #     Future Query
        #     [B,H,2D]
        #
        # memory:
        #     Historical Encoder Features
        #     [B,L,2D]
        #
        #
        # 输出:
        #     [B,H,2D]
        # ====================================================

        decoder_out = self.decoder(

            tgt=future_query,

            memory=memory
        )


        # ====================================================
        # Output Projection
        #
        # [B,H,2D]
        #
        #     ↓
        #
        # [B,H,C]
        # ====================================================

        out = self.fc_out(
            decoder_out
        )


        return out


# ============================================================
# 13. 初始化模型
# ============================================================

model = DecompLagAttentionTransformer(

    n_features=n_features,

    length_size=length_size,

    n_targets=n_targets,

    d_model=d_model,

    n_heads=n_heads,

    num_layers=num_layers,

    seq_len=w,

    decomp_kernels=decomp_kernels,

    dropout=dropout

).to(device)


print(
    "\n=============================="
)

print(
    "Decomp-LagAttention "
    "+ Single-Layer Transformer Decoder "
    "MIMO模型"
)

print(
    "=============================="
)


print(
    model
)


# ------------------------------------------------------------
# 输出Shape检查
# ------------------------------------------------------------

with torch.no_grad():

    output_check = model(

        X_check.to(
            device
        )
    )


print(
    f"\n模型输出shape: "
    f"{output_check.shape}"
)


# 正确输出：
#
# [B,48,n_targets]


# ============================================================
# 14. 训练
# ============================================================

criterion = nn.MSELoss()


optimizer = optim.Adam(

    model.parameters(),

    lr=learning_rate
)


best_val_loss = float(
    'inf'
)


best_path = (
    ckpt_dir
    /
    "best.pt"
)


train_log = []


for epoch in range(
    n_epochs
):


    # ========================================================
    # Train
    # ========================================================

    model.train()


    train_loss_sum = 0.0

    train_num = 0


    for (
        X_batch,
        y_batch
    ) in train_loader:


        X_batch = X_batch.to(
            device
        )


        y_batch = y_batch.to(
            device
        )


        optimizer.zero_grad()


        pred = model(
            X_batch
        )


        loss = criterion(
            pred,
            y_batch
        )


        if torch.isnan(
            loss
        ):

            raise ValueError(
                "训练中出现NaN，"
                "请检查数据或模型结构。"
            )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=1.0
        )


        optimizer.step()


        bs = X_batch.size(
            0
        )


        train_loss_sum += (
            loss.item()
            *
            bs
        )


        train_num += (
            bs
        )


    avg_train_loss = (

        train_loss_sum
        /
        train_num
    )


    # ========================================================
    # Validation
    # ========================================================

    model.eval()


    val_loss_sum = 0.0

    val_num = 0


    with torch.no_grad():


        for (
            X_val,
            y_val
        ) in val_loader:


            X_val = X_val.to(
                device
            )


            y_val = y_val.to(
                device
            )


            pred_val = model(
                X_val
            )


            val_loss = criterion(
                pred_val,
                y_val
            )


            bs = X_val.size(
                0
            )


            val_loss_sum += (
                val_loss.item()
                *
                bs
            )


            val_num += (
                bs
            )


    avg_val_loss = (

        val_loss_sum
        /
        val_num
    )


    train_log.append(
        {

            'epoch':
                epoch + 1,

            'train_loss':
                avg_train_loss,

            'val_loss':
                avg_val_loss

        }
    )


    print(

        f"Epoch "
        f"{epoch + 1:03d}/"
        f"{n_epochs} | "

        f"Train Loss: "
        f"{avg_train_loss:.6f} | "

        f"Val Loss: "
        f"{avg_val_loss:.6f}"
    )


    if (
        avg_val_loss
        <
        best_val_loss
    ):

        best_val_loss = (
            avg_val_loss
        )


        torch.save(

            model.state_dict(),

            best_path
        )


# ============================================================
# 保存训练日志
# ============================================================

train_log_df = pd.DataFrame(
    train_log
)


train_log_path = (
    result_dir
    /
    "train_log.csv"
)


train_log_df.to_csv(

    train_log_path,

    index=False,

    encoding='utf-8-sig'
)


print(
    "\n训练完成。"
)


print(
    f"最优模型: "
    f"{best_path}"
)


print(
    f"Best Val Loss: "
    f"{best_val_loss:.8f}"
)


# ============================================================
# 15. 测试
# ============================================================

model.load_state_dict(

    torch.load(
        best_path,
        map_location=device
    )
)


model.eval()


y_true_all = []

y_pred_all = []


with torch.no_grad():


    for (
        X_batch,
        y_batch
    ) in test_loader:


        X_batch = X_batch.to(
            device
        )


        pred = model(
            X_batch
        )


        y_pred_all.append(

            pred.cpu().numpy()
        )


        y_true_all.append(

            y_batch.numpy()
        )


y_pred_all = np.concatenate(

    y_pred_all,

    axis=0
)


y_true_all = np.concatenate(

    y_true_all,

    axis=0
)


print(
    "\n=============================="
)

print(
    "测试输出维度"
)

print(
    "=============================="
)


print(
    f"y_true: "
    f"{y_true_all.shape}"
)


print(
    f"y_pred: "
    f"{y_pred_all.shape}"
)


# ============================================================
# 16. 多变量反归一化
# ============================================================

def inverse_scale_multi(
    y,
    target_min,
    target_max
):

    data_range = (
        target_max
        -
        target_min
    )


    return (

        y

        *

        data_range[
            None,
            None,
            :
        ]

        +

        target_min[
            None,
            None,
            :
        ]
    )


y_pred_un = inverse_scale_multi(

    y_pred_all,

    target_min,

    target_max
)


y_true_un = inverse_scale_multi(

    y_true_all,

    target_min,

    target_max
)


# ============================================================
# 17. 指标函数
# ============================================================

def mape(
    y_true,
    y_pred
):

    epsilon = 1e-8


    return (

        np.mean(

            np.abs(

                (
                    y_true
                    -
                    y_pred
                )

                /

                (
                    np.abs(
                        y_true
                    )

                    +

                    epsilon
                )
            )
        )

        *

        100
    )


def calculate_r2(
    y_true,
    y_pred
):

    denominator = np.sum(

        (
            y_true
            -
            np.mean(
                y_true
            )
        )
        **
        2
    )


    if denominator == 0:

        return np.nan


    numerator = np.sum(

        (
            y_true
            -
            y_pred
        )
        **
        2
    )


    return (

        1

        -

        numerator
        /
        denominator
    )


# ============================================================
# 18. 每变量 × 每预测步
# ============================================================

metrics_by_step = []


print(
    "\n=============================="
)

print(
    "逐变量、逐预测步指标"
)

print(
    "=============================="
)


for target_idx, target_name in enumerate(
    target_names
):


    print(
        f"\n-------- "
        f"{target_name} "
        f"--------"
    )


    for step in range(
        length_size
    ):


        yt = y_true_un[
            :,
            step,
            target_idx
        ]


        yp = y_pred_un[
            :,
            step,
            target_idx
        ]


        mae_value = mean_absolute_error(
            yt,
            yp
        )


        rmse_value = np.sqrt(

            mean_squared_error(
                yt,
                yp
            )
        )


        mape_value = mape(
            yt,
            yp
        )


        r2_value = calculate_r2(
            yt,
            yp
        )


        metrics_by_step.append(
            {

                'Model':
                    model_name,

                'Target':
                    target_name,

                'Step':
                    step + 1,

                'Forecast_min':
                    (
                        step + 1
                    )
                    *
                    sample_interval_min,

                'MAE':
                    mae_value,

                'RMSE':
                    rmse_value,

                'MAPE':
                    mape_value,

                'R2':
                    r2_value

            }
        )


        print(

            f"t+{step + 1:02d} | "

            f"MAE: "
            f"{mae_value:.4f} | "

            f"RMSE: "
            f"{rmse_value:.4f} | "

            f"MAPE: "
            f"{mape_value:.2f}% | "

            f"R2: "
            f"{r2_value:.4f}"
        )


metrics_by_step_df = pd.DataFrame(
    metrics_by_step
)


metrics_by_step_path = (
    result_dir
    /
    "metrics_by_target_and_step.csv"
)


metrics_by_step_df.to_csv(

    metrics_by_step_path,

    index=False,

    encoding='utf-8-sig'
)


# ============================================================
# 19. 每变量逐预测步平均指标
# ============================================================

avg_metrics_list = []


for target_name in target_names:


    target_df = metrics_by_step_df[

        metrics_by_step_df[
            'Target'
        ]

        ==

        target_name
    ]


    avg_metrics_list.append(
        {

            'Model':
                model_name,

            'Target':
                target_name,

            'Avg_MAE_by_step':
                target_df[
                    'MAE'
                ].mean(),

            'Avg_RMSE_by_step':
                target_df[
                    'RMSE'
                ].mean(),

            'Avg_MAPE_by_step':
                target_df[
                    'MAPE'
                ].mean(),

            'Avg_R2_by_step':
                target_df[
                    'R2'
                ].mean()

        }
    )


avg_metrics_df = pd.DataFrame(
    avg_metrics_list
)


avg_metrics_path = (
    result_dir
    /
    "metrics_avg_by_target.csv"
)


avg_metrics_df.to_csv(

    avg_metrics_path,

    index=False,

    encoding='utf-8-sig'
)


print(
    "\n=============================="
)

print(
    "各变量逐步平均指标"
)

print(
    "=============================="
)


print(
    avg_metrics_df
)


# ============================================================
# 20. 每变量整体拉平指标
# ============================================================

overall_metrics_list = []


for target_idx, target_name in enumerate(
    target_names
):


    yt = y_true_un[
        :,
        :,
        target_idx
    ].reshape(-1)


    yp = y_pred_un[
        :,
        :,
        target_idx
    ].reshape(-1)


    mae_value = mean_absolute_error(
        yt,
        yp
    )


    rmse_value = np.sqrt(

        mean_squared_error(
            yt,
            yp
        )
    )


    mape_value = mape(
        yt,
        yp
    )


    r2_value = calculate_r2(
        yt,
        yp
    )


    overall_metrics_list.append(
        {

            'Model':
                model_name,

            'Target':
                target_name,

            'MAE':
                mae_value,

            'RMSE':
                rmse_value,

            'MAPE':
                mape_value,

            'R2':
                r2_value

        }
    )


overall_metrics_df = pd.DataFrame(
    overall_metrics_list
)


overall_metrics_path = (
    result_dir
    /
    "metrics_overall_by_target.csv"
)


overall_metrics_df.to_csv(

    overall_metrics_path,

    index=False,

    encoding='utf-8-sig'
)


print(
    "\n=============================="
)

print(
    "各变量整体预测指标"
)

print(
    "=============================="
)


print(
    overall_metrics_df
)


# ============================================================
# 21. 保存每个变量预测结果
# ============================================================

def safe_filename(
    name
):

    return ''.join(

        ch

        if (
            ch.isalnum()
            or
            ch in (
                '-',
                '_'
            )
        )

        else '_'

        for ch in str(
            name
        )
    )


for target_idx, target_name in enumerate(
    target_names
):


    target_true = y_true_un[
        :,
        :,
        target_idx
    ]


    target_pred = y_pred_un[
        :,
        :,
        target_idx
    ]


    save_array = np.hstack(
        [
            target_true,
            target_pred
        ]
    )


    header = ','.join(

        [
            f'True_t+{i + 1}'
            for i in range(
                length_size
            )
        ]

        +

        [
            f'Pred_t+{i + 1}'
            for i in range(
                length_size
            )
        ]
    )


    save_path = (

        pred_dir

        /

        (
            safe_filename(
                target_name
            )

            +

            "_true_pred.csv"
        )
    )


    np.savetxt(

        save_path,

        save_array,

        delimiter=',',

        fmt='%.6f',

        header=header,

        comments=''
    )


    print(
        f"{target_name}预测结果已保存: "
        f"{save_path}"
    )


# ============================================================
# 22. 绘图
# ============================================================

horizon_minutes = (

    np.arange(
        1,
        length_size + 1
    )

    *

    sample_interval_min
)


for target_idx, target_name in enumerate(
    target_names
):


    safe_name = safe_filename(
        target_name
    )


    target_metric_df = metrics_by_step_df[

        metrics_by_step_df[
            'Target'
        ]

        ==

        target_name
    ]


    # ========================================================
    # t+1
    # ========================================================

    plt.figure(
        figsize=(12, 4)
    )


    plt.plot(

        y_true_un[
            :,
            0,
            target_idx
        ],

        label='True'
    )


    plt.plot(

        y_pred_un[
            :,
            0,
            target_idx
        ],

        linestyle='--',

        label='Pred'
    )


    plt.title(

        f"{model_name} - "
        f"{target_name} - t+1"
    )


    plt.xlabel(
        "Test Sample Index"
    )


    plt.ylabel(
        target_name
    )


    plt.legend()

    plt.tight_layout()


    plt.savefig(

        image_dir
        /
        f"{safe_name}_t1_curve.png",

        dpi=300
    )


    plt.close()


    # ========================================================
    # 最后预测步
    # ========================================================

    plt.figure(
        figsize=(12, 4)
    )


    plt.plot(

        y_true_un[
            :,
            -1,
            target_idx
        ],

        label='True'
    )


    plt.plot(

        y_pred_un[
            :,
            -1,
            target_idx
        ],

        linestyle='--',

        label='Pred'
    )


    plt.title(

        f"{model_name} - "
        f"{target_name} - "
        f"t+{length_size}"
    )


    plt.xlabel(
        "Test Sample Index"
    )


    plt.ylabel(
        target_name
    )


    plt.legend()

    plt.tight_layout()


    plt.savefig(

        image_dir
        /
        f"{safe_name}_t{length_size}_curve.png",

        dpi=300
    )


    plt.close()


    # ========================================================
    # Horizon MAE
    # ========================================================

    plt.figure(
        figsize=(8, 4)
    )


    plt.plot(

        horizon_minutes,

        target_metric_df[
            'MAE'
        ].values,

        marker='o'
    )


    plt.xlabel(
        "Forecast Time (min)"
    )


    plt.ylabel(
        "MAE"
    )


    plt.title(

        f"{model_name} - "
        f"{target_name} - MAE"
    )


    plt.tight_layout()


    plt.savefig(

        image_dir
        /
        f"{safe_name}_horizon_mae.png",

        dpi=300
    )


    plt.close()


    # ========================================================
    # Horizon RMSE
    # ========================================================

    plt.figure(
        figsize=(8, 4)
    )


    plt.plot(

        horizon_minutes,

        target_metric_df[
            'RMSE'
        ].values,

        marker='o'
    )


    plt.xlabel(
        "Forecast Time (min)"
    )


    plt.ylabel(
        "RMSE"
    )


    plt.title(

        f"{model_name} - "
        f"{target_name} - RMSE"
    )


    plt.tight_layout()


    plt.savefig(

        image_dir
        /
        f"{safe_name}_horizon_rmse.png",

        dpi=300
    )


    plt.close()


    # ========================================================
    # 单个样本完整预测窗口
    # ========================================================

    sample_idx = min(
        100,
        len(y_true_un) - 1
    )


    plt.figure(
        figsize=(10, 4)
    )


    plt.plot(

        horizon_minutes,

        y_true_un[
            sample_idx,
            :,
            target_idx
        ],

        label='True'
    )


    plt.plot(

        horizon_minutes,

        y_pred_un[
            sample_idx,
            :,
            target_idx
        ],

        linestyle='--',

        label='Pred'
    )


    plt.xlabel(
        "Forecast Time (min)"
    )


    plt.ylabel(
        target_name
    )


    plt.title(

        f"{model_name} - "
        f"{target_name} - "
        f"{length_size}-step Forecast"
    )


    plt.legend()

    plt.tight_layout()


    plt.savefig(

        image_dir
        /
        f"{safe_name}_{length_size}step_example.png",

        dpi=300
    )


    plt.close()


# ============================================================
# 23. 完成
# ============================================================

print(
    "\n========================================"
)

print(
    "Decomp-LagAttention "
    "+ Transformer Decoder "
    "MIMO 全部流程完成"
)

print(
    "========================================"
)


print(
    f"结果目录: "
    f"{run_dir}"
)


print(
    f"最优模型: "
    f"{best_path}"
)


print(
    f"整体指标: "
    f"{overall_metrics_path}"
)


print(
    f"逐预测步指标: "
    f"{metrics_by_step_path}"
)


print(
    f"预测结果目录: "
    f"{pred_dir}"
)


print(
    f"图片目录: "
    f"{image_dir}"
)
