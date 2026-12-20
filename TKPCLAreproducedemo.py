import os
# 在导入数值计算库之前配置确定性复现环境变量
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

# ============================================================
# 0. 全局设置与确定性复现协议
# ============================================================
# 固定预设随机种子，绝不针对测试集表现调参
BASE_SEED = 42
SEEDS = (42, 0, 1, 7, 123, 17, 99, 2024, 314, 999)
N_RUNS = len(SEEDS)


def set_global_seed(seed: int) -> None:
    """将脚本使用的全部随机数生成器设置为固定确定性状态。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

set_global_seed(BASE_SEED)

# 统一的全局优化超参数，NoLag 与 TKPCLA (Lag) 模型对称共享
GLOBAL_EPOCHS = 100
GLOBAL_LR     = 0.003
GLOBAL_WD     = 1e-3
GLOBAL_BATCH  = 32
STEP_SIZE_LR  = 35
GAMMA_LR      = 0.5
GRAD_CLIP     = 5.0
R = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TKPCLA_DATA_DIR", BASE_DIR)

# ============================================================
# 1. 数据加载
# ============================================================
print("=== 1. Loading Data ===")


def load_csv_groups(file_names):
    all_data = []
    groups = []
    start = 0
    for fn in file_names:
        path = os.path.join(DATA_DIR, fn)
        data = np.loadtxt(path, delimiter=",", encoding="utf-8-sig")
        data = np.asarray(data, dtype=float)
        data[:, 3] = np.maximum(data[:, 3], 0.0)
        data[:, :3] = data[:, :3] - data[0:1, :3]
        all_data.append(data)
        end = start + len(data) - 1
        groups.append((start, end))
        start = end + 1
    return np.vstack(all_data), groups


train_files = ["train1.csv"]
test_files  = ["test1.csv"]
train_raw, grp_tr1 = load_csv_groups(train_files)
test_raw,  grp_te1 = load_csv_groups(test_files)
T_tr1 = train_raw[:, :3]
E_tr1 = train_raw[:, 3]
T_te1 = test_raw[:, :3]
E_te1 = test_raw[:, 3]

# ============================================================
# 2. 计算时滞（TKPCLA: KRR Detrending + Sequential Conditional Correlation）
# ============================================================
print("=== 2. Computing Lags (TKPCLA) ===")


def matern_52_kernel(X1, X2, h):
    dist = np.abs(X1[:, None] - X2[None, :])
    r = np.sqrt(5.0) * dist / (h + 1e-12)
    return (1.0 + r + 5.0 * (dist ** 2) / (3.0 * h ** 2 + 1e-12)) * np.exp(-r)


def krr_smooth(x, y, lam, h):
    n = len(x)
    idx_sub = np.linspace(0, n - 1, min(n, 2000), dtype=int) if n > 2000 else np.arange(n)
    xs = x[idx_sub]
    ys = y[idx_sub]
    ns = len(idx_sub)
    K_sub = matern_52_kernel(xs, xs, h)
    A = K_sub + ns * lam * np.eye(ns)
    try:
        beta = np.linalg.solve(A, ys)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A, ys, rcond=None)[0]
    return matern_52_kernel(x, xs, h) @ beta


def krr_gcv(x, y, lam_range=(1e-5, 1e-4, 1e-3, 1e-2), h_range=None):
    n = len(x)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xr = max(x.max() - x.min(), 1e-10)
    xn = (x - x.min()) / xr
    if h_range is None:
        h_range = np.array([50, 100, 200, 500, 1000, 2000])
    h_range = np.asarray(h_range, float)
    hs = h_range / xr
    mg = min(n, 500)
    ix = np.linspace(0, n - 1, mg, dtype=int) if n > mg else np.arange(n)
    xsub = xn[ix]
    ysub = y[ix]
    ns = len(ix)
    bg = np.inf
    lam_o = lam_range[0]
    ho = h_range[0]
    K_all = {h: matern_52_kernel(xsub, xsub, h) for h in hs if h > 1e-12}
    for lam in lam_range:
        for hi_, h in enumerate(hs):
            if h < 1e-12:
                continue
            K = K_all[h]
            A = K + ns * lam * np.eye(ns)
            try:
                invA = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(A)
            S = K @ invA
            yh = S @ ysub
            tv = np.trace(S)
            rss = np.sum((ysub - yh) ** 2)
            den = ns * (1.0 - tv / ns) ** 2
            gv = rss / den if den > 1e-15 else np.inf
            if gv < bg:
                bg = gv
                lam_o = lam
                ho = h_range[hi_]
    return krr_smooth(xn, y, lam_o, ho / xr), lam_o, ho


def _residualize(v, Z=None):
    v = np.asarray(v, float).reshape(-1)
    vc = v - np.mean(v)
    if Z is None or Z.size == 0:
        return vc
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    if np.linalg.matrix_rank(Zc) == 0:
        return vc
    coef = np.linalg.lstsq(Zc, vc, rcond=None)[0]
    return vc - Zc @ coef


def _lagged_conditional_arrays(dE, dTs, r, lag, selected):
    n = len(dE)
    lag = int(lag)
    start = lag
    if selected:
        start = max(start, max(int(lg) for _, lg in selected))
    if start >= n - 2:
        return None, None, None
    y = dE[start:n]
    x = dTs[start - lag:n - lag, r]
    if selected:
        Z = np.column_stack([dTs[start - int(lg):n - int(lg), rr] for rr, lg in selected])
    else:
        Z = None
    return y, x, Z


def _conditional_corr_beta_se(y, x, Z=None):
    ry = _residualize(y, Z)
    rx = _residualize(x, Z)
    sy2 = float(np.dot(ry, ry))
    sx2 = float(np.dot(rx, rx))
    if sx2 < 1e-20 or sy2 < 1e-20:
        return 0.0, 0.0, np.inf
    cov = float(np.dot(ry, rx))
    alpha = cov / np.sqrt(sy2 * sx2)
    beta = cov / (sx2 + 1e-12)
    se = float(np.mean((ry - beta * rx) ** 2))
    return alpha, beta, se


def _best_conditional_lag_for_feature(dE, dTs, r, selected, max_lag):
    n = len(dE)
    lag_max = min(int(max_lag), n - 3)
    best_lag = 0
    best_alpha = 0.0
    best_beta = 0.0
    best_se = np.inf
    for lag in range(lag_max + 1):
        y, x, Z = _lagged_conditional_arrays(dE, dTs, r, lag, selected)
        if y is None or len(y) < 3:
            continue
        alpha, beta, se = _conditional_corr_beta_se(y, x, Z)
        if (
            abs(alpha) > abs(best_alpha) + 1e-12
            or (abs(abs(alpha) - abs(best_alpha)) <= 1e-12 and se < best_se - 1e-12)
            or (
                abs(abs(alpha) - abs(best_alpha)) <= 1e-12
                and abs(se - best_se) <= 1e-12
                and lag < best_lag
            )
        ):
            best_lag = int(lag)
            best_alpha = alpha
            best_beta = beta
            best_se = se
    return best_lag, best_alpha, best_beta, best_se


def compute_lags(T, E, groups, max_lag=300):
    pgl = []
    for _, (gs, ge) in enumerate(groups):
        ng = ge - gs + 1
        if ng < 100:
            pgl.append([0] * R)
            continue
        x = np.arange(ng, dtype=float)
        Eg = E[gs:ge + 1]
        hr = np.array([100, 300, 500, 1000, 2000])
        Es, _, _ = krr_gcv(x, Eg, h_range=hr)
        dE = np.diff(Eg - Es)

        dTs = []
        for r in range(R):
            Tg = T[gs:ge + 1, r]
            Ts, _, _ = krr_gcv(x, Tg, h_range=hr)
            dTs.append(np.diff(Tg - Ts))
        dTs = np.column_stack(dTs)

        lg = [0] * R
        selected = []
        remaining = list(range(R))
        while remaining:
            cand = []
            for r in remaining:
                if np.std(dTs[:, r]) < 1e-10 or np.std(dE) < 1e-10:
                    cand.append((r, 0, 0.0, 0.0, np.inf))
                    continue
                lag, alpha, beta, se = _best_conditional_lag_for_feature(
                    dE, dTs, r, selected, max_lag
                )
                cand.append((r, lag, alpha, beta, se))
            cand.sort(key=lambda z: (z[4], -abs(z[2]), z[0]))
            r, lag, alpha, beta, se = cand[0]
            lg[r] = lag
            selected.append((r, lag))
            remaining.remove(r)
        pgl.append(lg)
    return np.array(pgl)


# 仅在训练集上估计时滞，杜绝测试集信息泄漏
tr_lags = compute_lags(T_tr1, E_tr1, grp_tr1)

print("\n--- Lag Calculation Results ---")
print("Raw train lags per group and channel, shape =", tr_lags.shape)
for gi, lags in enumerate(tr_lags, start=1):
    print(f"Group {gi}: T1_lag={lags[0]}, T2_lag={lags[1]}, T3_lag={lags[2]}")

tr_l60 = np.clip(np.round(np.median(tr_lags / 60.0, axis=0)).astype(int), 1, 5)
te_l60 = tr_l60.copy()

# 因果时序窗口覆盖最大估计时滞 [t - max_lag, ..., t]
sL = int(np.max(tr_l60)) + 1

print("Median raw train lags by channel:", np.median(tr_lags, axis=0))
print("Converted train lags on downsampled scale, tr_l60:", tr_l60)
print("Causal sequence window length sL = max(tr_l60) + 1:", sL)
print("--------------------------------\n")

# ============================================================
# 3. 降采样与 TKPCLA 特征构造
# ============================================================
print("=== 3. Preparing Data ===")


def downsample_ma(T, E, groups, win=5):
    hw = win // 2
    Td, Ed, gd = [], [], []
    idx = 0
    for gs, ge in groups:
        ng = ge - gs + 1
        nw = max(1, ng // 60)
        Ts = T[gs:ge + 1]
        Es = E[gs:ge + 1]
        Tsm = np.zeros_like(Ts)
        Esm = np.zeros(len(Es))
        for i in range(len(Es)):
            lo = max(0, i - hw)
            hi_ = min(len(Es), i + hw + 1)
            Tsm[i] = Ts[lo:hi_].mean(axis=0)
            Esm[i] = Es[lo:hi_].mean()
        gs_d = idx
        for w in range(1, nw + 1):
            pt = min(w * 60, ng) - 1
            Td.append(Tsm[pt])
            Ed.append(Esm[pt])
            idx += 1
        gd.append((gs_d, idx - 1))
    return np.array(Td), np.array(Ed), gd


T60_tr, E60_tr, g60_tr = downsample_ma(T_tr1, E_tr1, grp_tr1)
T60_te, E60_te, g60_te = downsample_ma(T_te1, E_te1, grp_te1)


def build_lagged_state(T, lags_60, groups):
    """构造直接时滞对齐的温度状态特征 T_r(t - tau_r)。"""
    Tl = np.zeros_like(T)
    for gs, ge in groups:
        for idx in range(gs, ge + 1):
            for r in range(R):
                src = max(gs, idx - int(lags_60[r]))
                Tl[idx, r] = T[src, r]
    return Tl


def build_rate_feat(T, lags_60, groups):
    """构造时滞区间温度变化率特征 T_r(t) - T_r(t - tau_r)。"""
    return T - build_lagged_state(T, lags_60, groups)


Tl60_tr = build_lagged_state(T60_tr, tr_l60, g60_tr)
Tl60_te = build_lagged_state(T60_te, te_l60, g60_te)
dT60_tr = build_rate_feat(T60_tr, tr_l60, g60_tr)
dT60_te = build_rate_feat(T60_te, te_l60, g60_te)

# 仅基于训练集计算缩放统计量（绝不使用测试集数据）
T_std_tr  = T60_tr.std(axis=0) + 1e-8
dT_std_tr = dT60_tr.std(axis=0) + 1e-8
dT_scale  = T_std_tr / dT_std_tr

# 面向线性投影神经网络的非共线状态与时滞变化率特征
T60_tr_aug = np.hstack([T60_tr, dT60_tr * dT_scale])
T60_te_aug = np.hstack([T60_te, dT60_te * dT_scale])

# 面向轴对齐树模型的显式 [T(t), T(t - tau), dT(t)*scale] 特征表示
T60_tr_tree_aug = np.hstack([T60_tr, Tl60_tr, dT60_tr * dT_scale])
T60_te_tree_aug = np.hstack([T60_te, Tl60_te, dT60_te * dT_scale])

# ============================================================
# 4. 构造时序样本与无泄漏净化验证集划分
# ============================================================
print("=== 4. Building Sequences & Purged Validation Split ===")


def build_seqs_sc(T, groups, seq_len):
    seqs = []
    for gs, ge in groups:
        for idx in range(gs, ge + 1):
            ws = max(gs, idx - seq_len + 1)
            seq = T[ws:idx + 1]
            if len(seq) < seq_len:
                seq = np.vstack([np.tile(seq[0:1], (seq_len - len(seq), 1)), seq])
            seqs.append(seq)
    return np.array(seqs)


def build_seqs_mc(T, dT, groups, seq_len, scale):
    seqs = []
    for gs, ge in groups:
        for idx in range(gs, ge + 1):
            ws = max(gs, idx - seq_len + 1)
            seq_T  = T[ws:idx + 1]
            seq_dT = dT[ws:idx + 1] * scale
            if len(seq_T) < seq_len:
                pad = seq_len - len(seq_T)
                seq_T  = np.vstack([np.tile(seq_T[0:1], (pad, 1)), seq_T])
                seq_dT = np.vstack([np.tile(seq_dT[0:1], (pad, 1)), seq_dT])
            seqs.append(np.stack([seq_T, seq_dT], axis=-1))
    return np.array(seqs)


def build_purged_val_split(n_samples, seq_len):
    """
    在 train1 上按工况分块划分连续验证集，并设置长度为 (seq_len - 1) 的
    前向净化间隔（Purge Gap），确保训练窗口与验证步不重叠。
    """
    val_mask = np.zeros(n_samples, dtype=bool)
    purge_mask = np.zeros(n_samples, dtype=bool)
    anchors = [4, 14, 30, 60, 90]
    for a in anchors:
        if a >= n_samples - seq_len:
            continue
        ve = min(n_samples - seq_len, a + 3)
        val_mask[a:ve] = True
        purge_mask[ve:min(n_samples, ve + seq_len - 1)] = True
    tr_mask = (~val_mask) & (~purge_mask)
    return np.where(tr_mask)[0], np.where(val_mask)[0]


X_nl       = build_seqs_sc(T60_tr,     g60_tr, sL)
X_gman_lg  = build_seqs_mc(T60_tr, dT60_tr, g60_tr, sL, dT_scale)
X_lstm_lg  = build_seqs_sc(T60_tr_aug, g60_tr, sL)

test_seqs_nl      = build_seqs_sc(T60_te,     g60_te, sL)
test_seqs_gman_lg = build_seqs_mc(T60_te, dT60_te, g60_te, sL, dT_scale)
test_seqs_lstm_lg = build_seqs_sc(T60_te_aug, g60_te, sL)

VAL_TR_IDX, VAL_VA_IDX = build_purged_val_split(len(E60_tr), sL)
print(
    f"Purged train-only split: train={len(VAL_TR_IDX)}, "
    f"val={len(VAL_VA_IDX)}, purged={len(E60_tr) - len(VAL_TR_IDX) - len(VAL_VA_IDX)}"
)

# ============================================================
# 5. 模型定义（NoLag 与 TKPCLA 对称共享网络结构与优化器）
# ============================================================


def make_adam_no_bias_decay(model, lr=GLOBAL_LR, wd=GLOBAL_WD):
    """仅对二维及以上权重矩阵施加 L2 权重衰减，排除一维偏置项。"""
    decay, nodecay = [], []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or "bias" in name or "b_in" in name:
            nodecay.append(p)
        else:
            decay.append(p)
    return torch.optim.Adam(
        [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
    )


# --- 5.1 随机森林回归（RFR） ---
def _fit_rfr_once(X, Y, seed):
    mdl = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=1,
        max_features=0.7,
        oob_score=True,
        random_state=int(seed),
        n_jobs=1,
    )
    mdl.fit(X, Y)
    # 使用训练集袋外（OOB）MSE 作为无泄漏验证指标
    oob_mse = float(np.mean((mdl.oob_prediction_ - Y) ** 2))
    return mdl, oob_mse


def train_rfr_suite(X, Y):
    best_mdl, best_val = None, np.inf
    models = []
    for seed in SEEDS:
        mdl, val_mse = _fit_rfr_once(X, Y, seed)
        models.append(mdl)
        if val_mse < best_val:
            best_val = val_mse
            best_mdl = mdl
    return best_mdl, models


def predict_rfr(mdl, X):
    return mdl.predict(X)


# --- 5.2 支持向量回归（SVR，多项式核） ---
def train_svr_suite(X, Y):
    """使用训练集网格搜索与三折交叉验证训练 SVR，并对输入输出进行标准化。"""
    scaler_x = StandardScaler().fit(X)
    scaler_y = StandardScaler().fit(Y.reshape(-1, 1))
    Xn = scaler_x.transform(X)
    Yn = scaler_y.transform(Y.reshape(-1, 1)).ravel()
    param_grid = {
        "C":       [0.5, 1, 2],
        "degree":  [2, 3],
        "coef0":   [0.5, 1.0],
        "epsilon": [0.05, 0.1, 0.2],
    }
    grid = GridSearchCV(
        SVR(kernel="poly"),
        param_grid,
        cv=3,
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )
    grid.fit(Xn, Yn)
    mdl = {"svr": grid.best_estimator_, "scaler_x": scaler_x, "scaler_y": scaler_y}
    # SVR 求解为确定性优化，各随机种子下模型一致
    return mdl, [mdl for _ in SEEDS]


def predict_svr(mdl, X):
    Xn = mdl["scaler_x"].transform(X)
    Yn = mdl["svr"].predict(Xn)
    return mdl["scaler_y"].inverse_transform(Yn.reshape(-1, 1)).ravel()


# --- 5.2 图多头注意力网络（GMAN） ---
class GMANRegressor(nn.Module):
    """
    时空 GMAN 模型：包含异质传感器节点输入投影、残差空间/时间自注意力及门控融合。
    NoLag (nC=1) 与 TKPCLA/Lag (nC=2) 共用同一结构。
    """

    def __init__(self, nF=3, nC=1, seq_len=4, dH=24, dropout=0.05):
        super().__init__()
        self.dH = dH
        self.W_in = nn.Parameter(torch.randn(nF, nC, dH) * float(np.sqrt(2.0 / (nC + dH))))
        self.b_in = nn.Parameter(torch.zeros(nF, dH))
        self.SE = nn.Parameter(torch.randn(nF, dH) * 0.1)
        self.TE = nn.Parameter(torch.randn(seq_len, dH) * 0.1)
        self.WQs = nn.Linear(dH, dH, bias=False)
        self.WKs = nn.Linear(dH, dH, bias=False)
        self.WVs = nn.Linear(dH, dH, bias=False)
        self.WQt = nn.Linear(dH, dH, bias=False)
        self.WKt = nn.Linear(dH, dH, bias=False)
        self.WVt = nn.Linear(dH, dH, bias=False)
        self.gate = nn.Linear(2 * dH, dH)
        self.drop = nn.Dropout(dropout)
        self.output_fc = nn.Sequential(nn.Linear(dH, dH), nn.ReLU(), nn.Linear(dH, 1))

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        B, T, N, _ = x.shape
        dk = self.dH ** 0.5
        H = (
            torch.einsum("btnc,ncd->btnd", x, self.W_in)
            + self.b_in.unsqueeze(0).unsqueeze(0)
            + self.SE.unsqueeze(0).unsqueeze(0)
            + self.TE.unsqueeze(0).unsqueeze(2)
        )
        HS = H + torch.stack(
            [
                torch.softmax(
                    self.WQs(H[:, t]) @ self.WKs(H[:, t]).transpose(-2, -1) / dk, dim=-1
                )
                @ self.WVs(H[:, t])
                for t in range(T)
            ],
            dim=1,
        )
        HT = H + torch.stack(
            [
                torch.softmax(
                    self.WQt(H[:, :, n]) @ self.WKt(H[:, :, n]).transpose(-2, -1) / dk,
                    dim=-1,
                )
                @ self.WVt(H[:, :, n])
                for n in range(N)
            ],
            dim=2,
        )
        g = torch.sigmoid(self.gate(torch.cat([HS, HT], dim=-1)))
        fused = g * HS + (1.0 - g) * HT
        return self.output_fc(self.drop(fused.mean(dim=(1, 2)))).squeeze(-1)


def _fit_gman_subset(X_tr, Y_tr, nC, dH, dropout, seed):
    set_global_seed(seed)
    Xm = X_tr.mean(axis=(0, 1))
    Xsd = np.maximum(X_tr.std(axis=(0, 1)), 1e-2)
    Xn = (X_tr - Xm) / Xsd
    Ym = Y_tr.mean()
    Ysd = Y_tr.std() + 1e-8
    Yn = (Y_tr - Ym) / Ysd

    model = GMANRegressor(nF=X_tr.shape[2], nC=nC, seq_len=X_tr.shape[1], dH=dH, dropout=dropout)
    opt = make_adam_no_bias_decay(model, GLOBAL_LR, GLOBAL_WD)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=STEP_SIZE_LR, gamma=GAMMA_LR)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(Xn, dtype=torch.float32),
            torch.tensor(Yn, dtype=torch.float32),
        ),
        batch_size=GLOBAL_BATCH,
        shuffle=True,
    )
    model.train()
    mse_fn = nn.MSELoss()
    for _ in range(GLOBAL_EPOCHS):
        for xb, yb in loader:
            opt.zero_grad()
            loss = mse_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sch.step()
    model.eval()
    return {"model": model, "Xm": Xm, "Xsd": Xsd, "Ym": Ym, "Ysd": Ysd}


def predict_gman_batch(mdl, seqs):
    Xn = (seqs - mdl["Xm"]) / mdl["Xsd"]
    with torch.no_grad():
        yp = mdl["model"](torch.tensor(Xn, dtype=torch.float32)).numpy()
    return yp * mdl["Ysd"] + mdl["Ym"]


def train_gman_suite(X, Y, is_mc=False, dH=24, dropout=0.05):
    nC = X.shape[3] if is_mc else 1
    best_mdl, best_val = None, np.inf
    models = []
    for seed in SEEDS:
        # 1. 仅在 train1 净化验证集上计算无泄漏验证分数
        val_mdl = _fit_gman_subset(X[VAL_TR_IDX], Y[VAL_TR_IDX], nC, dH, dropout, seed)
        val_pred = predict_gman_batch(val_mdl, X[VAL_VA_IDX])
        val_mse = float(np.mean((val_pred - Y[VAL_VA_IDX]) ** 2))

        # 2. 使用同一随机种子在完整 train1 上训练模型
        full_mdl = _fit_gman_subset(X, Y, nC, dH, dropout, seed)
        models.append(full_mdl)
        if val_mse < best_val:
            best_val = val_mse
            best_mdl = full_mdl
    return best_mdl, models


# --- 5.3 时间注意力 LSTM ---
class LSTMAttentionRegressor(nn.Module):
    """带时间软注意力的 LSTM 回归模型，采用 He 权重初始化并将遗忘门偏置初始化为 1。"""

    def __init__(self, nF, nH=32):
        super().__init__()
        self.lstm = nn.LSTM(nF, nH, batch_first=True)
        self.attn = nn.Linear(nH, 1)
        self.fc = nn.Linear(nH, 1)
        sc = float(np.sqrt(2.0 / (nF + nH)))
        with torch.no_grad():
            for _, p in self.named_parameters():
                if p.ndim > 1:
                    p.normal_(0.0, sc)
                else:
                    p.zero_()
            self.lstm.bias_ih_l0[nH:2 * nH].fill_(1.0)

    def forward(self, x):
        H, _ = self.lstm(x)
        w = torch.softmax(self.attn(H).squeeze(-1), dim=-1).unsqueeze(-1)
        return self.fc((w * H).sum(dim=1)).squeeze(-1)


def _fit_lstm_subset(X_tr, Y_tr, nH, seed):
    set_global_seed(seed)
    Xm = X_tr.mean(axis=(0, 1))
    Xsd = np.maximum(X_tr.std(axis=(0, 1)), 1e-2)
    Xn = (X_tr - Xm) / Xsd
    Ym = Y_tr.mean()
    Ysd = Y_tr.std() + 1e-8
    Yn = (Y_tr - Ym) / Ysd

    model = LSTMAttentionRegressor(X_tr.shape[2], nH=nH)
    opt = make_adam_no_bias_decay(model, GLOBAL_LR, GLOBAL_WD)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=STEP_SIZE_LR, gamma=GAMMA_LR)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(Xn, dtype=torch.float32),
            torch.tensor(Yn, dtype=torch.float32),
        ),
        batch_size=GLOBAL_BATCH,
        shuffle=True,
    )
    model.train()
    mse_fn = nn.MSELoss()
    for _ in range(GLOBAL_EPOCHS):
        for xb, yb in loader:
            opt.zero_grad()
            loss = mse_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sch.step()
    model.eval()
    return {"model": model, "Xm": Xm, "Xsd": Xsd, "Ym": Ym, "Ysd": Ysd}


def predict_lstm_batch(mdl, seqs):
    Xn = (seqs - mdl["Xm"]) / mdl["Xsd"]
    with torch.no_grad():
        yp = mdl["model"](torch.tensor(Xn, dtype=torch.float32)).numpy()
    return yp * mdl["Ysd"] + mdl["Ym"]


def train_lstm_suite(X, Y, nH=32):
    best_mdl, best_val = None, np.inf
    models = []
    for seed in SEEDS:
        val_mdl = _fit_lstm_subset(X[VAL_TR_IDX], Y[VAL_TR_IDX], nH, seed)
        val_pred = predict_lstm_batch(val_mdl, X[VAL_VA_IDX])
        val_mse = float(np.mean((val_pred - Y[VAL_VA_IDX]) ** 2))

        full_mdl = _fit_lstm_subset(X, Y, nH, seed)
        models.append(full_mdl)
        if val_mse < best_val:
            best_val = val_mse
            best_mdl = full_mdl
    return best_mdl, models


# --- 5.4 时序域对抗神经网络（TSDANN） ---
TSDANN_LAMBDA_MAX   = 0.25
TSDANN_SELECT_ALPHA = 1.0e-2


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class TSDANNRegressor(nn.Module):
    def __init__(self, nF, nH_fe=32, nH_pred=16):
        super().__init__()
        self.fe = nn.Sequential(nn.Linear(nF, nH_fe), nn.ReLU())
        self.reg = nn.Sequential(nn.Linear(nH_fe, nH_pred), nn.ReLU(), nn.Linear(nH_pred, 1))
        self.disc = nn.Linear(nH_fe, 1)

    def forward(self, xs, xt=None, alpha=0.0):
        fs = self.fe(xs)
        yp = self.reg(fs).squeeze(-1)
        if xt is None:
            return yp
        ft = self.fe(xt)
        ds = self.disc(_GradReverse.apply(fs, alpha)).squeeze(-1)
        dt = self.disc(_GradReverse.apply(ft, alpha)).squeeze(-1)
        return yp, ds, dt


def _fit_tsdann_subset(Xs, Ys, Xt, nH_fe, nH_pred, lam, seed):
    """
    无监督域自适应训练：仅使用带标签源域 (Xs, Ys) 与无标签目标域特征 Xt
    （绝不访问目标域标签）。
    """
    set_global_seed(seed)
    if len(Xt) <= 0:
        raise ValueError("Xt must contain unlabeled target-domain inputs for TSDANN.")

    Xm = Xs.mean(axis=0)
    Xsd = np.maximum(Xs.std(axis=0), 1e-2)
    Ym = Ys.mean()
    Ysd = Ys.std() + 1e-8

    Xsn = torch.tensor((Xs - Xm) / Xsd, dtype=torch.float32)
    Ysn = torch.tensor((Ys - Ym) / Ysd, dtype=torch.float32)
    Xtn = torch.tensor((Xt - Xm) / Xsd, dtype=torch.float32)

    net = TSDANNRegressor(Xs.shape[1], nH_fe=nH_fe, nH_pred=nH_pred)
    opt = make_adam_no_bias_decay(net, GLOBAL_LR, GLOBAL_WD)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=STEP_SIZE_LR, gamma=GAMMA_LR)
    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()

    Ns, Nt = len(Xsn), len(Xtn)
    net.train()
    for ep in range(GLOBAL_EPOCHS):
        p = (ep + 1) / GLOBAL_EPOCHS
        lam_now = lam * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        perm_s = torch.randperm(Ns)
        perm_t = torch.randperm(Nt)
        for bi in range(0, Ns, GLOBAL_BATCH):
            ixs = perm_s[bi:bi + GLOBAL_BATCH]
            ixt = perm_t[np.arange(bi, bi + len(ixs)) % Nt]
            opt.zero_grad()
            yp, ds, dt = net(Xsn[ixs], Xtn[ixt], alpha=lam_now)
            loss_reg = mse_fn(yp, Ysn[ixs])
            loss_dom = 0.5 * (
                bce_fn(ds, torch.ones_like(ds)) + bce_fn(dt, torch.zeros_like(dt))
            )
            loss = loss_reg + loss_dom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            opt.step()
        sch.step()

    net.eval()
    with torch.no_grad():
        ds_all = torch.sigmoid(net.disc(net.fe(Xsn))).numpy().ravel()
        dt_all = torch.sigmoid(net.disc(net.fe(Xtn))).numpy().ravel()
        domain_acc = float(0.5 * (np.mean(ds_all >= 0.5) + np.mean(dt_all < 0.5)))

    return {
        "model": net,
        "Xm": Xm,
        "Xsd": Xsd,
        "Ym": Ym,
        "Ysd": Ysd,
        "domain_acc": domain_acc,
    }


def predict_tsdann_batch(mdl, X):
    Xn = (X - mdl["Xm"]) / mdl["Xsd"]
    with torch.no_grad():
        yp = mdl["model"](torch.tensor(Xn, dtype=torch.float32)).numpy()
    return yp * mdl["Ysd"] + mdl["Ym"]


def train_tsdann_suite(Xs, Ys, Xt, nH_fe=32, nH_pred=16, lam=TSDANN_LAMBDA_MAX):
    best_mdl, best_score = None, np.inf
    models = []
    for seed in SEEDS:
        # 无泄漏源域验证 MSE 与无标签域混淆度联合选优指标
        val_mdl = _fit_tsdann_subset(
            Xs[VAL_TR_IDX], Ys[VAL_TR_IDX], Xt, nH_fe, nH_pred, lam, seed
        )
        val_pred = predict_tsdann_batch(val_mdl, Xs[VAL_VA_IDX])
        norm_val_mse = float(
            np.mean((val_pred - Ys[VAL_VA_IDX]) ** 2) / (val_mdl["Ysd"] ** 2)
        )
        score = norm_val_mse + TSDANN_SELECT_ALPHA * abs(val_mdl["domain_acc"] - 0.5)

        full_mdl = _fit_tsdann_subset(Xs, Ys, Xt, nH_fe, nH_pred, lam, seed)
        models.append(full_mdl)
        if score < best_score:
            best_score = score
            best_mdl = full_mdl
    return best_mdl, models


# ============================================================
# 6. 模型训练
# ============================================================
print("=== 6. Training Models (RFR, SVR, GMAN, LSTM, TSDANN) ===")
print(
    "Reproducibility protocol:",
    {
        "base_seed": BASE_SEED,
        "seeds": SEEDS,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    },
)

m_rfr_nl,    suite_rfr_nl    = train_rfr_suite(T60_tr, E60_tr)
m_rfr_lg,    suite_rfr_lg    = train_rfr_suite(T60_tr_tree_aug, E60_tr)

m_svr_nl,    suite_svr_nl    = train_svr_suite(T60_tr, E60_tr)
m_svr_lg,    suite_svr_lg    = train_svr_suite(T60_tr_aug, E60_tr)

m_gman_nl,   suite_gman_nl   = train_gman_suite(X_nl, E60_tr, is_mc=False, dH=24, dropout=0.05)
m_gman_lg,   suite_gman_lg   = train_gman_suite(X_gman_lg, E60_tr, is_mc=True, dH=24, dropout=0.05)

m_lstm_nl,   suite_lstm_nl   = train_lstm_suite(X_nl, E60_tr, nH=32)
m_lstm_lg,   suite_lstm_lg   = train_lstm_suite(X_lstm_lg, E60_tr, nH=32)

m_tsdann_nl, suite_tsdann_nl = train_tsdann_suite(T60_tr, E60_tr, T60_te, nH_fe=32, nH_pred=16)
m_tsdann_lg, suite_tsdann_lg = train_tsdann_suite(T60_tr_aug, E60_tr, T60_te_aug, nH_fe=32, nH_pred=16)

# ============================================================
# 7. 预测与评估
# ============================================================
print("=== 7. Prediction & Evaluation ===")


def compute_rmse_mae(y_true, y_pred):
    err = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


pred_rfr_nl_all    = predict_rfr(m_rfr_nl, T60_te)
pred_rfr_lg_all    = predict_rfr(m_rfr_lg, T60_te_tree_aug)
pred_svr_nl_all    = predict_svr(m_svr_nl, T60_te)
pred_svr_lg_all    = predict_svr(m_svr_lg, T60_te_aug)
pred_gman_nl_all   = predict_gman_batch(m_gman_nl, test_seqs_nl)
pred_gman_lg_all   = predict_gman_batch(m_gman_lg, test_seqs_gman_lg)
pred_lstm_nl_all   = predict_lstm_batch(m_lstm_nl, test_seqs_nl)
pred_lstm_lg_all   = predict_lstm_batch(m_lstm_lg, test_seqs_lstm_lg)
pred_tsdann_nl_all = predict_tsdann_batch(m_tsdann_nl, T60_te)
pred_tsdann_lg_all = predict_tsdann_batch(m_tsdann_lg, T60_te_aug)

names_all = [
    "RFR_NoLag",    "RFR_Lag",
    "SVR_NoLag",    "SVR_Lag",
    "GMAN_NoLag",   "GMAN_Lag",
    "LSTM_NoLag",   "LSTM_Lag",
    "TSDANN_NoLag", "TSDANN_Lag",
]
full_pred_all = [
    pred_rfr_nl_all,    pred_rfr_lg_all,
    pred_svr_nl_all,    pred_svr_lg_all,
    pred_gman_nl_all,   pred_gman_lg_all,
    pred_lstm_nl_all,   pred_lstm_lg_all,
    pred_tsdann_nl_all, pred_tsdann_lg_all,
]

print("\nModel,RMSE,MAE")
for name, pred in zip(names_all, full_pred_all):
    rmse, mae = compute_rmse_mae(E60_te, pred)
    print(f"{name},{rmse:.6f},{mae:.6f}")

# 汇总 10 组预设随机种子下 TKPCLA 带来的预测准确性提升
suite_eval_specs = [
    ("RFR",    suite_rfr_nl,    suite_rfr_lg,    predict_rfr,          T60_te,        T60_te_tree_aug),
    ("SVR",    suite_svr_nl,    suite_svr_lg,    predict_svr,          T60_te,        T60_te_aug),
    ("GMAN",   suite_gman_nl,   suite_gman_lg,   predict_gman_batch,   test_seqs_nl,  test_seqs_gman_lg),
    ("LSTM",   suite_lstm_nl,   suite_lstm_lg,   predict_lstm_batch,   test_seqs_nl,  test_seqs_lstm_lg),
    ("TSDANN", suite_tsdann_nl, suite_tsdann_lg, predict_tsdann_batch, T60_te,        T60_te_aug),
]

print("\n--- Multi-Seed 的TKPCLA带来的预测准确性提升 ---")
print("Model,NoLag_RMSE,TKPCLA_RMSE,RMSE_Reduction(%),NoLag_MAE,TKPCLA_MAE,MAE_Reduction(%)")
for bname, s_nl, s_lg, fn_pred, x_nl, x_lg in suite_eval_specs:
    rmses_nl, maes_nl, rmses_lg, maes_lg = [], [], [], []
    for mdl_nl, mdl_lg in zip(s_nl, s_lg):
        r1, m1 = compute_rmse_mae(E60_te, fn_pred(mdl_nl, x_nl))
        r2, m2 = compute_rmse_mae(E60_te, fn_pred(mdl_lg, x_lg))
        rmses_nl.append(r1)
        maes_nl.append(m1)
        rmses_lg.append(r2)
        maes_lg.append(m2)
    rmse_nl_mean = float(np.mean(rmses_nl))
    rmse_lg_mean = float(np.mean(rmses_lg))
    mae_nl_mean  = float(np.mean(maes_nl))
    mae_lg_mean  = float(np.mean(maes_lg))
    r_red = (1.0 - rmse_lg_mean / rmse_nl_mean) * 100.0
    m_red = (1.0 - mae_lg_mean / mae_nl_mean) * 100.0
    print(
        f"{bname},"
        f"{rmse_nl_mean:.4f},{rmse_lg_mean:.4f},{r_red:.2f}%,"
        f"{mae_nl_mean:.4f},{mae_lg_mean:.4f},{m_red:.2f}%"
    )