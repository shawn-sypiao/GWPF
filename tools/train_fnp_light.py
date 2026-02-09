#!/usr/bin/env python3
"""
FNP Light 训练入口。
路径与指标逻辑内联，仅依赖：项目根 ROOT、models.fnp_light、datasets.wind_dataset_scada_cerra_s2_fnp、torch/numpy/json。
数据默认 data/dataset{N}/fnp_light；可设 FNP_DATA_ROOT 覆盖。
"""
import os
import sys
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.chdir(ROOT)

# ---------- 内联路径与工具（避免依赖 scripts.paths / tools.basicts_io / utils.seed）----------
def _data_root(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "data", f"dataset{dataset_id}", "fnp_light")


def _ckpt_dir_fnp_light(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "checkpoints", "fnp", "fnp_light", f"dataset{dataset_id}")


def _results_dir_fnp_light(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "results", "fnp", "fnp_light", f"dataset{dataset_id}")


def _set_seed(seed: int, cudnn_benchmark: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not cudnn_benchmark
    torch.backends.cudnn.benchmark = cudnn_benchmark


def _compute_metrics_by_horizon(pred, y, mask=None):
    """按 1h/3h/6h 计算 MAE、RMSE；pred/y/mask 为 numpy 或 torch，形状 [B,H,N]。"""
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().float().cpu().numpy()
        y = y.detach().float().cpu().numpy()
        if mask is not None:
            mask = mask.detach().float().cpu().numpy()
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if pred.ndim == 4:
        pred = pred.squeeze(-1)
    if y.ndim == 4:
        y = y.squeeze(-1)
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float64)
        if mask.ndim == 4:
            mask = mask.squeeze(-1)
        mask = (mask > 0).astype(np.float64)
    B, H, N = pred.shape
    H = min(H, 6)

    def _mae_rmse(p, t, m):
        if m is not None:
            s = m.sum()
            if s <= 0:
                return float("nan"), float("nan")
            return float((m * np.abs(p - t)).sum() / s), float(np.sqrt((m * (p - t) ** 2).sum() / s))
        return float(np.mean(np.abs(p - t))), float(np.sqrt(np.mean((p - t) ** 2)))

    m1 = mask[:, 0] if mask is not None else None
    m3 = mask[:, :3].reshape(-1, N) if mask is not None else None
    m6 = mask[:, :6].reshape(-1, N) if mask is not None else None
    ma, mr = _mae_rmse(pred[:, 0], y[:, 0], m1)
    m3a, m3r = _mae_rmse(pred[:, :3].reshape(-1, N), y[:, :3].reshape(-1, N), m3)
    m6a, m6r = _mae_rmse(pred[:, :6].reshape(-1, N), y[:, :6].reshape(-1, N), m6)
    return {"1h": {"mae": ma, "rmse": mr}, "3h": {"mae": m3a, "rmse": m3r}, "6h": {"mae": m6a, "rmse": m6r}}


def _save_results_json(
    results_dir: str,
    model_name: str,
    metrics_by_horizon: dict,
    dataset_label: str,
    fusion_before_fft: bool | None = None,
    nfl_layers: int | None = None,
    ablate_cerra: bool | None = None,
    ablate_scada: bool | None = None,
    ablate_derived: bool | None = None,
    ablate_along: bool | None = None,
    ablate_lateral: bool | None = None,
    ablate_cos_sa_sin_sa: bool | None = None,
    ablate_cerra_dir_consistency: bool | None = None,
    ablate_scada_derived_groups: list | None = None,
    ablate_cerra_derived_groups: list | None = None,
    after_fft_fusion_method: str | None = None,
    nfl_modes: int | None = None,
    nfl_after_fft_path_mix: int | None = None,
    freq_conv_kernel: int | None = None,
    after_fft_identity_scale_init: float | None = None,
    spectral_drop: float | None = None,
    nfl_depth_scale: bool | None = None,
    nfl_fft_enabled: bool | None = None,
):
    """保存结果 JSON；可选写入结构/融合参数便于复现与对比。"""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{model_name}.json")
    payload = {"model": model_name, "dataset": dataset_label, "normalized": metrics_by_horizon}
    if fusion_before_fft is not None:
        payload["fusion_before_fft"] = fusion_before_fft
    if nfl_layers is not None:
        payload["nfl_layers"] = nfl_layers
    if ablate_cerra is not None:
        payload["ablate_cerra"] = ablate_cerra
    if ablate_scada is not None:
        payload["ablate_scada"] = ablate_scada
    if ablate_derived is not None:
        payload["ablate_derived"] = ablate_derived
    if ablate_along is not None:
        payload["ablate_along"] = ablate_along
    if ablate_lateral is not None:
        payload["ablate_lateral"] = ablate_lateral
    if ablate_cos_sa_sin_sa is not None:
        payload["ablate_cos_sa_sin_sa"] = ablate_cos_sa_sin_sa
    if ablate_cerra_dir_consistency is not None:
        payload["ablate_cerra_dir_consistency"] = ablate_cerra_dir_consistency
    if ablate_scada_derived_groups is not None:
        payload["ablate_scada_derived_groups"] = ablate_scada_derived_groups
    if ablate_cerra_derived_groups is not None:
        payload["ablate_cerra_derived_groups"] = ablate_cerra_derived_groups
    if after_fft_fusion_method is not None:
        payload["after_fft_fusion_method"] = after_fft_fusion_method
    if nfl_modes is not None:
        payload["nfl_modes"] = nfl_modes
    if nfl_after_fft_path_mix is not None:
        payload["nfl_after_fft_path_mix"] = nfl_after_fft_path_mix
    if freq_conv_kernel is not None:
        payload["freq_conv_kernel"] = freq_conv_kernel
    if after_fft_identity_scale_init is not None:
        payload["after_fft_identity_scale_init"] = after_fft_identity_scale_init
    if spectral_drop is not None:
        payload["spectral_drop"] = spectral_drop
    if nfl_depth_scale is not None:
        payload["nfl_depth_scale"] = nfl_depth_scale
    if nfl_fft_enabled is not None:
        payload["nfl_fft_enabled"] = nfl_fft_enabled
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


try:
    from datasets.wind_dataset_scada_cerra_s2_fnp import (
        WindDatasetScadaCerraS2,
        SCADA_DERIVED_GROUP_NAMES,
        CERRA_DERIVED_GROUP_NAMES,
    )
except Exception:
    sys.path.insert(0, os.path.join(ROOT, "newcode"))
    from datasets.wind_dataset_scada_cerra_s2_FnpOnlyAnalysis import WindDatasetScadaCerraS2
    SCADA_DERIVED_GROUP_NAMES = ("basic", "along", "lateral", "alignment")
    CERRA_DERIVED_GROUP_NAMES = ("wind", "div_vort", "dir_consistency")


def masked_mae(pred, y, m):
    return (m * (pred - y).abs()).sum() / (m.sum() + 1e-6)


def masked_rmse(pred, y, m):
    return torch.sqrt((m * (pred - y) ** 2).sum() / (m.sum() + 1e-6))


def _unpack_batch(batch):
    """Dataset 返回 9 项：x, xv, y, m, fc0, fc0v, fc0_history, feat_scada_derived, feat_cerra_derived。"""
    x, xv, y, m, fc0, fc0v = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
    fc0_history = batch[6] if len(batch) > 6 else None
    feat_scada_derived = batch[7] if len(batch) > 7 else None
    feat_cerra_derived = batch[8] if len(batch) > 8 else None
    return x, xv, y, m, fc0, fc0v, fc0_history, feat_scada_derived, feat_cerra_derived


@torch.no_grad()
def eval_one(model, loader, device, coords, pos):
    model.eval()
    preds, ys, ms = [], [], []
    for batch in loader:
        x, xv, y, m, fc0, fc0v, _, feat_sd, feat_cd = _unpack_batch(batch)
        x, xv, y, m, fc0, fc0v = (
            x.to(device), xv.to(device), y.to(device),
            m.to(device), fc0.to(device), fc0v.to(device)
        )
        feat_sd = feat_sd.to(device) if feat_sd is not None else None
        feat_cd = feat_cd.to(device) if feat_cd is not None else None
        x_obs = x[..., :7]
        x_an = x[..., 7:]
        x_an_v = xv[..., 7:]
        pred = model(
            x_obs=x_obs,
            x_an=x_an,
            coords=coords,
            fc0=fc0,
            pos=pos,
            x_an_valid=x_an_v,
            fc0v=fc0v,
            feat_scada_derived=feat_sd,
            feat_cerra_derived=feat_cd,
        )
        preds.append(pred)
        ys.append(y)
        ms.append(m)
    pred_cat = torch.cat(preds, dim=0)
    y_cat = torch.cat(ys, dim=0)
    m_cat = torch.cat(ms, dim=0)
    val_mae = masked_mae(pred_cat, y_cat, m_cat).item()
    val_rmse = masked_rmse(pred_cat, y_cat, m_cat).item()
    return float(val_mae), float(val_rmse)


def build_coords(meta, L, device):
    xy = np.array(meta["turbine_xy"], dtype=np.float32)
    N = xy.shape[0]
    t = np.linspace(-1.0, 1.0, L, dtype=np.float32)[:, None]
    coords = []
    for i in range(L):
        ti = np.repeat(t[i : i + 1], N, axis=0)
        coords.append(np.concatenate([ti, xy], axis=1))
    coords = np.concatenate(coords, axis=0)
    return torch.tensor(coords, dtype=torch.float32, device=device)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="FNP Light 训练。结构/融合相关参数：fusion_before_fft, after_fft_fusion_method, nfl_layers, nfl_modes, nfl_modes_first, nfl_depth_scale, spectral_drop, nfl_4d_fft_dim, freq_conv_kernel, nfl_after_fft_path_mix, after_fft_identity_scale_init。"
    )
    ap.add_argument("--dataset", type=int, default=None, choices=[1, 2, 3], help="数据集 1/2/3，与 FNP_DATA_ROOT 二选一")
    ap.add_argument("--seed", type=int, default=None, help="全局随机种子（默认从环境 SEED 或 42）")
    ap.add_argument("--max_epochs", type=int, default=None, help="最大训练轮数（默认 100，与 baseline 统一；快速验证可传 1）")
    ap.add_argument("--F_cerra_derived", type=int, default=7, help="FNP Light：第三路 CERRA 派生维数 u,v,u_mean,v_mean,div,vort,dir_consistency（默认 7）")
    ap.add_argument("--F_scada_derived", type=int, default=9, help="FNP Light：第三路 SCADA 派生维数（默认由 scada_derived 是否含 along/lateral 决定：7 或 9）")
    ap.add_argument("--scada_derived_include_along_lateral", action="store_true", help="路3 SCADA 包含 along/lateral（9 维）；默认不包含（7 维）")
    ap.add_argument("--fusion_before_fft", type=lambda x: x.lower() == "true", default=True, metavar="true|false", help="FNP Light：融合时机，true=先 concat 再 FFT(默认)，false=先 FFT 再 concat")
    ap.add_argument("--no_4d", action="store_true", dest="no_4d", help="禁用 4D 输入，改用 3D concat+NFL；默认 4D，fusion_before_fft 选 before/after")
    ap.add_argument("--nfl_4d_fft_dim", type=str, default="time", choices=["time", "path", "hidden"], help="4D 时 FFT 维度：time=时间(默认)，path=路径(2K+2N)，hidden=特征 D")
    ap.add_argument("--d_time", type=int, default=None, help="时间维投影到 D_tem（与 --d_feature 同时指定时生效，d_model=D_tem*D_fea；如 16 强调时间步特征）")
    ap.add_argument("--d_feature", type=int, default=None, help="特征维投影到 D_fea（与 --d_time 同时指定时生效；如 8）")
    ap.add_argument("--nfl_layers", type=int, default=1, help="FNP Light：NFL 层数，0=不过 NFL 仅 concat+LayerNorm（纯 MLP 基线），默认 1")
    ap.add_argument("--nfl_modes", type=int, default=8, help="NFL 频域混合的 mode 数（TemporalFreqMixLayer/RefinePerSource4D 等），默认 8")
    ap.add_argument("--nfl_modes_first", type=int, default=None, help="第一层 NFL 的 mode 数（默认与 nfl_modes 一致）")
    ap.add_argument("--nfl_depth_scale", type=lambda x: x.lower() == "true", default=True, metavar="true|false", help="NFL 深层 residual_scale 是否按 1/sqrt(i+1) 缩放，默认 true")
    ap.add_argument("--nfl_fft_enabled", type=lambda x: x.lower() == "true", default=True, metavar="true|false", help="NFL 内是否启用 FFT；false 时 NFL 仅做 LayerNorm（时域），默认 true")
    ap.add_argument("--spectral_drop", type=float, default=0.0, help="NFL 频域 branch 的 dropout 概率，默认 0")
    ap.add_argument("--ablate_cerra", action="store_true", help="消融：去掉 NWP(CERRA)，仅用 SCADA")
    ap.add_argument("--ablate_scada", action="store_true", help="消融：去掉 SCADA，仅用 NWP(CERRA)")
    ap.add_argument("--ablate_derived", action="store_true", help="消融：去掉第三路派生特征（CERRA/SCADA 派生）")
    ap.add_argument("--ablate_along", action="store_true", help="消融：路3 SCADA 的 along 特征填 0")
    ap.add_argument("--ablate_lateral", action="store_true", help="消融：路3 SCADA 的 lateral 特征填 0")
    ap.add_argument("--ablate_cos_sa_sin_sa", action="store_true", help="消融：路3 SCADA 的 cos_sa/sin_sa 填 0")
    ap.add_argument("--ablate_cerra_dir_consistency", action="store_true", help="消融：路3 CERRA 的风向一致性填 0")
    ap.add_argument("--ablate_scada_derived_groups", nargs="*", choices=SCADA_DERIVED_GROUP_NAMES, default=None, metavar="GROUP", help="消融：路3 SCADA 按组填 0，可多选。组名: basic, along, lateral, alignment")
    ap.add_argument("--ablate_cerra_derived_groups", nargs="*", choices=CERRA_DERIVED_GROUP_NAMES, default=None, metavar="GROUP", help="消融：路3 CERRA 按组填 0，可多选。组名: wind, div_vort, dir_consistency")
    ap.add_argument("--cerra_scalar_mode", type=str, default="mag_sincos", help="FNP Light：CERRA 标量表示，如 mag_sincos（默认）")
    ap.add_argument("--scada_physics_mode", type=str, default="full", help="FNP Light：SCADA 物理特征模式，如 full（默认）")
    ap.add_argument("--patience", type=int, default=20, help="早停 patience（默认 20，与 baseline 统一）")
    ap.add_argument("--decoder_hidden", type=int, default=128, help="Decoder MLP 隐藏层宽度，baseline 对齐 128")
    ap.add_argument("--decoder_4d", action="store_true", dest="use_4d_decoder", help="使用 4D MLP 解码器（需 fusion_before_fft 且 use_4d），参数量更小")
    ap.add_argument("--decoder_4d_hidden", type=int, default=128, help="4D 解码器内部 MLP 隐藏维（默认 128）")
    ap.add_argument("--lr", type=float, default=1e-4, help="基础学习率（默认 1e-4），用于对比实验")
    ap.add_argument("--warmup_epochs", type=int, default=0, help="学习率 warmup 轮数（默认 0，与 main 一致）")
    ap.add_argument("--nfl_lr_scale", type=float, default=2.0, help="after_fft 时 NFL/path_mix/freq_conv 相对基础 lr 的倍数（默认 2.0），充分发挥频域融合")
    ap.add_argument("--freq_conv_kernel", type=int, default=0, help="after_fft 时沿频率维 1D Conv 的 kernel_size（0=关闭，3/5 等启用），学习频域特征")
    ap.add_argument("--nfl_after_fft_path_mix", type=int, default=None, help="after_fft 时 path_mix 沿路径维 1D Conv 的 kernel_size；不传时由 nfl_layers 决定（>=2 为 5 否则 3）")
    ap.add_argument("--after_fft_identity_scale_init", type=float, default=-1.0, help="4D after_fft 时域 identity 残差可学习 scale 的初始 logit（sigmoid 后为权重），默认 -1.0（约 0.27）")
    ap.add_argument("--after_fft_fusion_method", type=str, default="concat",
                    choices=["concat", "per_source_freq_gain", "path_mix", "per_freq_fusion_weights", "per_source_refine_then_fuse", "per_source_refine_then_fuse_path_mix", "low_high_freq_split"],
                    help="4D after_fft 频域融合方式，默认 concat（与原始行为一致）")
    ap.add_argument("--gpu", type=int, default=None, help="使用的 GPU 编号（设 CUDA_VISIBLE_DEVICES）")
    ap.add_argument("--num_workers", type=int, default=4, help="DataLoader 工作进程数，0=仅主进程（默认 4 以加速数据加载）")
    ap.add_argument("--cudnn_benchmark", action="store_true", help="开启 cuDNN benchmark 加速训练（略损可复现性）")
    ap.add_argument("--results_dir", type=str, default=None, help="结果 JSON 目录（相对项目根，不含 dataset{N}），如 results/fnp_light/ablation；不传则用 results/fnp/fnp_light/dataset{N}")
    ap.add_argument("--ckpt_dir", type=str, default=None, help="Checkpoint 目录（相对项目根，不含 dataset{N}），如 checkpoints/fnp_light/ablation；不传则用 checkpoints/fnp/fnp_light/dataset{N}")
    train_args, _ = ap.parse_known_args(argv)
    if getattr(train_args, "gpu", None) is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(train_args.gpu)
    seed = train_args.seed if train_args.seed is not None else int(os.environ.get("SEED", "42"))
    _set_seed(seed, cudnn_benchmark=getattr(train_args, "cudnn_benchmark", False))
    print("Using seed:", seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset_id = train_args.dataset
    if dataset_id is None:
        dataset_id = int(os.environ.get("DATASET", "1"))
    root_default = _data_root(ROOT, dataset_id)
    root = os.environ.get("FNP_DATA_ROOT", "").strip()
    if not root:
        root = root_default
    else:
        root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"FNP Light 数据目录不存在: {root}，默认: {root_default}")
    if not os.path.isfile(os.path.join(root, "X.npy")):
        for name in sorted(os.listdir(root)):
            sub = os.path.join(root, name)
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "X.npy")) and os.path.isfile(os.path.join(sub, "FC.npy")):
                root = sub
                break
    if not os.path.isfile(os.path.join(root, "X.npy")):
        raise FileNotFoundError(f"未在 {root} 下找到 X.npy、FC.npy 等 FNP Light 格式文件")
    dataset_name = f"dataset{dataset_id}"
    print("Data root:", root, "| dataset_name:", dataset_name)

    meta = json.load(open(os.path.join(root, "meta.json")))
    N = len(meta["turbine_ids"])
    L = int(meta["L"])
    H = int(meta["H"])
    K = int(meta.get("fnp_light_K") or meta["cerra"]["K"])
    print("N,L,H,K =", N, L, H, K)

    pos_np = np.load(os.path.join(root, "pos.npy")).astype(np.float32)
    pos = torch.tensor(pos_np, dtype=torch.float32, device=device)
    coords = build_coords(meta, L=H + 1, device=device)

    use_along = not getattr(train_args, "ablate_along", False)
    use_lateral = not getattr(train_args, "ablate_lateral", False)
    use_cos_sa_sin_sa = not getattr(train_args, "ablate_cos_sa_sin_sa", False)
    use_cerra_dir_consistency = not getattr(train_args, "ablate_cerra_dir_consistency", False)
    scada_derived_skip_along_lateral = not getattr(train_args, "scada_derived_include_along_lateral", False)
    ablate_sd_groups = getattr(train_args, "ablate_scada_derived_groups", None) or []
    ablate_cd_groups = getattr(train_args, "ablate_cerra_derived_groups", None) or []
    train_ds = WindDatasetScadaCerraS2(
        root=root, split="train", L=L, H=H, include_t0_cerra=True,
        use_along=use_along, use_lateral=use_lateral, use_cos_sa_sin_sa=use_cos_sa_sin_sa, use_cerra_dir_consistency=use_cerra_dir_consistency,
        scada_derived_skip_along_lateral=scada_derived_skip_along_lateral,
        ablate_scada_derived_groups=ablate_sd_groups, ablate_cerra_derived_groups=ablate_cd_groups,
    )
    val_ds = WindDatasetScadaCerraS2(
        root=root, split="val", L=L, H=H, include_t0_cerra=True,
        use_along=use_along, use_lateral=use_lateral, use_cos_sa_sin_sa=use_cos_sa_sin_sa, use_cerra_dir_consistency=use_cerra_dir_consistency,
        scada_derived_skip_along_lateral=scada_derived_skip_along_lateral,
        ablate_scada_derived_groups=ablate_sd_groups, ablate_cerra_derived_groups=ablate_cd_groups,
    )
    test_ds = WindDatasetScadaCerraS2(
        root=root, split="test", L=L, H=H, include_t0_cerra=True,
        use_along=use_along, use_lateral=use_lateral, use_cos_sa_sin_sa=use_cos_sa_sin_sa, use_cerra_dir_consistency=use_cerra_dir_consistency,
        scada_derived_skip_along_lateral=scada_derived_skip_along_lateral,
        ablate_scada_derived_groups=ablate_sd_groups, ablate_cerra_derived_groups=ablate_cd_groups,
    )
    num_workers = max(0, int(getattr(train_args, "num_workers", 4)))
    pin_mem = torch.cuda.is_available()
    train_ld = DataLoader(
        train_ds, batch_size=64, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0),
    )
    val_ld = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0))
    test_ld = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0))

    d_model = 128
    fusion_before_fft = getattr(train_args, "fusion_before_fft", True)
    use_4d = not getattr(train_args, "no_4d", False)
    nfl_4d_fft_dim = getattr(train_args, "nfl_4d_fft_dim", "time")
    nfl_layers_val = max(0, int(getattr(train_args, "nfl_layers", 1)))
    ablate_cerra = getattr(train_args, "ablate_cerra", False)
    ablate_scada = getattr(train_args, "ablate_scada", False)
    ablate_derived = getattr(train_args, "ablate_derived", False)
    cerra_scalar_mode = getattr(train_args, "cerra_scalar_mode", "mag_sincos")
    scada_physics_mode = getattr(train_args, "scada_physics_mode", "full")
    # after_fft 时默认启用 freq_conv=3、nfl_layers>=2 时 path_mix=5，以提升 nfl2 表现
    if fusion_before_fft:
        freq_conv_default, path_mix_default = 0, 3
    else:
        freq_conv_default = 3
        path_mix_default = 5 if nfl_layers_val >= 2 else 3
    path_mix_val = getattr(train_args, "nfl_after_fft_path_mix", None)
    if path_mix_val is None:
        path_mix_val = path_mix_default
    path_mix_val = max(0, int(path_mix_val))
    use_4d_decoder = getattr(train_args, "use_4d_decoder", False)
    if use_4d_decoder and (not fusion_before_fft or not use_4d):
        raise ValueError("--decoder_4d 需同时满足 fusion_before_fft=true 且 use_4d（勿传 --no_4d）")
    from models.fnp_light import FNPLight
    model = FNPLight(
        d_model=d_model,
        L=L,
        H=H,
        K=K,
        N=N,
        decoder_type="mlp",
        cerra_scalar_mode=cerra_scalar_mode,
        scada_physics_mode=scada_physics_mode,
        cerra_include_t0=True,
        F_cerra_derived=getattr(train_args, "F_cerra_derived", 7),
        F_scada_derived=7 if scada_derived_skip_along_lateral else getattr(train_args, "F_scada_derived", 9),
        fusion_before_fft=fusion_before_fft,
        spectral_drop=float(getattr(train_args, "spectral_drop", 0.0)),
        nfl_modes=max(1, int(getattr(train_args, "nfl_modes", 8))),
        nfl_modes_first=int(train_args.nfl_modes_first) if getattr(train_args, "nfl_modes_first", None) is not None else None,
        nfl_layers=nfl_layers_val,
        nfl_depth_scale=bool(getattr(train_args, "nfl_depth_scale", True)),
        nfl_after_fft_path_mix=path_mix_val,
        nfl_after_fft_freq_conv=max(0, int(getattr(train_args, "freq_conv_kernel", freq_conv_default))),
        after_fft_fusion_method=getattr(train_args, "after_fft_fusion_method", "concat"),
        after_fft_identity_scale_init=float(getattr(train_args, "after_fft_identity_scale_init", -1.0)),
        nfl_fft_enabled=bool(getattr(train_args, "nfl_fft_enabled", True)),
        use_4d=use_4d,
        nfl_4d_fft_dim=nfl_4d_fft_dim,
        d_time=getattr(train_args, "d_time", None),
        d_feature=getattr(train_args, "d_feature", None),
        ablate_cerra=ablate_cerra,
        ablate_scada=ablate_scada,
        ablate_derived=ablate_derived,
        decoder_hidden=getattr(train_args, "decoder_hidden", 128),
        use_4d_decoder=getattr(train_args, "use_4d_decoder", False),
        decoder_4d_hidden=getattr(train_args, "decoder_4d_hidden", 128),
    ).to(device)
    print(f"BENCH_PARAMS={sum(p.numel() for p in model.parameters())}")
    nfl_fft_enabled = bool(getattr(train_args, "nfl_fft_enabled", True))
    fusion_fft_suffix = "before_fft" if fusion_before_fft else "after_fft"
    after_fft_fusion = getattr(train_args, "after_fft_fusion_method", "concat")
    fusion_method_suffix = f"_{after_fft_fusion}" if (not fusion_before_fft and after_fft_fusion != "concat") else ""
    suffix_3d = "_3d" if not use_4d else ""
    suffix_4d_fft = f"_fft{nfl_4d_fft_dim}" if (use_4d and nfl_4d_fft_dim != "time") else ""
    suffix_no_fft = "_no_nfl_fft" if not nfl_fft_enabled else ""
    ablate_suffix = ""
    if ablate_cerra:
        ablate_suffix += "_no_nwp"
    if ablate_scada:
        ablate_suffix += "_no_scada"
    if ablate_derived:
        ablate_suffix += "_no_derived"
    suffix_decoder_4d = "_dec4d" if use_4d_decoder else ""
    ckpt_name = f"fnp_light_{fusion_fft_suffix}{fusion_method_suffix}{suffix_3d}{suffix_4d_fft}{suffix_no_fft}_nfl{nfl_layers_val}{suffix_decoder_4d}{ablate_suffix}_best.pt"
    model_label = f"FNP_light_{fusion_fft_suffix}{suffix_3d}{suffix_4d_fft}_nfl{nfl_layers_val}{suffix_decoder_4d}{ablate_suffix}"

    best_val = 1e9
    bad = 0
    patience = int(getattr(train_args, "patience", 20))
    max_epochs = train_args.max_epochs if train_args.max_epochs is not None else 100
    base_lr = float(getattr(train_args, "lr", 1e-4))
    weight_decay = 1e-4

    # after_fft 且 nfl_layers>=1 时对 NFL/path_mix 使用更高 lr；nfl_layers=0 时无 NFL 参数
    nfl_lr_scale = float(getattr(train_args, "nfl_lr_scale", 2.0))
    if not fusion_before_fft and nfl_layers_val > 0 and nfl_lr_scale != 1.0:
        nfl_params, other_params = [], []
        for n, p in model.named_parameters():
            if "nfl_" in n or "path_conv" in n or "path_mix_scale" in n or "freq_conv" in n or "after_fusion_4d" in n or "refine_cerra_4d" in n or "refine_scada_4d" in n or "refine_derived_cerra_4d" in n or "refine_derived_scada_4d" in n or "log_identity_scale_4d_after_fft" in n:
                nfl_params.append(p)
            else:
                other_params.append(p)
        if nfl_params:
            param_groups = [
                {"params": other_params, "lr": base_lr},
                {"params": nfl_params, "lr": base_lr * nfl_lr_scale},
            ]
            optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
            print(f"After-FFT: NFL/path_mix/freq_conv lr = {base_lr * nfl_lr_scale:.2e} (scale={nfl_lr_scale}), rest = {base_lr:.2e}")
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    # 与 main 一致：StepLR，无 warmup、无 cosine，早停仅当显式传 --patience
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    print(f"Schedule: StepLR(step_size=30, gamma=0.5), max_epochs={max_epochs}, early_stop patience={patience}")
    if getattr(train_args, "ckpt_dir", None):
        ckpt_dir = os.path.join(ROOT, train_args.ckpt_dir.strip("/"), f"dataset{dataset_id}")
    else:
        ckpt_dir = _ckpt_dir_fnp_light(ROOT, dataset_id)
    log_dir = os.path.join(ROOT, "logs", "fnp", dataset_name)
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    print("Ckpt:", ckpt_path, "| Log dir:", log_dir)

    for ep in range(1, max_epochs + 1):
        t0_ep = time.perf_counter() if ep == 1 else None
        model.train()
        loss_sum = torch.tensor(0.0, device=device)
        n_batches = 0
        for batch in train_ld:
            x, xv, y, m, fc0, fc0v, _, feat_sd, feat_cd = _unpack_batch(batch)
            x, xv, y, m, fc0, fc0v = (
                x.to(device), xv.to(device), y.to(device),
                m.to(device), fc0.to(device), fc0v.to(device)
            )
            feat_sd = feat_sd.to(device) if feat_sd is not None else None
            feat_cd = feat_cd.to(device) if feat_cd is not None else None
            x_obs = x[..., :7]
            x_an = x[..., 7:]
            x_an_v = xv[..., 7:]
            pred = model(x_obs=x_obs, x_an=x_an, coords=coords, fc0=fc0, pos=pos,
                        x_an_valid=x_an_v, fc0v=fc0v, feat_scada_derived=feat_sd, feat_cerra_derived=feat_cd)
            loss = masked_mae(pred, y, m)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum = loss_sum + loss.detach()
            n_batches += 1
        scheduler.step()
        train_mae = (loss_sum / max(n_batches, 1)).item()
        if ep == 1:
            print(f"BENCH_EPOCH_SEC={time.perf_counter() - t0_ep:.3f}")
        val_mae, val_rmse = eval_one(model, val_ld, device, coords, pos)
        print(
            f"[{model_label}][{dataset_name}] Ep {ep:03d} | "
            f"train_mae {train_mae:.4f} | val MAE {val_mae:.4f} RMSE {val_rmse:.4f}"
        )
        if val_mae < best_val - 1e-4:
            best_val = val_mae
            bad = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                print("Early stop. best val MAE =", best_val)
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_mae, test_rmse = eval_one(model, test_ld, device, coords, pos)
    print(f"[TEST][{model_label}][{dataset_name}] MAE {test_mae:.4f} | RMSE {test_rmse:.4f}")

    model.eval()
    preds, ys, ms = [], [], []
    with torch.no_grad():
        for batch in test_ld:
            x, xv, y, m, fc0, fc0v, _, feat_sd, feat_cd = _unpack_batch(batch)
            x, xv, y, m, fc0, fc0v = (
                x.to(device), xv.to(device), y.to(device),
                m.to(device), fc0.to(device), fc0v.to(device)
            )
            feat_sd = feat_sd.to(device) if feat_sd is not None else None
            feat_cd = feat_cd.to(device) if feat_cd is not None else None
            x_obs = x[..., :7]
            x_an = x[..., 7:]
            x_an_v = xv[..., 7:]
            pred = model(x_obs=x_obs, x_an=x_an, coords=coords, fc0=fc0, pos=pos,
                        x_an_valid=x_an_v, fc0v=fc0v, feat_scada_derived=feat_sd, feat_cerra_derived=feat_cd)
            preds.append(pred.cpu().numpy())
            ys.append(y.cpu().numpy())
            ms.append(m.cpu().numpy())
    pred_all = np.concatenate(preds, axis=0)
    y_all = np.concatenate(ys, axis=0)
    m_all = np.concatenate(ms, axis=0)
    metrics = _compute_metrics_by_horizon(pred_all, y_all, m_all)
    if getattr(train_args, "results_dir", None):
        results_dir_fnp = os.path.join(ROOT, train_args.results_dir.strip("/"), f"dataset{dataset_id}")
    else:
        results_dir_fnp = _results_dir_fnp_light(ROOT, dataset_id)
    os.makedirs(results_dir_fnp, exist_ok=True)
    suffix_3d_results = "_3d" if not use_4d else ""
    suffix_4d_fft_results = f"_fft{nfl_4d_fft_dim}" if (use_4d and nfl_4d_fft_dim != "time") else ""
    fusion_method_results = f"_{after_fft_fusion}" if (not fusion_before_fft and after_fft_fusion != "concat") else ""
    suffix_no_fft_results = "_no_nfl_fft" if not getattr(train_args, "nfl_fft_enabled", True) else ""
    suffix_decoder_4d_results = "_dec4d" if use_4d_decoder else ""
    results_name = f"fnp_light_{fusion_fft_suffix}{fusion_method_results}{suffix_3d_results}{suffix_4d_fft_results}{suffix_no_fft_results}_nfl{nfl_layers_val}{suffix_decoder_4d_results}{ablate_suffix}"
    _save_results_json(
        results_dir_fnp,
        results_name,
        metrics,
        dataset_name,
        fusion_before_fft=fusion_before_fft,
        nfl_layers=nfl_layers_val,
        ablate_cerra=ablate_cerra,
        ablate_scada=ablate_scada,
        ablate_derived=ablate_derived,
        ablate_along=getattr(train_args, "ablate_along", False),
        ablate_lateral=getattr(train_args, "ablate_lateral", False),
        ablate_cos_sa_sin_sa=getattr(train_args, "ablate_cos_sa_sin_sa", False),
        ablate_cerra_dir_consistency=getattr(train_args, "ablate_cerra_dir_consistency", False),
        ablate_scada_derived_groups=getattr(train_args, "ablate_scada_derived_groups", None) or [],
        ablate_cerra_derived_groups=getattr(train_args, "ablate_cerra_derived_groups", None) or [],
        after_fft_fusion_method=after_fft_fusion if not fusion_before_fft else None,
        nfl_modes=getattr(train_args, "nfl_modes", None),
        nfl_after_fft_path_mix=path_mix_val if not fusion_before_fft else None,
        freq_conv_kernel=getattr(train_args, "freq_conv_kernel", None),
        after_fft_identity_scale_init=getattr(train_args, "after_fft_identity_scale_init", None) if not fusion_before_fft else None,
        spectral_drop=getattr(train_args, "spectral_drop", None),
        nfl_depth_scale=getattr(train_args, "nfl_depth_scale", None),
        nfl_fft_enabled=getattr(train_args, "nfl_fft_enabled", None),
    )
    print("Saved metrics to", os.path.join(results_dir_fnp, f"{results_name}.json"))


if __name__ == "__main__":
    main()
