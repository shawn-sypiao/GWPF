#!/usr/bin/env python3
"""
FNP Latest（FNPLightBeforeFFT）训练：仅 before_fft 分支，MLP/FFT 维度 128，用于验证 fnp_latest 自包含代码。
不依赖 models.fnp_light；数据与 train_fnp_light 相同（data/dataset{N}/fnp_light）。
用法：
  python tools/train_fnp_latest.py --dataset 1
  python tools/train_fnp_latest.py --dataset 1 --dataset 2 --dataset 3
  python tools/train_fnp_latest.py --datasets 1 2 3
"""
from __future__ import annotations

import os
import sys
import json
import random
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.chdir(ROOT)



def _data_root(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "data", f"dataset{dataset_id}", "fnp_light")


def _ckpt_dir(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "checkpoints", "fnp_latest", f"dataset{dataset_id}")


def _results_dir(project_root: str, dataset_id: int) -> str:
    return os.path.join(project_root, "results", "fnp_latest", f"dataset{dataset_id}")


def _set_seed(seed: int, cudnn_benchmark: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not cudnn_benchmark
    torch.backends.cudnn.benchmark = cudnn_benchmark


def build_coords(meta, L: int, device):
    xy = np.array(meta["turbine_xy"], dtype=np.float32)
    N = xy.shape[0]
    t = np.linspace(-1.0, 1.0, L, dtype=np.float32)[:, None]
    coords = []
    for i in range(L):
        ti = np.repeat(t[i : i + 1], N, axis=0)
        coords.append(np.concatenate([ti, xy], axis=1))
    coords = np.concatenate(coords, axis=0)
    return torch.tensor(coords, dtype=torch.float32, device=device)


def _compute_metrics_by_horizon(pred, y, mask=None):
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


def masked_mae(pred, y, m):
    return (m * (pred - y).abs()).sum() / (m.sum() + 1e-6)


def masked_rmse(pred, y, m):
    return torch.sqrt((m * (pred - y) ** 2).sum() / (m.sum() + 1e-6))


def _unpack_batch(batch):
    x, xv, y, m, fc0, fc0v = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
    feat_scada_derived = batch[7] if len(batch) > 7 else None
    feat_cerra_derived = batch[8] if len(batch) > 8 else None
    return x, xv, y, m, fc0, fc0v, feat_scada_derived, feat_cerra_derived


@torch.no_grad()
def eval_one(model, loader, device, coords, pos):
    model.eval()
    preds, ys, ms = [], [], []
    for batch in loader:
        x, xv, y, m, fc0, fc0v, feat_sd, feat_cd = _unpack_batch(batch)
        x, xv, y, m, fc0, fc0v = x.to(device), xv.to(device), y.to(device), m.to(device), fc0.to(device), fc0v.to(device)
        feat_sd = feat_sd.to(device) if feat_sd is not None else None
        feat_cd = feat_cd.to(device) if feat_cd is not None else None
        x_obs = x[..., :7]
        x_an = x[..., 7:]
        x_an_v = xv[..., 7:]
        pred = model(x_obs=x_obs, x_an=x_an, coords=coords, fc0=fc0, pos=pos, x_an_valid=x_an_v, fc0v=fc0v,
                     feat_scada_derived=feat_sd, feat_cerra_derived=feat_cd)
        preds.append(pred)
        ys.append(y)
        ms.append(m)
    pred_cat = torch.cat(preds, dim=0)
    y_cat = torch.cat(ys, dim=0)
    m_cat = torch.cat(ms, dim=0)
    val_mae = masked_mae(pred_cat, y_cat, m_cat).item()
    val_rmse = masked_rmse(pred_cat, y_cat, m_cat).item()
    return float(val_mae), float(val_rmse)


try:
    from datasets.wind_dataset_scada_cerra_s2_fnp import WindDatasetScadaCerraS2
except Exception:
    sys.path.insert(0, os.path.join(ROOT, "newcode"))
    from datasets.wind_dataset_scada_cerra_s2_FnpOnlyAnalysis import WindDatasetScadaCerraS2


def run_one_dataset(dataset_id: int, args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_default = _data_root(ROOT, dataset_id)
    root = os.environ.get("FNP_DATA_ROOT", "").strip() or root_default
    if not root:
        root = root_default
    else:
        root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"数据目录不存在: {root}")
    if not os.path.isfile(os.path.join(root, "X.npy")):
        for name in sorted(os.listdir(root)):
            sub = os.path.join(root, name)
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "X.npy")) and os.path.isfile(os.path.join(sub, "FC.npy")):
                root = sub
                break
    if not os.path.isfile(os.path.join(root, "X.npy")):
        raise FileNotFoundError(f"未在 {root} 下找到 X.npy、FC.npy")
    dataset_name = f"dataset{dataset_id}"
    meta = json.load(open(os.path.join(root, "meta.json")))
    N = len(meta["turbine_ids"])
    L = int(meta["L"])
    H = int(meta["H"])
    K = int(meta.get("fnp_light_K") or meta["cerra"]["K"])
    F_cerra_derived = getattr(args, "F_cerra_derived", 7)
    # 与 WindDatasetScadaCerraS2 默认一致：scada_derived_skip_along_lateral=True 时返回 7 维
    F_scada_derived = 7 if not getattr(args, "scada_derived_include_along_lateral", False) else getattr(args, "F_scada_derived", 9)
    print(f"[{dataset_name}] N,L,H,K = {N},{L},{H},{K} | F_cerra_derived={F_cerra_derived} F_scada_derived={F_scada_derived}")

    pos_np = np.load(os.path.join(root, "pos.npy")).astype(np.float32)
    pos = torch.tensor(pos_np, dtype=torch.float32, device=device)
    coords = build_coords(meta, L=H + 1, device=device)

    train_ds = WindDatasetScadaCerraS2(root=root, split="train", L=L, H=H, include_t0_cerra=True)
    val_ds = WindDatasetScadaCerraS2(root=root, split="val", L=L, H=H, include_t0_cerra=True)
    test_ds = WindDatasetScadaCerraS2(root=root, split="test", L=L, H=H, include_t0_cerra=True)
    num_workers = max(0, int(getattr(args, "num_workers", 4)))
    pin_mem = torch.cuda.is_available()
    train_ld = DataLoader(
        train_ds, batch_size=64, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0),
    )
    val_ld = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0))
    test_ld = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=(num_workers > 0))

    from models.fnp_latest import FNPLightBeforeFFT, FNPLightBeforeFFT4DDecoder
    d_model = int(getattr(args, "d_model", 128))
    nfl_layers = max(0, int(getattr(args, "nfl_layers", 1)))
    use_4d_decoder = (getattr(args, "decoder", "mlp") == "4d")
    common = dict(
        d_model=d_model,
        L=L,
        H=H,
        K=K,
        N=N,
        F_cerra_derived=F_cerra_derived,
        F_scada_derived=F_scada_derived,
        nfl_modes=max(1, int(getattr(args, "nfl_modes", 8))),
        nfl_layers=nfl_layers,
        nfl_fft_enabled=bool(getattr(args, "nfl_fft_enabled", True)),
        nfl_4d_fft_dim=getattr(args, "nfl_4d_fft_dim", "time"),
        cerra_include_t0=True,
        H_out=6,
    )
    if use_4d_decoder:
        model = FNPLightBeforeFFT4DDecoder(**common).to(device)
        decoder_tag = "4d"
    else:
        model = FNPLightBeforeFFT(decoder_hidden=getattr(args, "decoder_hidden", 128), **common).to(device)
        decoder_tag = f"decoder{getattr(args, 'decoder_hidden', 128)}"
    total_params = sum(p.numel() for p in model.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    print(f"BENCH_PARAMS={total_params}")
    print(f"Model params: {total_params:,} (decoder: {dec_params:,})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(getattr(args, "lr", 1e-4)), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    max_epochs = int(getattr(args, "max_epochs", 100))
    patience = int(getattr(args, "patience", 20))
    ckpt_dir = _ckpt_dir(ROOT, dataset_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_name = f"fnp_latest_{decoder_tag}_nfl{nfl_layers}_best.pt"
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    best_val = 1e9
    bad = 0

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter() if ep == 1 else None
        model.train()
        loss_sum = torch.tensor(0.0, device=device)
        n_batches = 0
        for batch in train_ld:
            x, xv, y, m, fc0, fc0v, feat_sd, feat_cd = _unpack_batch(batch)
            x, xv, y, m, fc0, fc0v = x.to(device), xv.to(device), y.to(device), m.to(device), fc0.to(device), fc0v.to(device)
            feat_sd = feat_sd.to(device) if feat_sd is not None else None
            feat_cd = feat_cd.to(device) if feat_cd is not None else None
            x_obs, x_an = x[..., :7], x[..., 7:]
            x_an_v = xv[..., 7:]
            pred = model(x_obs=x_obs, x_an=x_an, coords=coords, fc0=fc0, pos=pos, x_an_valid=x_an_v, fc0v=fc0v,
                         feat_scada_derived=feat_sd, feat_cerra_derived=feat_cd)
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
            print(f"BENCH_EPOCH_SEC={time.perf_counter() - t0:.3f}")
        val_mae, val_rmse = eval_one(model, val_ld, device, coords, pos)
        print(f"[fnp_latest][{dataset_name}] Ep {ep:03d} | train_mae {train_mae:.4f} | val MAE {val_mae:.4f} RMSE {val_rmse:.4f}")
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
    print(f"[TEST][fnp_latest][{dataset_name}] MAE {test_mae:.4f} | RMSE {test_rmse:.4f}")

    model.eval()
    preds, ys, ms = [], [], []
    with torch.no_grad():
        for batch in test_ld:
            x, xv, y, m, fc0, fc0v, feat_sd, feat_cd = _unpack_batch(batch)
            x, xv, y, m, fc0, fc0v = x.to(device), xv.to(device), y.to(device), m.to(device), fc0.to(device), fc0v.to(device)
            feat_sd = feat_sd.to(device) if feat_sd is not None else None
            feat_cd = feat_cd.to(device) if feat_cd is not None else None
            x_obs, x_an = x[..., :7], x[..., 7:]
            x_an_v = xv[..., 7:]
            pred = model(x_obs=x_obs, x_an=x_an, coords=coords, fc0=fc0, pos=pos, x_an_valid=x_an_v, fc0v=fc0v,
                         feat_scada_derived=feat_sd, feat_cerra_derived=feat_cd)
            preds.append(pred.cpu().numpy())
            ys.append(y.cpu().numpy())
            ms.append(m.cpu().numpy())
    pred_all = np.concatenate(preds, axis=0)
    y_all = np.concatenate(ys, axis=0)
    m_all = np.concatenate(ms, axis=0)
    metrics = _compute_metrics_by_horizon(pred_all, y_all, m_all)
    results_dir = _results_dir(ROOT, dataset_id)
    os.makedirs(results_dir, exist_ok=True)
    results_name = f"fnp_latest_{decoder_tag}_nfl{nfl_layers}"
    path = os.path.join(results_dir, f"{results_name}.json")
    payload = {"model": results_name, "dataset": dataset_name, "normalized": metrics, "decoder": decoder_tag}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("Saved", path)


def main():
    ap = argparse.ArgumentParser(description="FNP Latest (FNPLightBeforeFFT) 训练，decoder_hidden=64，自包含不依赖 fnp_light")
    ap.add_argument("--dataset", type=int, action="append", default=None, help="dataset id，可多次指定")
    ap.add_argument("--datasets", type=int, nargs="+", default=None, help="例如 --datasets 1 2 3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--nfl_layers", type=int, default=1)
    ap.add_argument("--F_cerra_derived", type=int, default=7)
    ap.add_argument("--F_scada_derived", type=int, default=9)
    ap.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "4d"], help="mlp=原 MLP decoder；4d=4D MLP (d_t->H, 2K+2N->N, D->1)，参数量更小")
    ap.add_argument("--decoder_hidden", type=int, default=128, help="Decoder MLP 隐藏层宽度（仅 --decoder mlp 时有效）")
    ap.add_argument("--num_workers", type=int, default=4, help="DataLoader 工作进程数，0=仅主进程（默认 4 以加速数据加载）")
    ap.add_argument("--cudnn_benchmark", action="store_true", help="开启 cuDNN benchmark 加速训练（略损可复现性）")
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    _set_seed(args.seed, cudnn_benchmark=getattr(args, "cudnn_benchmark", False))
    ids = args.datasets if args.datasets is not None else (args.dataset if args.dataset else [1])
    for did in ids:
        run_one_dataset(did, args)


if __name__ == "__main__":
    main()
