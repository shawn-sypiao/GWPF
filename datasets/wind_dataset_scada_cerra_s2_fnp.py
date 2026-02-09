# datasets/wind_dataset_scada_cerra_s2_fnp.py
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def _div_vort_linear(u: np.ndarray, v: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    """从 K 点 (u,v) 与坐标 xy (K,2) 做线性拟合得 du/dx, du/dy, dv/dx, dv/dy，返回 div, vort。"""
    K = xy.shape[0]
    if K < 3:
        return 0.0, 0.0
    ones = np.ones((K, 1), dtype=np.float64)
    X = np.hstack([ones, xy.astype(np.float64)])
    try:
        beta_u, *_ = np.linalg.lstsq(X, np.nan_to_num(u).astype(np.float64), rcond=None)
        beta_v, *_ = np.linalg.lstsq(X, np.nan_to_num(v).astype(np.float64), rcond=None)
        du_dx, du_dy = float(beta_u[1]), float(beta_u[2])
        dv_dx, dv_dy = float(beta_v[1]), float(beta_v[2])
        div = du_dx + dv_dy
        vort = dv_dx - du_dy
        return div, vort
    except Exception:
        return 0.0, 0.0


# 路3 派生维数：SCADA 9 = dP3,nac_sin,nac_cos,cos_mis,sin_mis,along,lateral,cos_sa,sin_sa；CERRA 7 = u,v,u_mean,v_mean,div,vort,dir_consistency
F_SCADA_DERIVED_DEFAULT = 9
F_CERRA_DERIVED_DEFAULT = 7
# 消融时填 0 的列索引（0-based）：SCADA 5=along, 6=lateral, 7=cos_sa, 8=sin_sa；CERRA 6=dir_consistency
IDX_ALONG, IDX_LATERAL, IDX_COS_SA, IDX_SIN_SA = 5, 6, 7, 8
IDX_CERRA_DIR_CONSISTENCY = 6

# 物理变量分组，用于按组消融（--ablate_scada_derived_groups / --ablate_cerra_derived_groups）
# SCADA 路3：basic=偏航/功率变化, along=沿风向位移, lateral=横向位移, alignment=现场与背景场夹角
SCADA_DERIVED_GROUPS = {
    "basic": [0, 1, 2, 3, 4],       # dP3, nac_sin, nac_cos, cos_mis, sin_mis
    "along": [5],                   # along
    "lateral": [6],                 # lateral
    "alignment": [7, 8],            # cos_sa, sin_sa
}
# 当 scada_derived_skip_along_lateral=True（默认）时，路3 SCADA 仅 7 维（无 along/lateral），组索引如下
SCADA_DERIVED_GROUPS_NO_ALONG_LATERAL = {
    "basic": [0, 1, 2, 3, 4],     # dP3, nac_sin, nac_cos, cos_mis, sin_mis
    "alignment": [5, 6],           # cos_sa, sin_sa
}
# CERRA 路3：wind=风分量与区域平均, div_vort=空间微分, dir_consistency=风向一致性
CERRA_DERIVED_GROUPS = {
    "wind": [0, 1, 2, 3],          # u, v, u_mean, v_mean
    "div_vort": [4, 5],            # div, vort
    "dir_consistency": [6],        # dir_consistency
}
SCADA_DERIVED_GROUP_NAMES = tuple(SCADA_DERIVED_GROUPS.keys())
CERRA_DERIVED_GROUP_NAMES = tuple(CERRA_DERIVED_GROUPS.keys())

class WindDatasetScadaCerraS2(Dataset):
    """
    S2 Dataset（与 data/dataset{N}/fnp_light 的 FNP Light 格式一致）:

      x    : (L,N,Fx)    history，FNP Light 时 Fx=7（仅 SCADA）
      xv   : (L,N,Fx)    0/1 valid mask
      y    : (H,N)       target power (normalized)
      m    : (H,N)       supervision mask

      fc0  : 若 shared_grid：FC 已含 t0 分析，形状 (H+1,K,4)，第 0 步即 t0
             否则：(H,N,K,4)，include_t0_cerra 时从 x 拼 t0
      fc0v : 同上
      fc0_history : 若存在 FC_history.npy则为 (L,K,4) K 格点历史 L 步 t0，否则 None

    CERRA 格式: 最后一维 (speed, direction, u, v)。
    """
    def __init__(
        self,
        root="data/wind_scada_cerra_v1_s2",
        split="train",
        L=None,
        H=None,
        include_t0_cerra: bool = False,
        use_along: bool = True,
        use_lateral: bool = True,
        use_cos_sa_sin_sa: bool = True,
        use_cerra_dir_consistency: bool = True,
        scada_derived_skip_along_lateral: bool = True,
        ablate_scada_derived_groups: list | None = None,
        ablate_cerra_derived_groups: list | None = None,
    ):
        self.root = root
        self.use_along = bool(use_along)
        self.use_lateral = bool(use_lateral)
        self.scada_derived_skip_along_lateral = bool(scada_derived_skip_along_lateral)
        self.use_cos_sa_sin_sa = bool(use_cos_sa_sin_sa)
        self.use_cerra_dir_consistency = bool(use_cerra_dir_consistency)
        self.ablate_scada_derived_groups = list(ablate_scada_derived_groups or [])
        self.ablate_cerra_derived_groups = list(ablate_cerra_derived_groups or [])

        self.X   = np.load(f"{root}/X.npy",        mmap_mode="r")
        self.Xv  = np.load(f"{root}/X_valid.npy",  mmap_mode="r")
        self.Y   = np.load(f"{root}/Y.npy",        mmap_mode="r")
        self.M   = np.load(f"{root}/mask.npy",     mmap_mode="r")
        self.FC  = np.load(f"{root}/FC.npy",       mmap_mode="r")       # (T3,H,K,4) 或 (T3,H,N,K,4)
        self.FCv = np.load(f"{root}/FC_valid.npy", mmap_mode="r")

        fc_history_path = f"{root}/FC_history.npy"
        if os.path.exists(fc_history_path):
            self.FC_history = np.load(fc_history_path, mmap_mode="r")
            self.FC_history_v = np.load(f"{root}/FC_history_valid.npy", mmap_mode="r")
        else:
            self.FC_history = None
            self.FC_history_v = None

        meta = json.load(open(f"{root}/meta.json"))

        if L is None: L = int(meta.get("L", 9))
        if H is None: H = int(meta.get("H", 6))
        self.L, self.H = int(L), int(H)
        self.include_t0_cerra = bool(include_t0_cerra)
        self.fc_shared_grid = bool(meta.get("cerra", {}).get("shared_grid", False)) or (self.FC.ndim == 4)

        # K 点坐标（用于 CERRA 空间微分）：gp_lat/gp_lon → 米；若缺或全同则用 gp_dx_norm/gp_dy_norm（归一化相对位置）
        cerra = meta.get("cerra", {})
        gp_lat = cerra.get("gp_lat")
        gp_lon = cerra.get("gp_lon")
        self._cerra_ref_xy = None
        if gp_lat is not None and gp_lon is not None:
            lat = np.array(gp_lat, dtype=np.float64)
            lon = np.array(gp_lon, dtype=np.float64)
            if lat.size >= 3 and lon.size == lat.size:
                lat0, lon0 = lat[0], lon[0]
                scale_lon = 111320.0 * np.cos(np.deg2rad(lat0))
                dx_m = (lon - lon0) * scale_lon
                dy_m = (lat - lat0) * 111320.0
                ref = np.stack([dx_m, dy_m], axis=1).astype(np.float32)
                if np.std(ref[:, 0]) > 1e-9 or np.std(ref[:, 1]) > 1e-9:
                    self._cerra_ref_xy = ref
        if self._cerra_ref_xy is None and cerra.get("gp_dx_norm") is not None and cerra.get("gp_dy_norm") is not None:
            dx_n = np.array(cerra["gp_dx_norm"], dtype=np.float32)
            dy_n = np.array(cerra["gp_dy_norm"], dtype=np.float32)
            if dx_n.size >= 3 and dy_n.size == dx_n.size and (np.std(dx_n) > 1e-9 or np.std(dy_n) > 1e-9):
                self._cerra_ref_xy = np.stack([dx_n, dy_n], axis=1).astype(np.float32)

        # 风机平面坐标 (N,2)，用于 along/lateral；无则 None，对应特征填 0
        self._turbine_xy = None
        if meta.get("turbine_xy"):
            xy_arr = np.array(meta["turbine_xy"], dtype=np.float32)
            if xy_arr.ndim == 2 and xy_arr.shape[0] >= 1:
                self._turbine_xy = xy_arr

        self.ratio  = int(meta["ratio_x_to_y"])
        self.offset = int(meta["offset_hours"])
        splits = meta["splits"]

        if split == "train":
            x0, x1 = splits["train_x"]; y0, y1 = splits["train_y"]
            allowed_years = set(meta.get("train_years", [2016,2017,2018])) or {2016,2017,2018}
        elif split == "val":
            x0, x1 = splits["val_x"];   y0, y1 = splits["val_y"]
            allowed_years = {2019}
        else:
            x0, x1 = splits["test_x"];  y0, y1 = splits["test_y"]
            allowed_years = {2020}

        self.x0, self.x1 = int(x0), int(min(x1, self.X.shape[0]))
        self.y0, self.y1 = int(y0), int(min(y1, self.Y.shape[0]))

        self.x_start = np.datetime64(meta["x_start"])
        self.x_step  = np.timedelta64(int(meta["x_step_hours"]), "h")

        idxs = []
        for x_idx in range(self.x0, self.x1):
            if x_idx < (self.L - 1):
                continue
            y_idx = self.offset + x_idx * self.ratio
            if (y_idx + self.H) >= len(self.Y):
                continue

            x_time = self.x_start + x_idx * self.x_step
            y_end_time = x_time + np.timedelta64(self.H, "h")
            if int(str(y_end_time)[:4]) not in allowed_years:
                continue

            if (y_idx + self.H) >= self.y1 or (y_idx + 1) < self.y0:
                continue

            idxs.append(x_idx)

        self.idxs = idxs

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        x_idx = self.idxs[k]
        y_idx = self.offset + x_idx * self.ratio

        x  = self.X [x_idx - self.L + 1 : x_idx + 1]        # (L,N,Fx)
        xv = self.Xv[x_idx - self.L + 1 : x_idx + 1]        # (L,N,Fx)
        y  = self.Y [y_idx + 1 : y_idx + self.H + 1]        # (H,N)
        m  = self.M [y_idx + 1 : y_idx + self.H + 1]        # (H,N)

        if self.fc_shared_grid:
            fc0  = self.FC [x_idx]   # (H+1,K,4)，第 0 步为 t0 分析，已含在 FC 中
            fc0v = self.FCv[x_idx]
        else:
            fc0  = self.FC [x_idx]   # (H,N,K,4)
            fc0v = self.FCv[x_idx]
            if self.include_t0_cerra:
                Fx = x.shape[-1]
                K = (Fx - 7) // 4
                if K > 0:
                    x_last = x[-1]
                    xv_last = xv[-1]
                    N = x.shape[1]
                    t0_cerra = x_last[:, 7 : 7 + K * 4].reshape(N, K, 4)
                    t0_cerra_v = xv_last[:, 7 : 7 + K * 4].reshape(N, K, 4)
                    fc0 = np.concatenate([t0_cerra[None, ...], fc0], axis=0)
                    fc0v = np.concatenate([t0_cerra_v[None, ...], fc0v], axis=0)

        # 第三路派生：SCADA 9 维 = dP3,nac_sin,nac_cos,cos_mis,sin_mis,along,lateral,cos_sa,sin_sa；CERRA 7 维 = u,v,u_mean,v_mean,div,vort,dir_consistency
        # x: (L,N,7) = [P3, dP3, W3, dir_sin, dir_cos, nac_sin, nac_cos]
        dp3 = x[..., 1:2]
        dir_sin, dir_cos = x[..., 3:4], x[..., 4:5]
        nac_sin, nac_cos = x[..., 5:6], x[..., 6:7]
        w3 = x[..., 2:3]
        cos_mis = np.nan_to_num(dir_cos * nac_cos + dir_sin * nac_sin, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        sin_mis = np.nan_to_num(dir_sin * nac_cos - dir_cos * nac_sin, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # along, lateral: (L,N,1) 各一维；无 turbine_xy 或消融时填 0
        u_sc = np.nan_to_num(-w3 * dir_sin, nan=0.0, posinf=0.0, neginf=0.0)
        v_sc = np.nan_to_num(-w3 * dir_cos, nan=0.0, posinf=0.0, neginf=0.0)
        along = np.zeros((x.shape[0], x.shape[1], 1), dtype=np.float32)
        lateral = np.zeros((x.shape[0], x.shape[1], 1), dtype=np.float32)
        if self._turbine_xy is not None and (self.use_along or self.use_lateral):
            xy = self._turbine_xy  # (N, 2)
            flow_u = float(np.nanmean(u_sc))
            flow_v = float(np.nanmean(v_sc))
            flow_norm = np.sqrt(flow_u * flow_u + flow_v * flow_v) + 1e-8
            fx, fy = flow_u / flow_norm, flow_v / flow_norm
            center = np.mean(xy, axis=0)
            delta = xy - center  # (N, 2)
            along_val = np.dot(delta, np.array([fx, fy], dtype=np.float32))  # (N,)
            perp_fx, perp_fy = -fy, fx
            lateral_val = np.dot(delta, np.array([perp_fx, perp_fy], dtype=np.float32))  # (N,)
            if self.use_along:
                along[..., 0] = np.broadcast_to(along_val, (x.shape[0], x.shape[1]))
            if self.use_lateral:
                lateral[..., 0] = np.broadcast_to(lateral_val, (x.shape[0], x.shape[1]))

        # cos_sa, sin_sa: 现场风与历史 CERRA 平均风夹角；需 FC_history，消融时填 0
        cos_sa = np.zeros((x.shape[0], x.shape[1], 1), dtype=np.float32)
        sin_sa = np.zeros((x.shape[0], x.shape[1], 1), dtype=np.float32)
        if self.FC_history is not None and self.use_cos_sa_sin_sa:
            fc0_history = self.FC_history[x_idx]  # (L, K, 4)
            for l in range(x.shape[0]):
                u_anm = float(np.nanmean(fc0_history[l, :, 2]))
                v_anm = float(np.nanmean(fc0_history[l, :, 3]))
                ab = np.sqrt(u_anm * u_anm + v_anm * v_anm) + 1e-8
                u_scl = u_sc[l, :, 0]
                v_scl = v_sc[l, :, 0]
                a = np.sqrt(u_scl * u_scl + v_scl * v_scl) + 1e-8
                cos_sa[l, :, 0] = np.nan_to_num((u_scl * u_anm + v_scl * v_anm) / (a * ab), nan=0.0, posinf=0.0, neginf=0.0)
                sin_sa[l, :, 0] = np.nan_to_num((u_scl * v_anm - v_scl * u_anm) / (a * ab), nan=0.0, posinf=0.0, neginf=0.0)

        if self.scada_derived_skip_along_lateral:
            feat_scada_derived = np.concatenate([dp3, nac_sin, nac_cos, cos_mis, sin_mis, cos_sa, sin_sa], axis=-1)  # (L,N,7)
        else:
            feat_scada_derived = np.concatenate([dp3, nac_sin, nac_cos, cos_mis, sin_mis, along, lateral, cos_sa, sin_sa], axis=-1)  # (L,N,9)

        # CERRA 派生 7 维：u, v, u_mean, v_mean, div, vort, dir_consistency
        u = np.asarray(fc0[..., 2], dtype=np.float32)
        v = np.asarray(fc0[..., 3], dtype=np.float32)
        if fc0.ndim == 3:
            # (H+1, K, 4)
            T, K = u.shape[0], u.shape[1]
            u_mean = np.nanmean(u, axis=1, keepdims=True)
            v_mean = np.nanmean(v, axis=1, keepdims=True)
            u_mean_bc = np.broadcast_to(u_mean, (T, K)).copy()
            v_mean_bc = np.broadcast_to(v_mean, (T, K)).copy()
            div = np.zeros((T, K), dtype=np.float32)
            vort = np.zeros((T, K), dtype=np.float32)
            if self._cerra_ref_xy is not None:
                for t in range(T):
                    d, vo = _div_vort_linear(u[t], v[t], self._cerra_ref_xy)
                    div[t, :] = d
                    vort[t, :] = vo
            dir_deg = np.asarray(fc0[..., 1], dtype=np.float32)
            dir_rad = np.deg2rad(np.nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
            s = np.nanmean(np.sin(dir_rad), axis=1, keepdims=True)
            c = np.nanmean(np.cos(dir_rad), axis=1, keepdims=True)
            dir_consistency = np.broadcast_to((s * s + c * c).astype(np.float32), (T, K)).copy()
            if not self.use_cerra_dir_consistency:
                dir_consistency[:] = 0.0
            feat_cerra_derived = np.stack([u, v, u_mean_bc, v_mean_bc, div, vort, dir_consistency], axis=-1)
        else:
            # (H+1, N, K, 4)：取风机 0 的 CERRA 做同一套派生
            T, N, K = u.shape[0], u.shape[1], u.shape[2]
            u_t = u[:, 0, :]
            v_t = v[:, 0, :]
            u_mean = np.nanmean(u_t, axis=1, keepdims=True)
            v_mean = np.nanmean(v_t, axis=1, keepdims=True)
            u_mean_bc = np.broadcast_to(u_mean, (T, K)).copy()
            v_mean_bc = np.broadcast_to(v_mean, (T, K)).copy()
            div = np.zeros((T, K), dtype=np.float32)
            vort = np.zeros((T, K), dtype=np.float32)
            if self._cerra_ref_xy is not None:
                for t in range(T):
                    d, vo = _div_vort_linear(u_t[t], v_t[t], self._cerra_ref_xy)
                    div[t, :] = d
                    vort[t, :] = vo
            fc0_t = fc0[:, 0, :, :]  # (H+1, K, 4)
            dir_deg = np.asarray(fc0_t[..., 1], dtype=np.float32)
            dir_rad = np.deg2rad(np.nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
            s = np.nanmean(np.sin(dir_rad), axis=1, keepdims=True)
            c = np.nanmean(np.cos(dir_rad), axis=1, keepdims=True)
            dir_consistency = np.broadcast_to((s * s + c * c).astype(np.float32), (T, K)).copy()
            if not self.use_cerra_dir_consistency:
                dir_consistency[:] = 0.0
            feat_cerra_derived = np.stack([u_t, v_t, u_mean_bc, v_mean_bc, div, vort, dir_consistency], axis=-1)
        feat_cerra_derived = np.nan_to_num(feat_cerra_derived, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # 按组消融：指定组对应的列填 0（默认无 along/lateral 时用 7 维组索引）
        _scada_groups = SCADA_DERIVED_GROUPS_NO_ALONG_LATERAL if self.scada_derived_skip_along_lateral else SCADA_DERIVED_GROUPS
        for g in self.ablate_scada_derived_groups:
            if g in _scada_groups:
                for idx in _scada_groups[g]:
                    feat_scada_derived[..., idx] = 0.0
        for g in self.ablate_cerra_derived_groups:
            if g in CERRA_DERIVED_GROUPS:
                for idx in CERRA_DERIVED_GROUPS[g]:
                    feat_cerra_derived[..., idx] = 0.0

        if self.FC_history is not None:
            fc0_history = self.FC_history[x_idx]   # (L,K,4)
            return (
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(xv, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
                torch.tensor(m, dtype=torch.float32),
                torch.tensor(fc0, dtype=torch.float32),
                torch.tensor(fc0v, dtype=torch.float32),
                torch.tensor(fc0_history, dtype=torch.float32),
                torch.tensor(feat_scada_derived, dtype=torch.float32),
                torch.tensor(feat_cerra_derived, dtype=torch.float32),
            )
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(xv, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(m, dtype=torch.float32),
            torch.tensor(fc0, dtype=torch.float32),
            torch.tensor(fc0v, dtype=torch.float32),
            None,
            torch.tensor(feat_scada_derived, dtype=torch.float32),
            torch.tensor(feat_cerra_derived, dtype=torch.float32),
        )
