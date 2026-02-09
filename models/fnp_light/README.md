# FNP Light

风电功率预测的轻量模型：用 **SCADA 历史** + **CERRA 格点（共享 K 点）** 三路特征，编码后经 NFL 融合，解码得到未来 H 步各风机功率。

---

## 数据

- **目录**：`data/dataset{N}/fnp_light/`（由 `preprocess/build_fnp_light_dataset{1,2,3}.py` 从参考 `wind_fnp_s2_5y` 生成）。
- **主要文件**：
  - **X.npy** (T3, N, 7)：SCADA 历史，7 维为 P3, dP3, W3, dir_sin, dir_cos, nac_sin, nac_cos。
  - **FC.npy** (T3, H+1, K, 4)：CERRA，含 t0 分析 + 未来 H 步预报；4 维为 speed, direction, u, v。
  - **FC_history.npy** (T3, L, K, 4)：K 个格点历史 L 步的 t0 分析，用于路 3 派生（如 cos_sa/sin_sa）。预处理中从参考 X 按 FNP Light 的 K 提取，与 FC 同套格点。
- **Dataset**：`datasets/wind_dataset_scada_cerra_s2_fnp.py`，返回 x (L,N,7)、fc0 (H+1,K,4)、y (H,N) 等；若存在 `FC_history.npy` 会多返回 fc0_history (L,K,4)。

---

## 模型结构

1. **编码器（三路）**
   - **路 1**：SCADA 原始 (B, L, N, 7) → 时间压成 1 → Linear(7, D) → (B, N, D)。
   - **路 2**：CERRA 原始 (B, H+1, K, 4) → 时间压成 1 → Linear(4, D) → (B, K, D)。
   - **路 3**（可选）：SCADA 派生 (B, L, N, F_s) 与 CERRA 派生 (B, H+1, K, F_c)，各自时间压 1 再 MLP → (B, N, D)、(B, K, D)。
2. **融合**：由参数 `fusion_before_fft` 控制（见下）。
3. **解码器**：`z` (B, 2K+2N, D) flatten 成 (B, (2K+2N)*D)，用一个 MLP 映射为 N*H_out，reshape → (B, N, H_out) → (B, H_out, N)。

#### 融合时机：`fusion_before_fft`

- **`fusion_before_fft=True`（默认）**  
  - 先在节点维按 [路2, 路1, 路3_cerra, 路3_scada] **concat** → (B, 2K+2N, D)，再整段过 **NFL**（在 hidden 维做 FFT → complex linear + gain → irfft → 1d conv → norm）。  
  - **含义**：在「原始特征空间」里先拼成一条长序列，再用频域（hidden 维）对整段做混合。不同路的信息在 concat 后一起进 FFT，频域操作作用在「已混合」的表示上。

- **`fusion_before_fft=False`**  
  - 在 **NFL 内部**：先对四路**分别**在 hidden 维做 FFT，得到四段频域表示，再在节点维 **concat** 成 (B, 2K+2N, Df)；然后过 complex linear + gain → irfft → 1d conv；**identity 分支**为「原始四路 concat」(B, 2K+2N, D)；输出 = norm(identity + fft 分支)。  
  - **含义**：每路先独立进频域，再在频域里按节点拼成一条序列，Linear/conv 在「分路做完 FFT 再拼」的表示上做混合。原始 concat 通过 identity 保留，避免信息丢失。

**区别小结**：  
- **Before FFT**：先 concat 再 FFT → 频域看到的是「整条序列」的谱，跨路混合发生在 concat 之后、由 FFT 与后续层共同完成。  
- **After FFT**：先分路 FFT 再 concat → 频域看到的是「各路独立谱再拼起来」的序列，跨路混合主要由 concat 后的 Linear/conv 完成；identity 保留原始 concat，相当于一路「不过 FFT」的残差。  
- **After FFT 增强**：在频域对「路径维」(2K+2N) 做 1D Conv（`nfl_after_fft_path_mix`，默认 3），显式融合 CERRA/SCADA/派生多路，使 after_fft 相对 before_fft 的提升更明显；设为 0 可关闭。
- **频域特征学习**：沿频率维做 1D Conv（`nfl_after_fft_freq_conv` / `--freq_conv_kernel`，默认 0 关闭），在频域上混合相邻频率 bin，学习低/中/高频交互；设为 3 或 5 可启用。

构造时传入 `fusion_before_fft=True/False` 即可切换，例如：`FNPLight(..., fusion_before_fft=False)`。

---

## 输入输出

- **forward 必选**：`x_obs` (B,L,N,7)、`fc0` (B,H+1,K,4)、`coords`、`pos`。
- **forward 可选**：`feat_scada_derived` (B,L,N,F_s)、`feat_cerra_derived` (B,H+1,K,F_c)；不传则路 3 用零填充。
- **输出**：(B, H, N)，未来 H 步 N 台风机功率（与训练时 Y 的归一化一致）。

---

## 路 3 派生特征（如何计算）

路 3 在 **dataset/dataloader** 中预计算，再传入编码器。形状约定：**feat_scada_derived** (B, L, N, F_s)，**feat_cerra_derived** (B, T_cerra, K, F_c)，T_cerra 与 fc0 时间维一致。

### 仅 SCADA（x_obs）

- `u_sc = -W3 * dir_sin`，`v_sc = -W3 * dir_cos`
- **wind_speed_uv** = sqrt(u_sc² + v_sc² + eps)
- **cos_mis** = dir_cos·nac_cos + dir_sin·nac_sin（风与机舱夹角 cos）
- **sin_mis** = dir_sin·nac_cos - dir_cos·nac_sin

### SCADA + coords

- **flow_hat**：对 (B,L,N) 上 u_sc, v_sc 求平均后单位化。
- **along** = (xy - xy.mean(0)) · flow_hat，沿平均风向的位移 (N,) → 广播到 (B,L,N,1)。

### cos_sa / sin_sa（需 fc0_history）

对每步 l：参考风 `u_anm = mean(fc0_history[:, l, :, 2])`，`v_anm = mean(fc0_history[:, l, :, 3])`。  
`cos_sa = (u_sc*u_anm + v_sc*v_anm) / (|a||b|)`，`sin_sa = (u_sc*v_anm - v_sc*u_anm) / (|a||b|)`；|a|、|b| 接近 0 时置 0 防除零。

### CERRA 派生（fc0）

在 K 维聚合：K 均值 speed、K 均值 u/v 后单位化得 sin_dir/cos_dir、风向一致性等 → (B, T_cerra, K, F_c)。

### 建议的 F 顺序（feat_scada_derived）

1. wind_speed_uv (1)  
2. cos_mis (1)  
3. sin_mis (1)  
4. along (1)  
→ **F_s ≥ 4**。  
5. cos_sa (1)，sin_sa (1)  
→ **F_s = 6**。  

feat_cerra_derived 按需组，如 fc 平均 sin/cos、风向一致性等，与编码器 `F_cerra_derived` 一致即可。

---

## 数据与预处理（FC_history 来源）

- **参考数据 wind_fnp_s2_5y**：X.npy 形状 (T3, N, 7+K×4)，第 0 维为时间，每步含 SCADA(7) + CERRA analysis(K×4)。历史 L 步即对时间维切片。
- **FNP Light 预处理**：X 只保留前 7 列；从参考 X 按 **FNP Light 的 K**（dataset1 取风机 0 前 K 列，dataset2/3 按选点）用 `extract_cerra_history_from_ref`（`preprocess/fnp_light_select.py`）提取历史 L 步 t0 → **FC_history.npy** (T3, L, K, 4)。生成：`python preprocess/build_fnp_light_dataset1.py`（及 dataset2/3）。

---

## 使用

- **训练**：`python main.py train --model fnp_light --dataset 1 --gpu 0`（使用 data/dataset{N}/fnp_light 与 `models.fnp_light.FNPLight`）。
- 构造：`FNPLight(L=12, H=6, K=16, N=6, ...)`，K、N 与数据 meta 一致；`fusion_before_fft=True`（默认）为「先 concat 再 FFT」，`fusion_before_fft=False` 为「先分路 FFT 再 concat + identity」；`nfl_layers=1`（默认）为 NFL 层数，可增大以堆叠多层。
- **NFL 深度与 2–3 层最优**：默认 `nfl_depth_scale=True` 时，后续层使用递增的 `spectral_drop` 与递减的 `residual_scale`（1/√2, 1/√3, …），使 2–3 层时表现最佳、4–5 层收益递减。可选 `nfl_modes_first=4` 让首层仅用 4 个频率，单层略欠拟合，2–3 层形成多尺度。
- 训练时从 dataset 取 x, fc0, coords, pos, y；若启用路 3，在 dataloader 中按上节公式预计算派生特征并传入 `feat_scada_derived` / `feat_cerra_derived`。
- **训练策略（充分发挥 after_fft）**：`tools/train_fnp_light.py` 中默认 **warmup 10 轮** 后 **cosine 衰减至 max_epochs**（不再用 T_max=80 导致后半程 lr≈0）；**after_fft 时 NFL/path_mix 使用 2× 学习率**（`--nfl_lr_scale 2.0`），使频域融合与 path mix 学得更充分。可调 `--warmup_epochs`、`--nfl_lr_scale`。