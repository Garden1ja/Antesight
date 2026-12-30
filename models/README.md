# 模型清单 / Networks

权重在 Releases 的安装包里（`Antesight/models/`），按 [MODEL_LICENSE.md](../MODEL_LICENSE.md) 使用。
The weights are in the package on the Releases page (`Antesight/models/`), under [MODEL_LICENSE.md](../MODEL_LICENSE.md).

| 文件 / File | 用在哪里 / Used for |
|---|---|
| `w17r0/ckpts/ckpt_final.pt` | 自动打牌不搜索时，盲注内用 `model`，盲注外用 `outside` / No search in Auto-play uses `model` inside blinds and `outside` elsewhere |
| `adv_a2/ckpt_final.pt`, `w17r0/cb-r1_a2.fit.npz` | 盲注外的顾问与校准参数 / advisor and calibration parameters outside blinds |
| `s1/ckpts/ckpt_final.pt` | 建议模式、搜索候选和推演 / advice, search candidates and rollouts |
| `w7b/ckpts/ckpt_final.pt` | 全程搜索使用的第二个网络 / second network used by the search everywhere |
| `u3`, `tQ`, `m578`（各 `ckpts/ckpt_final.pt`） | 深度搜索使用的其他网络 / further networks used by the deep search |
| `heads155/head_s1m.pt`, `heads155/head_u3m.pt` | 深度搜索的整局胜率估计 / win estimates used by the deep search |
| `win_head_s1.pt` | 整局胜率估计 / estimate of the chance to win the run |

每套策略网络有 1,645 万参数。全程和深度搜索分别沿用 `w7b` 和 `m578`。`agent/src/antezero_agent/ours/strongest.py` 从 `everywhere.txt` 和 `deep.txt` 读取设置。实验构建可给 `package/build_package.py` 加 `--search-w17r0`，两档的 `--small` 和 `--voter` 会同时改用 `w17r0` 的盲注内权重。发布包默认关闭此开关。

Each policy has 16.45 million parameters. Everywhere still uses `w7b` and Deep uses `m578`. The search settings in `everywhere.txt` and `deep.txt` are read by `agent/src/antezero_agent/ours/strongest.py`. For experimental builds, pass `--search-w17r0` to `package/build_package.py` to use the inner weights of `w17r0` for both `--small` and `--voter` in both modes. The switch is off by default.
