# 模型清单 / Networks

权重在 Releases 的安装包里（`Antesight/models/`），按 [MODEL_LICENSE.md](../MODEL_LICENSE.md) 使用。
The weights are in the package on the Releases page (`Antesight/models/`), under [MODEL_LICENSE.md](../MODEL_LICENSE.md).

| 文件 / File | 用在哪里 / Used for |
|---|---|
| `w11v_14/ckpts/ckpt_final.pt` | 不搜索时使用的策略网络 / policy network used without search |
| `s1/ckpts/ckpt_final.pt` | 搜索中生成候选动作并进行推演的网络 / proposes candidate actions and plays the rollouts in search |
| `w7b/ckpts/ckpt_final.pt` | 全程搜索使用的第二个网络 / second network used by the search everywhere |
| `u3`, `tQ`, `m578`（各 `ckpts/ckpt_final.pt`） | 深度搜索使用的其他网络 / further networks used by the deep search |
| `heads155/head_s1m.pt`, `heads155/head_u3m.pt` | 深度搜索的整局胜率估计 / win estimates used by the deep search |
| `win_head_s1.pt` | 整局胜率估计 / estimate of the chance to win the run |

每个网络 1,645 万参数。`everywhere.txt` 和 `deep.txt` 是全程搜索和深度搜索的参数，由 `agent/src/antezero_agent/ours/strongest.py` 读取。
Every network has 16.45 million parameters. `everywhere.txt` and `deep.txt` hold the options of the search everywhere and of the deep search, read by `agent/src/antezero_agent/ours/strongest.py`.
