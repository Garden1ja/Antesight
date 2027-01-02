# 模型清单 / Networks

权重在 Releases 的安装包里（`Antesight/models/`），按 [MODEL_LICENSE.md](../MODEL_LICENSE.md) 使用。
The weights are in the package on the Releases page (`Antesight/models/`), under [MODEL_LICENSE.md](../MODEL_LICENSE.md).

| 文件 / File | 用在哪里 / Used for |
|---|---|
| `w17r0/ckpts/ckpt_final.pt` | 其他牌组与赌注的自动打牌不搜索时，盲注内用 `model`，盲注外用 `outside` / No search on other decks or stakes uses `model` inside blinds and `outside` elsewhere |
| `adv_a2/ckpt_final.pt`, `w17r0/cb-r1_a2.fit.npz` | 盲注外的顾问与校准参数 / advisor and calibration parameters outside blinds |
| `s1/ckpts/ckpt_final.pt` | 建议模式、搜索候选和推演 / advice, search candidates and rollouts |
| `u3`, `tQ`, `m578`（各 `ckpts/ckpt_final.pt`） | 深度搜索使用的其他网络 / further networks used by the deep search |
| `heads155/head_s1m.pt`, `heads155/head_u3m.pt` | 深度搜索的整局胜率估计 / win estimates used by the deep search |
| `win_head_s1.pt` | 整局胜率估计 / estimate of the chance to win the run |
| `fa3/average.pt` | 蓝色牌组金注的自动打牌，不搜索、轻度搜索和“搜索” / Blue Deck, Gold Stake Auto-play with No search, Light search or Search |

深度搜索沿用原有模型，设置见 `deep.txt`。此功能为实验性功能，不推荐日常使用。
Deep uses the previous model family and the settings in `deep.txt`. It is experimental and not recommended for everyday play.
