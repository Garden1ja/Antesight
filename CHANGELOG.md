# Antesight 1.0.5.1

修复了蓝色牌组、金注自动打牌时，“搜索”档在只有一种合法出牌方式的局面下可能停止的问题。现在会直接执行唯一可用的动作。模型和各档思考时间保持不变。

**更新方法**　关闭游戏，下载并完整解压 `Antesight-1.0.5.1-windows.zip`，再运行新文件夹里的 `1-install.bat`。请勿下载 GitHub 自动生成的源码压缩包来安装游戏模组。

## English

Fixed an issue that could stop Auto-play in Search mode on Blue Deck at Gold Stake when only one legal play remained. The bot now takes that move directly. Models and time budgets are unchanged.

**To update**, close the game, download and fully extract `Antesight-1.0.5.1-windows.zip`, then run `1-install.bat` from the new folder. The source archives do not include the playable mod with its models.

# Antesight 1.0.5

下载 **Antesight-1.0.5-windows.zip**，关闭游戏，完整解压后运行 `1-install.bat`。源码压缩包不含模型。

蓝色牌组、金注的自动打牌更新了。不搜索、轻度搜索和“搜索”共用新版 fa3 网络。

- 不搜索直接选招。日常想多算几步，可以先试轻度搜索，每步搜索预算约 5 秒。“搜索”每步预算约 20 秒。个别步骤可能超时。
- 第一手全是暗牌时，每完成一副补牌就保存一次比较结果。时间到了，优先用已算完的结果。连一副也没算完时沿用初选。加载、动画和系统调度会增加实际等待。
- 修正了换首牌后金封蜡收入和石牌分数的估计。小丑槽满时，会考虑先卖一张再用“审判”。没有篝火且无法获利时，避免把刚买的塔罗牌立刻卖回去。
- 移除旧版的关键时和全程搜索。原来保存的这两个设置分别切换到轻度搜索和“搜索”。**实验性深度搜索不推荐日常使用**，一局可能需要数小时。建议模式和其他牌组、赌注沿用原有策略。
- 选择新档位后，当前一步会先完成。已安排的卖出和买入可以接着执行，商品或价格变化时重新计算。
- 深度搜索开始前内存不足时，改用“搜索”。选招中途耗尽内存时，改用“不搜索”重选当前一步。游戏会提示实际档位，本局内可手动换档。
- 模型许可更新为 1.2，允许第三方免费集成和再分发，须保留署名和许可。详见 MODEL_LICENSE.md。

## 模拟器测试

蓝色牌组、金注的模拟器实测结果如下。不搜索沿用此前的大样本测试。两个限时档使用相同的 256 个开局，按编号连续取样，未筛选种子。

| 自动打牌档位 | 胜率 | 局数 | 抽样误差 |
|---|---:|---:|---|
| 不搜索 | 93.76% | 65,536 | 标准误约 0.09 个百分点 |
| 轻度搜索 | 95.70% | 256 | 95% 区间 92.47%–97.58% |
| 搜索 | 97.27% | 256 | 95% 区间 94.46%–98.67% |

“搜索”赢了 249 局，“轻度搜索”赢了 245 局。两档有 12 局胜负不同，其中“搜索”赢了 8 局，“轻度搜索”赢了 4 局。样本较小，尚不能确定哪档更强。

两档成绩来自限时评测版。最终安装包尚未单独复测整局胜率。不同电脑在相同时间内能完成的模拟次数不同，实际表现可能有差异。

## English

Download **Antesight-1.0.5-windows.zip**, close the game, extract the entire archive and run `1-install.bat`. Source archives do not include the models.

Blue Deck on Gold Stake now uses the fa3 network for No search, Light search and Search in Auto-play. Light search budgets about 5 seconds per decision and Search about 20. Some decisions may take longer. Loading and animations can add time. With a fully face-down hand, the agent keeps the last complete comparison across moves, falling back to its first choice if none finishes.

The update improves estimates for Gold Seals and Stone Cards, considers making room for Judgement, and avoids selling a newly bought Tarot immediately at a loss or at cost unless Campfire is active. The bot checks the planned purchase after a sale when switching modes.

Saved Key moments and Everywhere preferences migrate to Light search and Search respectively. **Experimental deep search is not recommended for everyday play.** A run can take hours. Advice and other deck or stake combinations keep their previous policies. If memory is low before deep search starts, the bot uses Search. If memory runs out during a decision, it retries that move with No search. A message shows the active mode. You can switch again manually.

Model License 1.2 allows free integration and redistribution with attribution. See MODEL_LICENSE.md.

Blue Deck, Gold Stake simulator results. No search uses an earlier large sample. Both timed modes played the same 256 consecutive starts without seed screening.

| Auto-play mode | Win rate | Runs | Sampling uncertainty |
|---|---:|---:|---|
| No search | 93.76% | 65,536 | Standard error about 0.09 percentage points |
| Light search | 95.70% | 256 | 95% interval 92.47%–97.58% |
| Search | 97.27% | 256 | 95% interval 94.46%–98.67% |

Search won 249 runs and Light search won 245. Of the 12 starts where the outcomes differed, Search won eight and Light search won four. The sample is too small to establish which mode is stronger.

These results are from the timed evaluation build. The final Windows package has not had a separate full-run evaluation. Hardware affects how many simulations fit into the time budget.

# Antesight 1.0.4

自动打牌的“不搜索”档更新了。蓝色牌组金注在模拟器中测试 131,072 局，胜率 **89.50%**，抽样标准误约 0.08 个百分点，最长 77 连胜。盲注内外各用一套策略，选盲注、逛商店和开包时还会参考顾问的判断。建议模式和三个搜索档沿用原来的网络。

- 修正了牌组预估可能受暗牌顺序影响的问题。上面的成绩来自修正前的模拟器，尚未用修正版重跑完整评测。
- 从建议切到自动打牌时也会加载新的不搜索策略。计算中换档，游戏顶部会提示何时生效。
- 全程和深度搜索因内存不足而少开进程后，会定期检查可用内存，空间足够时再增加进程。
- 两个附带脚本能找到游戏改用的端口。安装时会提醒是否同时装了两版 Lovely，程序文件加载失败时会提示检查安全软件。
- 升级前请关闭游戏和 Antesight 窗口，完整解压 `Antesight-1.0.4-windows.zip`，运行 `1-install.bat`。原有日志会保留。

## English

Auto-play has a new No search policy. On Blue Deck at Gold Stake it won **89.50%** of 131,072 simulator runs, with a standard error of about 0.08 percentage points and a longest streak of 77 wins. It uses separate policies inside and outside blinds and consults an advisor for blind selection, shops and booster packs. Advice and all three search modes retain their previous networks.

- Fixed a score estimate that could depend on the hidden order of matching cards in the draw pile. The results above predate this fix. A full rerun is pending.
- Switching from advice to Auto-play now loads the No search policy too. If you switch modes during a calculation, a message tells you when the change takes effect.
- If memory limits the number of search processes, Everywhere and Deep check periodically and start more when space is available.
- Both included scripts can find the game after a port change. The installer warns about duplicate Lovely files. If a program file fails to load, the error message points you to the security settings to check.
- To upgrade, close the game and the Antesight window, extract all of `Antesight-1.0.4-windows.zip` and run `1-install.bat`. Your logs are kept.
