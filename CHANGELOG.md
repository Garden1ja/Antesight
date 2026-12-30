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
