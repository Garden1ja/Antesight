# Antesight

[中文](README.md)

Antesight is a reinforcement learning model for Balatro, built for Blue Deck on Gold Stake. It was trained from scratch in a simulator. No human game data and no weights or games from other Balatro models were used.

The mod recommends an action at each decision or plays the run for you. It runs on Windows. Python is included, and no dedicated graphics card is required.

## Results

**223 consecutive wins** on Blue Deck, Gold Stake, without save-scumming, in a pre-screened range of seeds. See [below](#how-the-223-win-streak-was-obtained) for details.

| Search mode | Win rate | Test runs | Longest streak | Time per decision |
|---|---:|---:|---:|---|
| No search | **89.50%** | 131,072 | 77 | Instant |
| Key moments | **91.9%** | 8,192 | 86 | Searches only while the win is not yet secure, about 2 seconds on average when it does |
| Everywhere | **95.9%** | 4,096 | 99 | About 1–4 seconds on average |
| Deep | **97.4%** | 1,024 | 144 | 1–2 minutes on average, up to about 7 minutes |

All tests were run in the simulator on Blue Deck, Gold Stake. Seeds were not screened, and each seed was played once. Streaks are counted by seed number for No search and Deep, and in test order for the other two modes. Approximate standard errors, in table order, are 0.08, 0.30, 0.31 and 0.50 percentage points. Search times were measured on an AMD Ryzen 7 8845H (8 cores, 16 threads); older CPUs are slower. A run with deep search usually takes several hours. Since version 1.0.1, deep search does less work when the hand has more than 10 cards. The deep search result above was measured with the settings of 1.0.0.

The table uses results from before a fix in 1.0.4. In earlier builds, the order of matching cards in the draw pile could affect the score estimate. The full evaluation has yet to be repeated with the fix.

[Changes in 1.0.4](CHANGELOG.md)

## Installation

**Requirements:** Windows 10 or 11 (64-bit) and the Steam version of Balatro 1.0.1o. The download is about 635 MB, and installing needs about 3 GB of free disk space.

**Memory:** about 1.3 GB without search. Search starts several processes, two fewer than the CPU has threads (at least 1 and at most 61). Each uses about 0.55 GB (Key moments), 0.75 GB (Everywhere) or 1.2 GB (Deep). If memory is short, the program starts fewer processes and each decision takes longer; it starts more once memory is free again. If even one process cannot start, it uses a lower search level, says so at the top of the game, and tries again after about 10 minutes or when you choose another level. We recommend 16 GB or more for search, and No search with 8 GB.

**Game version:** only 1.0.1o is supported. Steam is [reported](https://windowsforum.com/news/balatro-1-1-steam-1-0-branch-preserves-legacy-mods.444608/) to keep a selectable 1.0 branch once 1.1 is released.

1. Install the mod loaders:
   - [Lovely](https://github.com/ethangreen-dev/lovely-injector/releases): Download `lovely-x86_64-pc-windows-msvc.zip` and extract `winmm.dll` into the folder that contains `Balatro.exe` (in Steam, right-click the game and choose "Manage", "Browse local files"). If you are upgrading from Lovely 0.9.0 or earlier, delete `version.dll` first. If security software blocks the file, check the download source and the quarantine log.
   - [Steamodded](https://github.com/Steamodded/smods/releases): Download "Source code (zip)" of the latest release and unzip it. Move the folder that directly contains `version.lua` into `%AppData%\Balatro\Mods` (paste this path into the address bar of File Explorer). Create the `Mods` folder if it does not exist.
2. Download `Antesight-1.0.4-windows.zip` from the [Releases](https://github.com/Garden1ja/Antesight/releases) page, unzip it completely, and place the `Antesight` folder in `%AppData%\Balatro\Mods`. Alternatively, run `1-install.bat` in the unzipped `Antesight` folder. It checks for Lovely and Steamodded, then copies the files.
   - Do not use "Download ZIP" in the Code menu: it contains neither the program nor the model.
   - The package is not digitally signed. If Windows shows "Windows protected your PC", first compare the file with the SHA-256 on the Releases page (run `certutil -hashfile FILE.zip SHA256` in a command window), then choose "More info" and "Run anyway".
   - If Smart App Control is on in Windows 11, it blocks unsigned programs and has no exceptions, so Antesight may not run. You can see whether it is on under Windows Security, "App & browser control". Whether to turn it off is up to you.
   - To upgrade, close the game and run the new `1-install.bat`. Your `logs` folder is kept.
3. Start the game, begin a run and press Esc. The Antesight modes are at the bottom of the menu.

## Usage

| Mode | Description |
|---|---|
| Full advice | Marks the recommended action at every decision. You play. |
| Outside blinds | Gives advice only in shops, booster packs and blind selection, not while you play hands. |
| Auto-play | The model plays the run. You can take over again at any time. By default, the run stops counting toward your profile once the model takes over. |

The search mode can be changed at any time in the same menu; the change takes effect after the step being calculated. The first start takes about half a minute to load. In the advice modes, search is used only inside blinds, so it has no effect in Outside blinds mode.

The table reports Auto-play results. Version 1.0.4 updates No search in Auto-play. Advice still uses the previous network and may recommend different actions.

The package also contains two scripts:

- `2-replay-223.bat` replays the 223-win streak in your game, step by step from the original seeds. You can choose the first and last run.
- `3-new-games.bat` plays new runs on random seeds. You can set the number of runs, the speed and the search mode.

## How the 223-win streak was obtained

- **Simulation and replay.** The runs were first played in the simulator, then replayed step by step in the real game from the same seeds. At every step the game state was checked against the simulator.
- **Hidden information.** All runs used the Everywhere search mode. Search resamples the draw pile and future shops. We have not established whether the score estimate issue described above changed any decisions in these 223 runs. No run was reloaded or restarted, except for the 25 reruns described below.
- **Seed screening.** We first used several networks without search to estimate the difficulty of 512,000 consecutively numbered seeds. The search runs then began with the ranges that had the highest predicted win rates. In each range, the seeds most likely to be lost were played first, and the range was dropped after a loss. Of these 4,287 runs, 3,684 (85.9%) were won; hard seeds are overrepresented among them, so this rate is not comparable to the win rates above. The longest range without a loss covers 223 consecutive seed numbers, with none skipped.
- **Reruns.** An early version of the search had a defect that indirectly used information hidden from the player in the first two antes. After the fix, each of the 25 affected runs was rerun once, and all 25 were won. The published streak uses these reruns.
- **Human record.** The longest public human streak we found is 152 wins on Blue Deck, Gold Stake, by the streamers so__stupid, pugman296 and its__kirsten, playing together ([stream title of 28 September 2026](https://streamervitals.com/so__stupid/streams)). The conditions differ, so the two streaks are not directly comparable.

The Everywhere mode in the package is the version used for the 223-win streak, with the defect fixed. On unscreened seeds, it won 979 of 1,022 runs (95.8%), close to the 95.9% in the table. Its longest streak on consecutive seed numbers was 43.

## Technical overview

**Network.** A Transformer with 16.45 million parameters (8 layers, hidden size 384, 12 attention heads). The input is the complete state visible to the player: the hand, the remaining composition of the deck, jokers, consumables, the shop, the blind and the money. The output is a probability for each legal action and an estimated probability of winning the run. The embedding tables for cards, blinds and similar items (about 1% of the parameters) are initialized from the description embeddings shipped with AnteZero and updated during training. All other parameters are initialized at random.

**Training.** First, several networks were trained from scratch with PPO in the simulator. They were then merged into one. Finally, the merged network was trained for several rounds on its own decisions made with search. No human games were used, and no third-party model was distilled.

**No search.** Auto-play uses separate policy weights inside and outside blinds. In shops, booster packs and blind selection, an advisor can propose an alternative. The policy switches only if the calibrated estimate of the gain exceeds one percentage point. No future turns are simulated.

**Search.** At each decision, the network proposes candidate actions, and the hidden information (deck order, later shops and booster packs) is resampled many times. The network plays out every candidate in the same set of sampled states. Candidates are compared by estimated win probability. Weaker candidates are eliminated in successive rounds. Inside a blind, the search also plans plays and discards and computes the probability of clearing the blind.

**Simulator and consistency with the game.** The simulator comes from the AnteZero project. It is written in Rust and reproduces Balatro 1.0.1o bit for bit. In the real game, the mod reads the state at every step and compares it with the simulator's prediction. If they differ, the program stops playing.

## Scope and limitations

- Training and evaluation focus on Blue Deck, Gold Stake. Other decks and stakes can be played, but the win rates above do not apply to them.
- Only the original cards and rules are supported. Challenge runs and mods that change cards or rules are not supported.
- The model stops after beating Ante 8 and does not play Endless Mode.
- The project has been tested only on Windows.

## Future work

Most of our compute currently goes to search and evaluation, mainly on CPUs. We estimate that the model is still slightly behind the strongest human players. The next goal is a higher win rate without search, through further network training on GPUs, where we still expect room for improvement.

## Repository structure

| Folder | Contents |
|---|---|
| `mod/` | the game mod (Lua) |
| `agent/` | the network, the search and the program that runs in the real game (Python) |
| `bridge/` | the interface between the mod and the program (Python) |
| `sim/` | the simulator (Rust) and its Python bindings |
| `package/` | the programs included in the package, and its build script |
| `models/` | the list of networks and the search options; the weights are part of the package on the Releases page |

The Python programs in the package are provided as source code in `python/Lib/site-packages/antezero_agent` and `antezero_bridge`, and changes take effect the next time the program starts. To change the simulator, rebuild `sim/py` with Rust (`maturin build --release`), then replace `python/Lib/site-packages/antezero_sim.pyd` with the `antezero_sim.pyd` in the resulting `.whl` (a zip file).

In code comments, `docs/03 section …` refers to unpublished experiment notes.

## License

- **Program code**: [MIT License](LICENSE).
- **Model weights, calibration parameters and included game records**: a [separate license](MODEL_LICENSE.md). Personal use, research, evaluation and content creation are permitted. You may follow our method to train your own model from scratch, with attribution. Without permission, you may not publish the model under another name, redistribute it on other platforms, or use it to distill, imitate or initialize other models.

## Acknowledgements

Antesight is based on the open-source project [AnteZero](https://github.com/namecallfilter/antezero) (MIT License) by [namecallfilter](https://github.com/namecallfilter). The simulator, the mod framework and the basis of the network architecture and training program come from AnteZero. The search algorithm, training method and model weights were developed for Antesight.

The project also depends on [Lovely](https://github.com/ethangreen-dev/lovely-injector) and [Steamodded](https://github.com/Steamodded/smods).

Antesight is an unofficial project and is not affiliated with LocalThunk or Playstack. You must own a copy of Balatro.
