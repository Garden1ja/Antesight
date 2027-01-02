# Antesight

[中文](README.md)

Antesight is a reinforcement learning agent for Balatro, focused on Blue Deck at Gold Stake. It trained in simulation without human game data.

The mod recommends an action at each decision or plays the run for you. It runs on Windows. Python is included, and no dedicated graphics card is required.

## Results

**223 consecutive wins** on Blue Deck, Gold Stake, without save-scumming, in a pre-screened range of seeds. See [below](#how-the-223-win-streak-was-obtained) for details.

Simulator results for Blue Deck on Gold Stake. Times are averages for a complete run and exclude game animations.

| Auto-play mode | Win rate | Runs | Mean time per run | Sampling uncertainty |
|---|---:|---:|---:|---|
| No search | 93.76% | 65,536 | About 28 s | Standard error about 0.09 percentage points |
| Light search | 95.70% | 256 | 2.86 min | 95% interval 92.47%–97.58% |
| Search | 97.27% | 256 | 9.54 min | 95% interval 94.46%–98.67% |
| Experimental deep search (historical) | 97.4% | 1,024 | About 2.5 h | Standard error about 0.50 percentage points |

**Timed comparison** — Light search and Search played the same 256 consecutive starts without seed screening in the timed evaluation build. They won 245 and 249 runs respectively. Of the 12 starts where the outcomes differed, Search won eight and Light search won four. The sample is too small to establish which mode is stronger.

**Timing** — The No search win rate comes from an earlier large sample. We timed eight separate runs, including short runs, on one thread of a Core Ultra 5 225H. Times for Light search and Search come from the paired evaluation above. A few slow runs raised the averages. Median times were 1.51 and 4.04 minutes respectively. Hardware varied across tests, so use these times as a guide.

**Experimental deep search** — The historical test used the 1.0.0 settings and four CPU cores per run. Later versions reduced computation for hands larger than ten cards, and 1.0.4 corrected a deck score estimate. The historical test also used different starts, so it cannot establish whether deep search outperforms the timed modes.

## Choosing a mode

Try Light search for everyday play. Choose No search for immediate decisions or Search for more thinking time. Light search and Search budget about 5 and 20 seconds per decision respectively. Some decisions may take longer. Loading and animations take additional time. **Experimental deep search is not recommended for everyday play.** A run can take hours.

[Changes in 1.0.5.1](CHANGELOG.md)

## Installation

**Requirements:** Windows 10 or 11 (64-bit) and the Steam version of Balatro 1.0.1o. The download is about 596 MB, and installing needs about 3 GB of free disk space.

**Memory**  We recommend 16 GB or more for search. Choose No search on an 8 GB PC. Deep search uses additional worker processes. If memory is low before deep search starts, the bot uses Search. If memory runs out during a decision, it retries that move with No search. A message shows the active mode. You can switch again manually.

**Game version:** only 1.0.1o is supported. Steam is [reported](https://windowsforum.com/news/balatro-1-1-steam-1-0-branch-preserves-legacy-mods.444608/) to keep a selectable 1.0 branch once 1.1 is released.

1. Install the mod loaders:
   - [Lovely](https://github.com/ethangreen-dev/lovely-injector/releases): Download `lovely-x86_64-pc-windows-msvc.zip` and extract `winmm.dll` into the folder that contains `Balatro.exe` (in Steam, right-click the game and choose "Manage", "Browse local files"). If you are upgrading from Lovely 0.9.0 or earlier, delete `version.dll` first. If security software blocks the file, check the download source and the quarantine log.
   - [Steamodded](https://github.com/Steamodded/smods/releases): Download "Source code (zip)" of the latest release and unzip it. Move the folder that directly contains `version.lua` into `%AppData%\Balatro\Mods` (paste this path into the address bar of File Explorer). Create the `Mods` folder if it does not exist.
2. Download `Antesight-1.0.5.1-windows.zip` from the [Releases](https://github.com/Garden1ja/Antesight/releases) page, unzip it completely, and place the `Antesight` folder in `%AppData%\Balatro\Mods`. Alternatively, run `1-install.bat` in the unzipped `Antesight` folder. It checks for Lovely and Steamodded, then copies the files.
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

No search, Light search and Search share fa3 in Auto-play on Blue Deck at Gold Stake. Advice and other deck or stake combinations keep the previous policies and may choose differently.

The package also contains two scripts:

- `2-replay-223.bat` replays the 223-win streak in your game, step by step from the original seeds. You can choose the first and last run.
- `3-new-games.bat` plays new runs on random seeds. You can set the number of runs, the speed and the search mode.

## How the 223-win streak was obtained

- **Simulation and replay.** The runs were first played in the simulator, then replayed step by step in the real game from the same seeds. At every step the game state was checked against the simulator.
- **Hidden information.** All runs used the Everywhere search mode. Search resamples the draw pile and future shops. We have not established whether a score estimate issue in an earlier version changed any decisions in these 223 runs. No run was reloaded or restarted, except for the 25 reruns described below.
- **Seed screening.** We first used several networks without search to estimate the difficulty of 512,000 consecutively numbered seeds. The search runs then began with the ranges that had the highest predicted win rates. In each range, the seeds most likely to be lost were played first, and the range was dropped after a loss. Of these 4,287 runs, 3,684 (85.9%) were won; hard seeds are overrepresented among them, so this rate is not comparable to the win rates above. The longest range without a loss covers 223 consecutive seed numbers, with none skipped.
- **Reruns.** An early version of the search had a defect that indirectly used information hidden from the player in the first two antes. After the fix, each of the 25 affected runs was rerun once, and all 25 were won. The published streak uses these reruns.
- **Human record.** The longest public human streak we found is 152 wins on Blue Deck, Gold Stake, by the streamers so__stupid, pugman296 and its__kirsten, playing together ([stream title of 28 September 2026](https://streamervitals.com/so__stupid/streams)). The conditions differ, so the two streaks are not directly comparable.

The replay script still shows the 223 wins. The former Everywhere mode has been removed from Auto-play.

## Technical overview

The policy proposes moves from information available to the player. Light search and Search compare them on the same sampled deals. For a fully face-down hand, the first round saves a result after each complete deal. Partial comparisons are discarded.

**Search.** At each decision, the network proposes candidate actions, and the hidden information (deck order, later shops and booster packs) is resampled many times. The network plays out every candidate in the same set of sampled states. Candidates are compared by estimated win probability. Weaker candidates are eliminated in successive rounds. Inside a blind, the search also plans plays and discards and computes the probability of clearing the blind.

**Simulator and consistency with the game.** The simulator is written in Rust and targets Balatro 1.0.1o. In the real game, the mod reads the state at every step and compares it with the simulator's prediction. If they differ, the program stops playing.

## Scope and limitations

- Training and evaluation focus on Blue Deck, Gold Stake. Other decks and stakes can be played, but the win rates above do not apply to them.
- Only the original cards and rules are supported. Challenge runs and mods that change cards or rules are not supported.
- The model stops after beating Ante 8 and does not play Endless Mode.
- The project has been tested only on Windows.

## Repository structure

| Folder | Contents |
|---|---|
| `mod/` | the game mod (Lua) |
| `agent/` | the network, the search and the program that runs in the real game (Python) |
| `bridge/` | the interface between the mod and the program (Python) |
| `sim/` | the simulator (Rust) and its Python bindings |
| `package/` | the programs included in the package, and its build script |
| `models/` | the list of networks and the search options; the weights are part of the package on the Releases page |

The Python programs in the package are provided as source code in `python/Lib/site-packages/antezero_agent` , `antezero_bridge`, `fa3` and `live465`, and changes take effect the next time the program starts. To change the simulator, rebuild `sim/py` with Rust (`maturin build --release`), then replace `python/Lib/site-packages/antezero_sim.pyd` with the `antezero_sim.pyd` in the resulting `.whl` (a zip file).

In code comments, `docs/03 section …` refers to unpublished experiment notes.

## License

- **Program code**: [MIT License](LICENSE).
- **Model weights, calibration parameters and included game records**: a [separate license](MODEL_LICENSE.md). Personal use, research, evaluation and content creation are permitted. You may follow our method to train your own model from scratch, with attribution. You may name your project freely and distribute the model free of charge on any platform, alone or with a free bot or mod. Keep the model license and attribution, credit and link to Antesight, describe model changes and do not imply official endorsement. Paid use or training other models (including distillation, imitation and initialisation) still requires prior written permission.

Antesight is an unofficial project and is not affiliated with LocalThunk or Playstack. You must own a copy of Balatro.
