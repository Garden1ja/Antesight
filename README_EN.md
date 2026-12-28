# Antesight

[中文](README.md)

Antesight is a reinforcement learning model for Balatro, trained for Blue Deck on Gold Stake. It was trained from scratch by self-play in a simulator, without human game data and without weights or games of other Balatro models.

The project provides a mod that can be installed directly. It offers real-time decision advice and fully automatic play. It runs on Windows and needs neither Python nor a dedicated graphics card.

## Results

**223 consecutive wins**: Blue Deck, Gold Stake, no save-scumming. See [below](#how-the-223-win-streak-was-obtained) for how the streak was obtained.

| Search mode | Win rate | Runs tested | Longest streak | Time per decision |
|---|---:|---:|---:|---|
| No search | **85.5%** | 131,072 | 61 | immediate |
| Key moments | **91.9%** | 8,192 | 86 | searches only while the outcome is open |
| Everywhere | **95.9%** | 4,096 | 99 | about 1–4 seconds on average (8-core CPU) |
| Deep | **97.4%** | 1,024 | 144 | 1–2 minutes on average, up to 7 minutes (8-core CPU) |

Test conditions: Blue Deck, Gold Stake, in the simulator; seeds were not selected, and each seed was played once. Longest streaks are counted in the order in which the runs were played, for the deep search in the order of the seeds. A run with the deep search usually takes several hours. Since 1.0.1 the deep search computes less when there are more than 10 cards in hand; the test used the settings of 1.0.0.

## Installation

**Requirements:** Windows 10 or 11 (64-bit) and the Steam version of Balatro 1.0.1o. Memory use is about 1 GB without search, 6 GB with search at key moments, 7 GB with search everywhere and 8–20 GB with the deep search. If less memory is available, the number of parallel processes is reduced automatically and decisions take longer.

1. Install the mod loader environment:
   - [Lovely](https://github.com/ethangreen-dev/lovely-injector/releases): download the Windows version and place `version.dll` in the folder of `Balatro.exe`.
   - [Steamodded](https://github.com/Steamodded/smods): download and unzip it, and place the whole folder in `%AppData%\Balatro\Mods`.
2. Download `Antesight-1.0.1-windows.zip` from the Releases page, unzip it, and place the `Antesight` folder in `%AppData%\Balatro\Mods`. Alternatively, run `1-install.bat` in that folder, which checks the dependencies above and copies the files.
3. Start the game and press Esc during a run. The modes are listed under Antesight at the bottom of the menu.

## Usage

| Mode | Description |
|---|---|
| Full advice | marks the recommended action at every decision; the player acts |
| Outside blinds | advice in shops, booster packs and blind selection only, not while hands are played |
| Auto-play | the model takes over the run, which can be taken back at any time. By default, a run that was taken over does not count towards the player's profile |

The search mode can be changed at any time in the same menu. In both advice modes, search is used for decisions inside blinds only.

The package contains two further programs:

- `2-replay-223.bat` replays all runs of the 223-win streak step by step in the local game from their seeds, starting from any run.
- `3-new-games.bat` plays consecutive new runs on random seeds, with a configurable number of runs, speed and search mode.

## How the 223-win streak was obtained

- **Simulation and replay.** The runs were played in the simulator and then replayed step by step in the original game from the same seeds. At every step the game state was checked against the simulator.
- **Information.** The runs were played with search everywhere. The model does not use information hidden from the player, such as the order of the deck or future shops. There was no reloading and no restarting.
- **Seed screening.** The network without search first evaluated 512,000 consecutively numbered seeds. The ranges with the highest predicted win rates were then played in full. Of 4,287 such runs, 3,684 were won. The longest range without a loss consists of 223 consecutively numbered seeds, with none skipped.
- **Replayed runs.** An early version of the search had a defect that indirectly used information hidden from the player in the first two antes. After the fix, each of the 25 affected runs was played again once, and all were won. The published runs are the later ones.
- **Relation to human records.** The longest publicly documented human streak we found is 152 wins: Blue Deck, Gold Stake, by the streamers so__stupid, pugman296 and its__kirsten together ([stream title of 28 September 2026](https://streamervitals.com/so__stupid/streams)). The conditions differ, and the two should not be compared directly.

The "Everywhere" mode in the package is the version that achieved the 223-win streak, with the defect fixed. On seeds that were not selected it won 979 of 1,022 runs (95.8%; longest streak on consecutively numbered seeds: 43), which is on a par with the version in the table.

## Technical overview

**Network.** A Transformer with 16.45 million parameters (8 layers, hidden size 384, 12 attention heads). The input is the complete state visible to the player: the hand, the remaining composition of the deck, jokers, consumables, the shop, the blind and the money. The output is a probability for every legal action and an estimate of the chance to win the run. The embedding tables for cards, blinds and similar items (about 1% of the parameters) start from text embeddings of their descriptions that come with AnteZero, and are updated in training; all other parameters are initialised at random.

**Training.** The first stage is PPO with self-play in the simulator, from scratch. Several networks trained in this way were then merged into one. In the final stage, the network was trained over several rounds on the decisions it takes itself when search is added. No human games were used, and no third-party model was distilled.

**Search.** At each decision the network proposes a set of candidate actions, and hidden information (deck order, later shops and booster packs) is resampled many times. All candidates are played out by the network in the same set of sampled states and compared by the estimated chance to win. Weaker candidates are eliminated in successive rounds. Decisions inside a blind also use a plan of plays and discards that computes the probability of clearing the blind.

**Simulator and consistency with the game.** The simulator is written in Rust, is bit-exact with the original game 1.0.1o, and comes from the AnteZero project. In the real game, the mod reads the state at every step and compares it with the simulator's prediction. If they differ, the program stops acting immediately.

## Scope and limitations

- Training and evaluation focus on Blue Deck, Gold Stake. Other decks and stakes can be played, with different results.
- Only the original cards and rules are supported. Mods that change cards or rules, and challenge runs, are not supported.
- A run ends after ante 8. Endless Mode is not played.
- Tested on Windows only.

## Future work

At present most of the computing goes into search and evaluation, mainly on CPUs. By our own estimate, the model is still slightly behind the strongest human players. The next goal is a higher win rate without search: we will continue to train the network on GPUs and expect considerable room for improvement.

## Repository structure

| Folder | Contents |
|---|---|
| `mod/` | the game mod (Lua) |
| `agent/` | the network, the search and the program that runs in the real game (Python) |
| `bridge/` | the interface between the mod and the program (Python) |
| `sim/` | the simulator (Rust) and its Python bindings |
| `package/` | the programs included in the package, and its build script |
| `models/` | the list of networks and the search options; the weights are part of the package on the Releases page |

The Python programs in the package are provided as source code in `python/Lib/site-packages/antezero_agent` and `antezero_bridge`, and changes take effect directly. Changes to the simulator require `sim/py` to be recompiled with Rust (`maturin build --release`).

`docs/03 section …` in code comments refers to experiment notes that are not published.

## Licence

- **Program code**: [MIT License](LICENSE).
- **Model weights and included game records**: a [separate licence](MODEL_LICENSE.md). Personal use, research, evaluation and content creation are permitted. You are welcome to follow our method and train your own model from scratch, with attribution. Without permission, the model may not be republished under another name, and may not be used to distil, imitate or initialise other models.

## Acknowledgements

Antesight is based on the open-source project [AnteZero](https://github.com/namecallfilter/antezero) (MIT License) by [namecallfilter](https://github.com/namecallfilter). The simulator, the mod framework, and the foundations of the network architecture and the training program come from that project. The search algorithm, the training method and the model weights are the work of this project.

The project also depends on [Lovely](https://github.com/ethangreen-dev/lovely-injector) and [Steamodded](https://github.com/Steamodded/smods).

Antesight is an unofficial project and is not affiliated with LocalThunk or Playstack. A legitimate copy of the game is required.
