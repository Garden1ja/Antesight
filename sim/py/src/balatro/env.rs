//! `BalatroCoreEnv`: one game with `RLBalatro`'s lean actions and
//! observation.

use numpy::PyArrayDyn;
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde_json::Value;
use sim::MAX_SEED_LEN;
use sim::balatro::{BalConfig, BalEnv, ConfigError, is_script_seed};
use sim::canon;
use sim::game::Game as SimGame;

use super::outputs::Outputs;
use super::start_pool::{PyStartPool, deck_stats_dict, start_point};
use super::step_info::step_info_to_dict;
use crate::args::{parse_back, parse_deck, parse_stake};

/// The options of a `BalatroCoreEnv` given as the keyword arguments
/// `options`, [`BalConfig::default`]'s for the others.
///
/// # Errors
///
/// Returns a `TypeError` for an unknown option or a value of the wrong type,
/// Python's conversion error for a value out of the option's range (an
/// `OverflowError` for a `stake` of 300), and a `ValueError` for an unknown
/// deck or stake.
pub(super) fn config(options: Option<&Bound<'_, PyDict>>) -> PyResult<BalConfig> {
	let mut c = BalConfig::default();
	for (key, value) in options.into_iter().flatten() {
		let key: PyBackedStr = key.extract()?;
		let v = &value;
		match &*key {
			"deck" => c.back = parse_back(&option::<PyBackedStr>(&key, v)?)?,
			"stake" => c.stake = parse_stake(option(&key, v)?)?,
			"max_steps" => c.max_steps = option(&key, v)?,
			"reward_blind" => c.reward_blind = option(&key, v)?,
			"reward_win" => c.reward_win = option(&key, v)?,
			"reward_win_log" => c.reward_win_log = option(&key, v)?,
			"endless_ante" => c.endless_ante = option(&key, v)?,
			"reward_lose" => c.reward_lose = option(&key, v)?,
			"reward_lose_partial" => c.reward_lose_partial = option(&key, v)?,
			"reward_money" => c.reward_money = option(&key, v)?,
			"money_per_reward" => c.money_per_reward = option(&key, v)?,
			"reward_best_score" => c.reward_best_score = option(&key, v)?,
			"reward_deckfix" => c.reward_deckfix = option(&key, v)?,
			"reward_chips" => c.reward_chips = option(&key, v)?,
			"reward_blue_seal" => c.reward_blue_seal = option(&key, v)?,
			"reward_skip_deferred" => c.reward_skip_deferred = option(&key, v)?,
			"step_cost" => c.step_cost = option(&key, v)?,
			"toggle_cost" => c.toggle_cost = option(&key, v)?,
			"reorder_mask" => c.reorder_mask = option(&key, v)?,
			"disable_softlocks" => c.disable_softlocks = option(&key, v)?,
			"play_feats" => c.play_feats = option(&key, v)?,
			"score_feats" => c.score_feats = option(&key, v)?,
			"build_preview" => c.build_preview = option(&key, v)?,
			"obs_hide_face_down" => c.hide_face_down = option(&key, v)?,
			"know_jokers" => c.know_jokers = option(&key, v)?,
			"record" => c.record = option(&key, v)?,
			_ => {
				return Err(PyTypeError::new_err(format!(
					"unexpected keyword argument '{}'",
					&*key
				)));
			}
		}
	}
	Ok(c)
}

/// The value of the option `key`. A `TypeError` names `key` and keeps the
/// original as its cause; other errors pass through.
fn option<'py, T: FromPyObjectOwned<'py>>(key: &str, value: &Bound<'py, PyAny>) -> PyResult<T> {
	let py = value.py();
	value
		.extract::<T>()
		.map_err(Into::into)
		.map_err(|e: PyErr| {
			if !e.is_instance_of::<PyTypeError>(py) {
				return e;
			}
			let named = PyTypeError::new_err(format!("{key}: {}", e.value(py)));
			named.set_cause(py, Some(e));
			named
		})
}

/// The `ValueError` of a refused [`BalConfig`].
pub(super) fn config_error(e: ConfigError) -> PyErr {
	PyValueError::new_err(e.to_string())
}

/// The seed of a new game: the seed itself, or the index it is derived from.
#[derive(Clone, Copy)]
enum Seed<'a> {
	Text(&'a str),
	Index(u64),
}

/// One game of Balatro with `RLBalatro`'s lean actions and observation.
///
/// The 152 actions: 0 play, 1 discard, 2 select the blind, 3 skip it, 4
/// reroll the boss, 5 cash out (the env does that itself), 6 leave the shop,
/// 7 reroll it, 8..15 buy shop card `i`, 16..23 buy and use it, 24..27 redeem
/// voucher `i`, 28..31 open booster `i`, 32..39 take pack card `i`, 40 skip
/// the pack, 41..60 sell joker `i`, 61..70 sell consumable `i`, 71..80 use
/// consumable `i`, 140 reorder the jokers, and 141..151 play a declared
/// poker hand (`balatro_hands()` order, without High Card). Actions 81..139
/// are never legal: they are joker moves of `RLBalatro` that its lean
/// actions do not use, kept for the numbering.
///
/// 32 of the actions are selection verbs, which take cards: play, discard,
/// the ten uses, the eight pack picks, the reorder and the eleven declared
/// hands, numbered 0 to 31 in this order. `reset_into` and `step_into` write
/// five arrays, which must be C-contiguous and have these shapes and dtypes:
///
/// - `obs`, float32 `(9081,)`: the observation (`balatro_obs_layout`);
/// - `sel`, float32 `(44,)`: all 0 but entry 7, the chips the blind still
///   needs;
/// - `mask`, uint8 `(152,)`: 1 for each legal action (all 0 once the game is
///   over);
/// - `specs`, int32 `(32, 3)`: for each selection verb the fewest and the
///   most cards to pick (the most is `-1` if the verb is not legal or takes
///   no cards) and the bit set of the cards that can be picked first;
/// - `hctx`, int32 `(32,)`: the hand a policy computes the pick masks of
///   declared hands from.
///
/// Options, all keywords: `deck` (a deck key such as `"b_red"`) and `stake`
/// (1 to 8) of new runs; `max_steps`, the steps after which an episode is
/// truncated; `reward_blind` for each blind beaten; `reward_win` for a won
/// run, or with `reward_win_log` the log10 of the chips of its last round;
/// `endless_ante` above 8 to play on after the win until that ante's boss is
/// beaten; `reward_lose` for a lost run, plus with `reward_lose_partial` the
/// share of the blind's chips that was scored; `reward_money` to pay the
/// dollars earned over `money_per_reward` in place of `reward_blind`;
/// `reward_best_score` to pay the episode's return as `log10` of its best
/// hand score (`floor(chips x mult)`) as it improves, in place of the blind,
/// win, loss partial credit and money rewards; `reward_deckfix` per bit the
/// deck's card entropy falls below its lowest this episode at a round start,
/// on top of the other rewards; `reward_chips` times the share of the
/// blind's chips a played hand scores; `reward_blue_seal` for each Blue Seal
/// the deck gains; `reward_skip_deferred` to pay a skipped blind when the
/// next one is beaten; `step_cost` taken from every step and `toggle_cost`
/// from a joker reorder; `reorder_mask` to mask joker reorders where the
/// order cannot change what the next action does; `disable_softlocks` to
/// allow skipping a pack the game would be stuck in; `obs_hide_face_down`
/// to show nothing of face-down cards; `record` to keep the game's script.
///
/// Raises `TypeError` for an unknown option or a value of the wrong type, and
/// `ValueError` for an unknown deck or stake, a `max_steps` below 1,
/// `reward_money` with a `money_per_reward` that is not positive and finite
/// or with `reward_best_score`, or a `reward_deckfix` that is negative or not
/// finite.
#[pyclass(name = "BalatroCoreEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroEnv {
	env: BalEnv,
}

#[pymethods]
impl PyBalatroEnv {
	#[new]
	#[pyo3(signature = (**options))]
	fn new(options: Option<&Bound<'_, PyDict>>) -> PyResult<PyBalatroEnv> {
		let env = BalEnv::try_new(config(options)?).map_err(config_error)?;
		Ok(PyBalatroEnv { env })
	}

	/// Starts a game and writes the five arrays: the start point set with
	/// `set_start`, or a new run. Exactly one of `seed_index` and `seed_str`
	/// is given, the other is `None`: the seed, or the index a seed is
	/// derived from. Raises `ValueError`, and starts nothing, for both or
	/// neither, for a seed that a script header cannot hold (empty, longer
	/// than 32 bytes, or with whitespace or `#`) or for an array of the wrong
	/// shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes all 5 preallocated observation/mask arrays in one call"
	)]
	fn reset_into<'py>(
		&mut self, py: Python<'py>, seed_index: Option<u64>, seed_str: Option<&str>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let seed = match (seed_index, seed_str) {
			(Some(index), None) => Seed::Index(index),
			(None, Some(seed)) if is_script_seed(seed) => Seed::Text(seed),
			(None, Some(_)) => {
				return Err(PyValueError::new_err(format!(
					"a seed is 1 to {MAX_SEED_LEN} bytes without whitespace or '#'"
				)));
			}
			_ => {
				return Err(PyValueError::new_err(
					"exactly one of seed_index and seed_str must be given",
				));
			}
		};
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		match seed {
			Seed::Text(seed) => self.env.reset(seed),
			Seed::Index(index) => self.env.reset_index(index),
		}
		buffers.write(&mut self.env);
		Ok(())
	}

	/// Takes `action` with the cards `picks` and writes the five arrays.
	///
	/// A selection verb takes `picks`: hand positions in pick order (joker
	/// positions for the joker reorder), without the cards the boss forces
	/// into the selection. Other actions ignore `picks`. An action the mask
	/// does not allow, or cards it cannot take, only count as a step.
	///
	/// Returns a dict: `reward` (float); `terminated`, `truncated`, `won`,
	/// `cleared` (the step won the run), `illegal`, `dead_end`,
	/// `reorder_unneeded` (bool); `ante`, `round`,
	/// `dollars` (negative in
	/// debt), `steps`, `blinds` (beaten this step), `softlocks_avoided`,
	/// `blue_seals` (in the deck) (int); `score` (on the last step, the
	/// chips of the last round) and `earned` (dollars this step) (float);
	/// `deck_drop` (float: the bits of card entropy the deck fell below the
	/// episode's lowest at a round start, else 0), `round_start` (bool) and
	/// `deck_metrics` (5 floats: at a round start the deck's rank, suit and
	/// card entropy, its unreachable cards and its size; else 0); and for a
	/// step that played a hand `hand_played` (the hand's position in
	/// `balatro_hands()`, else `-1`), `hs_declared` (the hand declared, 12
	/// for action 0, else `-1`), `hand_score`, `played_cards`,
	/// `played_scoring`, `blue_held` and `blue_played`.
	///
	/// After a step that ends the game, call `reset_into`. Raises
	/// `ValueError`, and takes no step, for an array of the wrong shape or
	/// not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the action, its picks and the five output arrays, and pyo3 hands `picks` over as an owned Vec"
	)]
	fn step_into<'py>(
		&mut self, py: Python<'py>, action: i32, picks: Vec<i32>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		let info = self.env.step_select(action, &picks);
		buffers.write(&mut self.env);
		step_info_to_dict(py, &info)
	}

	/// OURS (Balatro model, docs/03 section 28): goes on from the real game's
	/// state dump `state` (the mod's `az_state`, or `Game.state_json`) taken at
	/// a decision point, and writes the five arrays. `steamodded`: the game
	/// rounds ×Mult like Steamodded; `jokers_reordered`: the jokers were
	/// reordered since the last other action. The env takes the steps that
	/// need no decision; `actions()` lists them, and the real game has not
	/// taken them yet. The last hand's score, which no dump holds, stays the
	/// one this env saw if no hand was played since. Raises `ValueError`, and
	/// changes nothing, if the dump is not one the simulator can take or an
	/// array has the wrong shape or is not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes all 5 preallocated observation/mask arrays in one call"
	)]
	fn load_into<'py>(
		&mut self, py: Python<'py>, state: &str, steamodded: bool, jokers_reordered: bool,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		let dump: Value = serde_json::from_str(state)
			.map_err(|e| PyValueError::new_err(format!("state dump: {e}")))?;
		let mut game =
			SimGame::from_dump(&dump).map_err(|e| PyValueError::new_err(e.to_string()))?;
		game.setup.steamodded = steamodded;
		self.env.load_game(game, jokers_reordered);
		buffers.write(&mut self.env);
		Ok(())
	}

	/// OURS (Balatro model docs/03 section 43): goes on from a copy of
	/// `source`'s game with everything the player cannot see drawn again
	/// (`Game::resample_hidden`, named `tag`), as a script's `dbg_resample`
	/// line does: the worlds of the in-game bot's search, whose env is loaded
	/// from the game's dumps and has no script. The copy keeps `source`'s last
	/// hand and whether its jokers were just reordered.
	fn resample_from<'py>(
		&mut self, py: Python<'py>, source: PyRef<'py, Self>, tag: &str,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		let mut game = source.env.game().clone();
		game.resample_hidden(tag);
		let reordered = source.env.jokers_reordered();
		drop(source);
		self.env.load_world(game, reordered);
		buffers.write(&mut self.env);
		Ok(())
	}

	/// OURS: the game actions behind the last `step_into` or `load_into`, as
	/// the codes `Game.step` and the bridge take: those of the step's
	/// decision, then those the env took by itself.
	fn actions(&self) -> (Vec<String>, Vec<String>) {
		let codes = |acts: &[sim::Action]| acts.iter().map(ToString::to_string).collect();
		(
			codes(self.env.decided_actions()),
			codes(self.env.free_actions()),
		)
	}

	/// OURS: the state dump the real game would give in this env's state.
	fn state_json(&self) -> String {
		self.env.game().to_dump().to_string()
	}

	/// OURS: `Game.canonical` of this env's game.
	fn canonical<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let d = PyDict::new(py);
		for (k, v) in canon::from_sim(self.env.game()) {
			d.set_item(k, v)?;
		}
		Ok(d)
	}

	/// Sets the deck and the stake of the new runs that later resets start.
	/// Raises `ValueError`, and changes neither, if one of them is unknown.
	fn set_deck(&mut self, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		self.env.set_deck(back, stake);
		Ok(())
	}

	/// Makes later resets start from point `id` of `pool`, which keeps its
	/// own deck and stake. A `pool` of `None` or an `id` of `-1` goes back
	/// to new runs. Raises `ValueError` for any other id the pool does not
	/// hold.
	///
	/// With `reseed`, a reset restarts the game's random streams from its
	/// seed. Cards already dealt are not dealt again: a point inside a round
	/// keeps its hand and the order of its draw pile, so the cards drawn
	/// until the round ends are the same under every seed. Without it the
	/// game replays the randomness of the recorded run.
	fn set_start(&mut self, pool: Option<&PyStartPool>, id: i32, reseed: bool) -> PyResult<()> {
		self.env.set_start(start_point(pool, id)?, reseed);
		Ok(())
	}

	/// The id of the start point the game started from, `-1` for a new run.
	fn episode_start(&self) -> i32 {
		self.env.episode_start().unwrap_or(-1)
	}

	/// The `.bal` script of the game so far (`StartPool.add` replays it), or
	/// `""` if the env does not `record`.
	fn script(&self) -> &str {
		self.env.script()
	}

	/// The game's playing cards and round counters, for deck-fixing metrics:
	///
	/// - `cards`, uint8 `(n, 3)`: (rank id 2..14, suit 0..3 in Spades,
	///   Hearts, Clubs, Diamonds order, enhancement id with 6 = Stone) of
	///   every card the run owns. The first `n_deck` rows are the draw pile,
	///   the next `n_hand` the hand in order, then the played and the
	///   discarded cards.
	/// - `hand_size`, `hands_left`, `discards_left`, `hands_played`,
	///   `discards_used`, `selecting_hand`, `ante`, `round`.
	/// - `consumables` and `jokers` (their kinds), `n_consumables`,
	///   `n_jokers`, `dollars`.
	fn deck_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		deck_stats_dict(py, self.env.game())
	}

	/// The deck's card entropy (bits) now, and its lowest at a round start
	/// this episode.
	fn deck_entropy(&self) -> (f64, f64) {
		self.env.deck_entropy()
	}

	/// OURS (Balatro model, docs/03 section 14), a diagnostic that reads
	/// hidden state (never an input of the policy): what every legal play of
	/// 1..=5 hand cards, in hand order, would score now. `None` outside a
	/// round; else (visible, need, hand cards, legal plays, deterministic
	/// plays, deterministic plays that reach `need`, best deterministic
	/// score, plays whose score drew randomness, of those the ones reaching
	/// `need` in one scenario). `visible`: nothing that scores is face down;
	/// a play is deterministic when previewing it draws no randomness.
	#[allow(clippy::type_complexity)]
	fn play_outcomes(&self) -> Option<(bool, f64, usize, u32, u32, u32, f64, u32, u32)> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round {
			return None;
		}
		let visible = !sim::obs::hidden_scoring_state(&g.areas);
		let need = (g.blind.chips - g.round.chips).max(0.0);
		let n = g.areas.hand.cards.len().min(24);
		let alt = sim::rng::PseudoRandom::new_untraced("OURS~play_outcomes");
		let mut scratch = sim::game::Scratch::default();
		let (mut legal, mut det, mut det_clear, mut chance, mut chance_clear) = (0u32, 0u32, 0u32, 0u32, 0u32);
		let mut best = f64::NEG_INFINITY;
		for bits in 1u32..(1u32 << n) {
			if bits.count_ones() > 5 {
				continue;
			}
			let mask = sim::CardMask::from_bits(bits);
			let Some(p) = sim::obs::preview_score(&mut scratch, g, mask, &alt) else {
				continue;
			};
			legal += 1;
			if p.chance {
				chance += 1;
				chance_clear += u32::from(p.score >= need);
			} else {
				det += 1;
				det_clear += u32::from(p.score >= need);
				best = best.max(p.score);
			}
		}
		Some((visible, need, n, legal, det, det_clear, best, chance, chance_clear))
	}

	/// OURS (Balatro model, docs/03 section 35), for the last-hand guard: what
	/// the player can work out from what is in view. `None` outside a round or
	/// while anything that scores is face down; else (chips still needed, the
	/// score and whether it drew randomness of playing the hand cards `picks`
	/// in pick order (`None` if that is not legal), the picks and score of the
	/// best play that clears the blind without randomness, if there is one:
	/// highest score, then fewest cards, then lowest positions, picked in the
	/// hand's order). Both play as a step with those picks would: forced cards
	/// first, which picks never name.
	#[allow(clippy::type_complexity)]
	fn last_hand_clear(
		&self, picks: Vec<usize>,
	) -> Option<(f64, Option<(f64, bool)>, Option<(Vec<usize>, f64)>)> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round || sim::obs::hidden_scoring_state(&g.areas) {
			return None;
		}
		let need = (g.blind.chips - g.round.chips).max(0.0);
		let cards = &g.areas.hand.cards;
		let n = cards.len().min(24);
		let forced: Vec<usize> = (0..n).filter(|&i| cards[i].forced.is_locked()).collect();
		let alt = sim::rng::PseudoRandom::new_untraced("OURS~last_hand_clear");
		let mut scratch = sim::game::Scratch::default();
		let mut score = |picks: &[usize]| {
			let order: Vec<usize> = forced.iter().chain(picks).copied().collect();
			if order.is_empty() || order.len() > 5 {
				return None;
			}
			if order.is_sorted() {
				let mask = order.iter().copied().collect();
				return sim::obs::preview_score(&mut scratch, g, mask, &alt);
			}
			let mut copy = g.clone();
			let mask = in_pick_order(&mut copy, &order)?;
			sim::obs::preview_score(&mut scratch, &copy, mask, &alt)
		};
		let chosen = if picks.iter().any(|&i| i >= n || forced.contains(&i)) {
			None
		} else {
			score(&picks).map(|p| (p.score, p.chance))
		};
		let mut best: Option<(Vec<usize>, f64)> = None;
		for bits in 0u32..(1u32 << n) {
			if bits.count_ones() > 5 {
				continue;
			}
			let picks: Vec<usize> = (0..n).filter(|&i| bits >> i & 1 == 1).collect();
			if picks.iter().any(|i| forced.contains(i)) {
				continue;
			}
			let Some(p) = score(&picks) else {
				continue;
			};
			if p.chance || p.score < need {
				continue;
			}
			if best
				.as_ref()
				.is_none_or(|(b, s)| p.score > *s || (p.score == *s && picks.len() < b.len()))
			{
				best = Some((picks, p.score));
			}
		}
		Some((need, chosen, best))
	}

	/// OURS (Balatro model, docs/03 section 36), a diagnostic of the round's
	/// hand from what is in view: for each of `plays` (the picks of a play,
	/// in pick order) the fraction of `scenarios` draws of the chance effects
	/// in which it clears the blind. Empty `plays`: every legal play in hand
	/// order, as (picks, fraction), those that never clear left out. `None`
	/// outside a round or while anything that scores is face down.
	#[allow(clippy::needless_pass_by_value)]
	fn clear_chances(&self, plays: Vec<Vec<usize>>, scenarios: u32) -> Option<Vec<(Vec<usize>, f64)>> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round || sim::obs::hidden_scoring_state(&g.areas) {
			return None;
		}
		let alts = chance_streams(scenarios);
		let mut scratch = sim::game::Scratch::default();
		let every = plays.is_empty();
		let plays = if every { hand_plays(g) } else { plays };
		let forced = forced_cards(g);
		let mut out = Vec::new();
		for picks in plays {
			let order: Vec<usize> = forced.iter().chain(&picks).copied().collect();
			let p = clear_chance(&mut scratch, g, &order, &alts).unwrap_or(0.0);
			if !every || p > 0.0 {
				out.push((picks, p));
			}
		}
		Some(out)
	}

	/// OURS (docs/03 section 36), a diagnostic: the highest score without
	/// randomness of a play of the hand in view, over every order of its cards
	/// (`cards`), or over up to `jokers` orders of the jokers with the cards in
	/// hand order. Stops at the first that clears the blind.
	fn best_order(&self, cards: bool, jokers: usize) -> Option<f64> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round || sim::obs::hidden_scoring_state(&g.areas) {
			return None;
		}
		let need = (g.blind.chips - g.round.chips).max(0.0);
		let alt = chance_streams(1);
		let forced = forced_cards(g);
		let mut scratch = sim::game::Scratch::default();
		let mut best = f64::NEG_INFINITY;
		if cards {
			for picks in hand_plays(g) {
				for picks in permutations(picks.len(), usize::MAX)
					.into_iter()
					.map(|p| p.into_iter().map(|i| picks[i]).collect::<Vec<_>>())
				{
					let order: Vec<usize> = forced.iter().chain(&picks).copied().collect();
					if let Some(p) = preview_order(&mut scratch, g, &order, &alt[0]) {
						if !p.chance {
							best = best.max(p.score);
						}
					}
					if best >= need {
						return Some(best);
					}
				}
			}
		}
		if jokers > 0 {
			for order in permutations(g.areas.jokers.len(), jokers) {
				let mut copy = g.clone();
				copy.areas.jokers = order.iter().map(|&i| g.areas.jokers[i].clone()).collect();
				for picks in hand_plays(g) {
					let order: Vec<usize> = forced.iter().chain(&picks).copied().collect();
					if let Some(p) = preview_order(&mut scratch, &copy, &order, &alt[0]) {
						if !p.chance {
							best = best.max(p.score);
						}
					}
				}
				if best >= need {
					return Some(best);
				}
			}
		}
		Some(best)
	}

	/// OURS (Balatro model, docs/03 section 42), for the joker-order rule:
	/// every order of the 2 to 6 jokers (one reorder reaches each), the
	/// current order first, for the play of the hand cards `picks` (pick
	/// order; forced cards first, as a step plays them). Every order plays in
	/// the same chance scenarios (`scenarios` of them, or 1 if no order draws
	/// randomness), with the hand's own effects. Per order: the jokers'
	/// current places in their new order; the fraction of scenarios that
	/// clear the blind; the mean score; whether the hand's effects other than
	/// its score and the jokers' order equal the current order's in every
	/// scenario; and, when this order and the current one both clear in every
	/// scenario, the hand and the round's end played out (its payout counted):
	/// the mean money then, and whether everything else equals the current
	/// order's. Also whether any order drew randomness. `None` outside a
	/// round, while anything that scores is face down, with fewer than 2 or
	/// more than 6 jokers, or if the play is not legal.
	#[allow(clippy::type_complexity, clippy::needless_pass_by_value)]
	fn joker_orders(
		&self, picks: Vec<usize>, scenarios: u32,
	) -> Option<(bool, Vec<(Vec<usize>, f64, f64, bool, Option<(f64, bool)>)>)> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round || sim::obs::hidden_scoring_state(&g.areas) {
			return None;
		}
		let nj = g.areas.jokers.len();
		if !(2..=6).contains(&nj) {
			return None;
		}
		let n = g.areas.hand.cards.len().min(24);
		let forced = forced_cards(g);
		if picks.iter().any(|&i| i >= n || forced.contains(&i)) {
			return None;
		}
		let order: Vec<usize> = forced.iter().chain(&picks).copied().collect();
		if order.is_empty() || order.len() > 5 {
			return None;
		}
		let need = (g.blind.chips - g.round.chips).max(0.0);
		let games: Vec<SimGame> = joker_orders_of(nj)
			.iter()
			.map(|p| {
				let mut c = g.clone();
				c.areas.jokers = p.iter().map(|&i| g.areas.jokers[i].clone()).collect();
				c
			})
			.collect();
		let alts = chance_streams(scenarios);
		let mut scratch = sim::game::Scratch::default();
		let first: Vec<Option<HandEffect>> =
			games.iter().map(|c| hand_effect(&mut scratch, c, &order, &alts[0], false)).collect();
		first[0]?;
		let chance = first.iter().flatten().any(|e| e.chance);
		let used = if chance { &alts[..] } else { &alts[..1] };
		let effects: Vec<Option<Vec<HandEffect>>> = games
			.iter()
			.zip(first)
			.map(|(c, e0)| {
				let mut all = vec![e0?];
				for alt in &used[1..] {
					all.push(hand_effect(&mut scratch, c, &order, alt, false)?);
				}
				Some(all)
			})
			.collect();
		let clears = |es: &[HandEffect]| es.iter().all(|e| e.score >= need);
		let current = effects[0].clone()?;
		let ending = |c: &SimGame, scratch: &mut sim::game::Scratch| -> Option<Vec<HandEffect>> {
			used.iter().map(|alt| hand_effect(scratch, c, &order, alt, true)).collect()
		};
		let current_end = if clears(&current) { ending(&games[0], &mut scratch) } else { None };
		let mut out = Vec::new();
		for ((p, c), es) in joker_orders_of(nj).into_iter().zip(&games).zip(&effects) {
			let Some(es) = es else {
				continue;
			};
			#[allow(clippy::cast_precision_loss)]
			let k = es.len() as f64;
			#[allow(clippy::cast_precision_loss)]
			let p_clear = es.iter().filter(|e| e.score >= need).count() as f64 / k;
			let mean = es.iter().map(|e| e.score).sum::<f64>() / k;
			let same = es.iter().zip(&current).all(|(a, b)| a.all == b.all);
			let develop = match (&current_end, clears(es)) {
				(Some(cur), true) => ending(c, &mut scratch).map(|end| {
					let money = end.iter().map(|e| e.money).sum::<f64>() / k;
					(money, end.iter().zip(cur).all(|(a, b)| a.rest == b.rest))
				}),
				_ => None,
			};
			out.push((p, p_clear, mean, same, develop));
		}
		Some((chance, out))
	}

	/// OURS (docs/03 section 112): the table of values of the blind this env is
	/// in (`sim::plan::blind_table`), fitted on `deals` hands with `draws` draws
	/// after each move and `bins` bins of the chips needed; a hand left over is
	/// worth `bonus`; `lift` puts right what it says while discards are left
	/// (`sim::plan::PlanSize`). `None` outside a round, while anything that
	/// scores is face down, and where a boss is beyond the plan.
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (deals, draws, bins, bonus, seed, lift = (0.0, 0.0)))]
	fn plan_table(
		&self, py: Python<'_>, deals: usize, draws: usize, bins: usize, bonus: f64, seed: u64, lift: (f64, f64),
	) -> Option<PyBlindTable> {
		let g = self.env.game();
		let size = sim::plan::PlanSize { deals, draws, bins, bonus, lift };
		py.detach(|| sim::plan::blind_table(g, size, seed)).map(|table| PyBlindTable { table })
	}

	/// OURS (docs/03 section 115): the chance to beat the blind this env has
	/// just entered, before its hand is seen, by a table of that size. `None`
	/// as for `plan_table`.
	fn plan_start(&self, py: Python<'_>, deals: usize, draws: usize, bins: usize, seed: u64) -> Option<f64> {
		let g = self.env.game();
		let size = sim::plan::PlanSize { deals, draws, bins, bonus: 0.0, lift: (0.0, 0.0) };
		py.detach(|| sim::plan::blind_start(g, size, seed))
	}

	/// OURS (docs/03 section 115): a number that two envs share where
	/// `plan_start` says the same of their blinds. `None` outside a round.
	fn plan_key(&self) -> Option<u64> {
		sim::plan::blind_key(self.env.game())
	}

	/// OURS (docs/03 section 112), a check: what `table` alone says of the hand
	/// in view, (worth, chance).
	fn plan_worth(&self, table: PyRef<'_, PyBlindTable>) -> Option<(f64, f64)> {
		sim::plan::table_worth(self.env.game(), &table.table).map(|x| (x[0], x[1]))
	}

	/// OURS (docs/03 section 112): every legal play and discard as (whether it
	/// is a play, its picks (a play's in the order to play them in), its worth by `table`, the chance in it that the
	/// blind is beaten, the draws they are the mean of), best first. `stages`:
	/// how many moves are still looked at, and with how many draws in all, one
	/// stage after the other (all of them in the first); the moves `also` (as
	/// whether it is a play, its picks) stay to the end.
	#[allow(clippy::needless_pass_by_value, clippy::type_complexity)]
	#[pyo3(signature = (table, stages, seed, also = Vec::new()))]
	fn plan_moves(
		&self, py: Python<'_>, table: PyRef<'_, PyBlindTable>, stages: Vec<(usize, usize)>, seed: u64,
		also: Vec<(bool, Vec<usize>)>,
	) -> Vec<(bool, Vec<usize>, f64, f64, u32)> {
		let g = self.env.game();
		let forced = forced_cards(g);
		let t = &table.table;
		let also: Vec<(bool, sim::CardMask)> = also
			.into_iter()
			.map(|(play, picks)| (play, forced.iter().copied().chain(picks).filter(|&i| i < 24).collect()))
			.collect();
		py.detach(|| sim::plan::planned_moves(g, t, &stages, &also, seed))
			.into_iter()
			.map(|m| {
				let picks = m.cards[..m.count].iter().copied().filter(|i| !forced.contains(i)).collect();
				(m.play, picks, m.value, m.chance, m.worlds)
			})
			.collect()
	}

	/// OURS (docs/03 section 112), a check: the best score of the hand in view
	/// as the plan sees it.
	fn plan_best(&self) -> Option<f64> {
		sim::plan::plan_best(self.env.game())
	}

	/// OURS (docs/03 section 42): the jokers' card ids, in their order.
	fn joker_ids(&self) -> Vec<u32> {
		self.env.game().areas.jokers.iter().map(|j| j.core.id).collect()
	}

	/// OURS (docs/03 section 36), a diagnostic: for each of `discards` (the
	/// picks of a discard; empty: every legal one), the mean over `worlds`
	/// draws of everything the player cannot see (the deck's order, chance
	/// effects; `Game::resample_hidden`) of the chance that the best play of
	/// the hand after it clears the blind. Every discard meets the same
	/// worlds, named `seed`. `None` outside a round or while anything that
	/// scores is face down.
	fn discard_chances(
		&self, py: Python<'_>, discards: Vec<Vec<usize>>, worlds: u32, seed: &str,
	) -> Option<Vec<(Vec<usize>, f64)>> {
		let g = self.env.game();
		if g.flow.phase != sim::Phase::Round || sim::obs::hidden_scoring_state(&g.areas) {
			return None;
		}
		let discards = if discards.is_empty() { hand_plays(g) } else { discards };
		Some(py.detach(|| {
			let alts = chance_streams(8);
			let forced = forced_cards(g);
			// The worlds are shared over the cores. Every chance is a multiple
			// of 1/8, so the order of the sums does not show in them.
			let sums = (0..worlds)
				.into_par_iter()
				.map_init(sim::game::Scratch::default, |scratch, w| {
					let mut world = g.clone();
					world.resample_hidden(&format!("{seed}~{w}"));
					let mut chances = vec![0.0; discards.len()];
					for (picks, chance) in discards.iter().zip(&mut chances) {
						let mask: sim::CardMask = forced.iter().chain(picks).copied().collect();
						let mut after = world.clone();
						if after.step(sim::Action::Discard(mask)).is_err()
							|| after.flow.phase != sim::Phase::Round
						{
							continue;
						}
						*chance = best_chance(scratch, &after, &alts);
					}
					chances
				})
				.reduce(
					|| vec![0.0; discards.len()],
					|mut a, b| {
						a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
						a
					},
				);
			discards
				.into_iter()
				.zip(sums)
				.map(|(d, s)| (d, s / f64::from(worlds.max(1))))
				.collect()
		}))
	}
}

/// OURS (docs/03 section 112): the values of a blind's hands, for `plan_moves`.
#[pyclass(name = "BlindTable", module = "antezero_sim", frozen)]
pub(crate) struct PyBlindTable {
	table: sim::plan::BlindTable,
}

/// `n` streams of chance outcomes.
fn chance_streams(n: u32) -> Vec<sim::rng::PseudoRandom> {
	(0..n.max(1))
		.map(|k| sim::rng::PseudoRandom::new_untraced(&format!("OURS~chance~{k}")))
		.collect()
}

/// OURS (docs/03 section 42): what a play does in one chance scenario.
#[derive(Clone, Copy)]
struct HandEffect {
	score: f64,
	chance: bool,
	/// Money after the play (and, played out, the round's payout).
	money: f64,
	/// A hash of everything the play leaves but its score and the jokers' order.
	all: u64,
	/// The same without the money.
	rest: u64,
}

/// Feeds formatted text to a hasher.
struct HashText(std::collections::hash_map::DefaultHasher);

impl std::fmt::Write for HashText {
	fn write_str(&mut self, s: &str) -> std::fmt::Result {
		use std::hash::Hasher;
		self.0.write(s.as_bytes());
		Ok(())
	}
}

fn debug_hash<T: std::fmt::Debug>(x: &T) -> u64 {
	use std::fmt::Write;
	use std::hash::Hasher;
	let mut h = HashText(std::collections::hash_map::DefaultHasher::new());
	let _ = write!(h, "{x:?}");
	h.0.finish()
}

/// OURS (docs/03 section 42): the play of the hand cards `order` (in that
/// order) on a copy of `g` that draws from `alt`, with the hand's own effects
/// (`Game::preview_hand`), or, `full`, as a step plays it with the round's end
/// that follows (the payout counted in the money).
fn hand_effect(
	scratch: &mut sim::game::Scratch, g: &SimGame, order: &[usize], alt: &sim::rng::PseudoRandom, full: bool,
) -> Option<HandEffect> {
	let copy = scratch.copy(g, alt);
	let mask = if order.is_sorted() {
		order.iter().copied().collect()
	} else {
		in_pick_order(copy, order)?
	};
	let before = copy.rng.draws();
	let score = if full {
		copy.step(sim::Action::Play(mask)).ok()?;
		copy.run.last_hand_score
	} else {
		copy.preview_hand(mask).ok()?
	};
	let chance = copy.rng.draws() != before;
	let money = copy.run.dollars + if full { copy.round.cash_out } else { 0.0 };
	copy.areas.jokers.sort_by_key(|j| j.core.id);
	copy.round.chips = 0.0;
	copy.run.last_hand_score = 0.0;
	copy.run.last_hand_chips = 0.0;
	copy.run.last_hand_mult = 0.0;
	let all = debug_hash(&(&copy.areas, &copy.run, &copy.round, &copy.hands, &copy.tags));
	copy.run.dollars = 0.0;
	copy.run.earned = 0.0;
	copy.run.dollar_buffer = None;
	copy.round.cash_out = 0.0;
	let rest = debug_hash(&(&copy.areas, &copy.run, &copy.round, &copy.hands, &copy.tags));
	Some(HandEffect { score, chance, money, all, rest })
}

/// OURS (docs/03 section 42): every order of `n` jokers as their current
/// places, the current order first.
fn joker_orders_of(n: usize) -> Vec<Vec<usize>> {
	fn rec(rest: &mut Vec<usize>, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
		if rest.is_empty() {
			out.push(cur.clone());
			return;
		}
		for i in 0..rest.len() {
			let x = rest.remove(i);
			cur.push(x);
			rec(rest, cur, out);
			cur.pop();
			rest.insert(i, x);
		}
	}
	let mut out = Vec::new();
	rec(&mut (0..n).collect(), &mut Vec::new(), &mut out);
	out
}

/// The positions of the hand's forced cards.
fn forced_cards(g: &SimGame) -> Vec<usize> {
	let cards = &g.areas.hand.cards;
	(0..cards.len().min(24)).filter(|&i| cards[i].forced.is_locked()).collect()
}

/// The picks of every play (or discard) of 1 to 5 hand cards in hand order,
/// forced cards (which picks never name) counted but left out.
fn hand_plays(g: &SimGame) -> Vec<Vec<usize>> {
	let n = g.areas.hand.cards.len().min(24);
	let forced = forced_cards(g);
	(0u32..(1u32 << n))
		.filter(|b| (1..=5).contains(&(b.count_ones() as usize + forced.len())))
		.map(|b| (0..n).filter(|&i| b >> i & 1 == 1).collect::<Vec<_>>())
		.filter(|p| !p.iter().any(|i| forced.contains(i)))
		.collect()
}

/// The preview of playing the hand cards `order` in that order.
fn preview_order(
	scratch: &mut sim::game::Scratch, g: &SimGame, order: &[usize], alt: &sim::rng::PseudoRandom,
) -> Option<sim::obs::PlayPreview> {
	if order.is_empty() || order.len() > 5 {
		return None;
	}
	if order.is_sorted() {
		return sim::obs::preview_score(scratch, g, order.iter().copied().collect(), alt);
	}
	let mut copy = g.clone();
	let mask = in_pick_order(&mut copy, order)?;
	sim::obs::preview_score(scratch, &copy, mask, alt)
}

/// The fraction of the streams `alts` in which playing `order` clears the
/// blind; `None` if the play is not legal.
fn clear_chance(
	scratch: &mut sim::game::Scratch, g: &SimGame, order: &[usize], alts: &[sim::rng::PseudoRandom],
) -> Option<f64> {
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let first = preview_order(scratch, g, order, &alts[0])?;
	if !first.chance {
		return Some(f64::from(u8::from(first.score >= need)));
	}
	let hits = alts
		.iter()
		.filter(|alt| preview_order(scratch, g, order, alt).is_some_and(|p| p.score >= need))
		.count();
	Some(hits as f64 / alts.len() as f64)
}

/// The chance that the hand's best play clears the blind.
fn best_chance(scratch: &mut sim::game::Scratch, g: &SimGame, alts: &[sim::rng::PseudoRandom]) -> f64 {
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let forced = forced_cards(g);
	let mut open = Vec::new();
	for picks in hand_plays(g).into_iter().rev() {
		let order: Vec<usize> = forced.iter().chain(&picks).copied().collect();
		match preview_order(scratch, g, &order, &alts[0]) {
			Some(p) if !p.chance && p.score >= need => return 1.0,
			Some(p) if p.chance => open.push(order),
			_ => {}
		}
	}
	open.iter()
		.filter_map(|order| clear_chance(scratch, g, order, alts))
		.fold(0.0, f64::max)
}

/// The orders of `n` things: all of them, or `limit` pseudo-random ones.
fn permutations(n: usize, limit: usize) -> Vec<Vec<usize>> {
	let total = (1..=n).try_fold(1usize, usize::checked_mul).unwrap_or(usize::MAX);
	if total > limit {
		let mut state = 0x9E37_79B9_7F4A_7C15_u64;
		return (0..limit)
			.map(|_| {
				let mut p: Vec<usize> = (0..n).collect();
				for i in (1..n).rev() {
					state ^= state << 13;
					state ^= state >> 7;
					state ^= state << 17;
					p.swap(i, (state % (i as u64 + 1)) as usize);
				}
				p
			})
			.collect();
	}
	let mut out: Vec<Vec<usize>> = vec![Vec::new()];
	for i in 0..n {
		out = out
			.into_iter()
			.flat_map(|p| {
				(0..=p.len()).map(move |at| {
					let mut q = p.clone();
					q.insert(at, i);
					q
				})
			})
			.collect();
	}
	out
}

/// OURS: moves the hand cards at the positions `order` of `g` into that order,
/// as `BalEnv` does before it plays them, and gives their new positions.
/// `None` if the game refuses a move.
fn in_pick_order(g: &mut sim::game::Game, order: &[usize]) -> Option<sim::CardMask> {
	let ids: Vec<u32> = order.iter().map(|&i| g.areas.hand.cards[i].core.id).collect();
	let at = |g: &sim::game::Game, id: u32| g.areas.hand.cards.iter().position(|c| c.core.id == id);
	for pair in ids.windows(2) {
		let (p, q) = (at(g, pair[1])?, at(g, pair[0])?);
		if p < q {
			g.step(sim::Action::MoveHand {
				from: u8::try_from(p).ok()?,
				to: u8::try_from(q).ok()?,
			})
			.ok()?;
		}
	}
	ids.iter().map(|&id| at(g, id)).collect()
}
