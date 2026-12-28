//! OURS (Balatro model, docs/03 section 112): how likely each play and discard
//! is to lead to a beaten blind when the rest of the blind is played nearly as
//! well as the cards allow.
//!
//! A table of values over (hands left, discards left, chips needed, class of
//! the hand in view) is fitted by value iteration on hands dealt from the cards
//! still in the deck, scored by the game's own scoring with the state's jokers,
//! levels and blind. The moves in view are then taken in the real state, with
//! the cards they draw sampled from the deck. Only what the player can see is
//! used: the deck as a set of cards, never its order.

use crate::actions::Action;
use crate::card::{CardFace, CardMask, Forced, Kind, PlayingCard, SuitTest, canon_key};
use crate::data::{BlindKind, Edition, Enhancement, HandType, Joker, Seal, Suit};
use crate::event::EventQueue;
use crate::game::{Game, Phase, Scratch, State};
use crate::hand_eval::{self, EvalFlags};
use crate::obs::hidden_scoring_state;
use crate::rng::PseudoRandom;
use crate::{flow, num, round};
use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// The most hand cards a plan looks at.
const MAX_HAND: usize = 14;
/// So many of a table's deals share their scorers. The deals are looked at side
/// by side where there are threads for it, with the same outcome on any number.
const SHARED: usize = 25;
/// Classes of a hand by what it could still become: the most cards of a suit,
/// the most ranks of a straight, and its pairs.
const POTENTIALS: usize = 4 * 4 * 3;
/// Classes of a hand by the score of its best play.
const SCORE_BINS: usize = 12;
const CLASSES: usize = SCORE_BINS * POTENTIALS;
const TYPES: usize = HandType::ALL.len();

/// A small random stream.
#[derive(Clone)]
struct Fast(u64);

impl Fast {
	fn new(seed: u64, k: u64) -> Fast {
		let mut x = seed
			.wrapping_mul(0x9E37_79B9_7F4A_7C15)
			.wrapping_add(k.wrapping_mul(0xD1B5_4A32_D192_ED03))
			.wrapping_add(0x2545_F491_4F6C_DD1D);
		x ^= x >> 32;
		x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
		x ^= x >> 29;
		Fast(x | 1)
	}

	fn next(&mut self) -> u64 {
		self.0 ^= self.0 << 13;
		self.0 ^= self.0 >> 7;
		self.0 ^= self.0 << 17;
		self.0
	}

	fn below(&mut self, n: usize) -> usize {
		((u128::from(self.next()) * n as u128) >> 64) as usize
	}
}

/// The `k` cards of `from` that are worth most.
fn top(mut from: u32, k: usize, worth: &[f64; MAX_HAND]) -> u32 {
	if from.count_ones() as usize <= k {
		return from;
	}
	let mut out = 0;
	for _ in 0..k {
		let (mut at, mut most) = (from.trailing_zeros(), f64::NEG_INFINITY);
		let mut rest = from;
		while rest != 0 {
			let i = rest.trailing_zeros();
			rest &= rest - 1;
			if worth[i as usize] > most {
				most = worth[i as usize];
				at = i;
			}
		}
		out |= 1 << at;
		from &= !(1 << at);
	}
	out
}

/// The `k` cards of `from` that are worth least.
fn bottom(from: u32, k: usize, worth: &[f64; MAX_HAND]) -> u32 {
	let n = from.count_ones() as usize;
	if n <= k { from } else { from & !top(from, n - k, worth) }
}

/// A play worth scoring.
#[derive(Clone, Copy)]
struct Core {
	/// The joker-free estimate times what such plays have scored over it.
	expected: f64,
	estimate: f64,
	kind: usize,
	mask: u32,
}

/// What a card adds to a play that scores it, and whether it multiplies.
#[derive(Clone, Copy)]
struct Gain {
	worth: f64,
	times: bool,
}

/// Scores plays of any cards with the jokers, levels and blind of one state.
struct Scorer {
	/// The state as the scoring finds it, without hand cards. Never scored in.
	base: Game,
	work: Game,
	flags: EvalFlags,
	splash: bool,
	board: bool,
	fist: bool,
	min_cards: usize,
	/// For each kind of play: the mean of its score over its joker-free
	/// estimate, and the number of plays that is the mean of.
	ratio: [(f64, f64); 2 * TYPES],
	/// Whether scoring drew randomness.
	chancy: bool,
	/// Whether what a card adds depends on the others so much that the best play is worth a second look.
	fussy: bool,
	/// Whether the order in which cards are played may matter; whether the first one pays most (Hanging Chad).
	ordered: bool,
	first: bool,
	/// What plain cards add to a play (`gain`), by rank and suit (NaN: not known yet), and what other cards do.
	plain: [Gain; 64],
	special: Vec<(CardFace, Gain)>,
	plays: Vec<Core>,
}

impl Scorer {
	fn new(g: &Game) -> Scorer {
		let mut s = Scorer {
			base: g.clone(),
			work: g.clone(),
			flags: EvalFlags::default(),
			splash: false,
			board: false,
			fist: false,
			min_cards: 1,
			ratio: [(1.0, 0.0); 2 * TYPES],
			chancy: false,
			fussy: false,
			ordered: false,
			first: false,
			plain: [Gain { worth: f64::NAN, times: false }; 64],
			special: Vec::new(),
			plays: Vec::with_capacity(64),
		};
		s.set(g);
		let owns = |j| g.areas.owns_joker(j);
		let times = |c: &PlayingCard| c.enhancement == Enhancement::Glass || c.core.edition == Some(Edition::Polychrome);
		s.first = g.areas.has_joker(Joker::HangingChad);
		s.ordered = s.first
			|| [Joker::Photograph, Joker::Triboulet, Joker::Bloodstone, Joker::Ancient, Joker::Idol].into_iter().any(owns)
			|| g.areas.deck.iter().chain(&g.areas.hand.cards).any(times);
		s
	}

	/// The places of the cards `mask` of `hand` in the order that scores most,
	/// as far as the cards tell: those that multiply last, but with Hanging
	/// Chad the best first.
	fn order(&mut self, hand: &[PlayingCard], mask: u32) -> ([usize; 5], usize) {
		let (mut out, mut n) = ([0usize; 5], 0);
		for i in 0..hand.len() {
			if mask >> i & 1 == 1 && n < 5 {
				out[n] = i;
				n += 1;
			}
		}
		if self.ordered && n > 1 {
			let mut keys = [(0.0f64, 0usize); 5];
			for k in 0..n {
				let g = self.gain(&hand[out[k]]);
				keys[k] = (if self.first { -g.worth } else { f64::from(u8::from(g.times)) }, out[k]);
			}
			keys[..n].sort_by(|a, b| a.0.total_cmp(&b.0));
			for k in 0..n {
				out[k] = keys[k].1;
			}
		}
		(out, n)
	}

	/// Scores in the state of `g` from now on (its hand is not used).
	fn set(&mut self, g: &Game) {
		let base = &mut self.base;
		base.clone_from(g);
		base.blind.triggered = false;
		base.flow.hand_text_cleared = false;
		base.flow.state = State::HandPlayed;
		base.flow.state_complete = true;
		base.flow.scored = false;
		flow::ease_hands_played(&mut base.round, -1.0);
		base.update_derived();
		base.events = EventQueue::muted();
		base.areas.hand.cards.clear();
		base.areas.play.clear();
		self.flags = base.areas.eval_flags();
		self.splash = base.areas.has_joker(Joker::Splash);
		self.board = base.areas.owns_joker(Joker::Blackboard);
		self.fist = base.areas.owns_joker(Joker::RaisedFist);
		self.fussy = self.splash;
		self.min_cards = if base.blind.active(BlindKind::Psychic) { 5 } else { 1 };
		self.work.clone_from(&self.base);
		self.work.events = EventQueue::muted();
	}

	/// What a card adds to a play that scores it, less what it adds while it is
	/// held, in chips of a play of 100 chips and 10 mult: measured, so with
	/// everything the jokers make of it.
	fn gain(&mut self, c: &PlayingCard) -> Gain {
		if c.core.debuff {
			return Gain { worth: 0.0, times: false };
		}
		let usual = c.enhancement == Enhancement::Base && c.core.edition.is_none() && c.seal.is_none() && c.perma_bonus == 0.0;
		let at = usize::from(c.rank.id()) * 4 + c.suit.index();
		if usual && !self.plain[at].worth.is_nan() {
			return self.plain[at];
		}
		let face = CardFace::of(c);
		if !usual && let Some(x) = self.special.iter().find(|x| x.0 == face) {
			return x.1;
		}
		let mut blank = PlayingCard::new(c.core.id, c.suit, c.rank);
		blank.core.debuff = true;
		let (level, blind, chancy) = (self.base.hands[HandType::HighCard], self.base.blind, self.chancy);
		self.base.blind.disabled = true;
		self.chancy = false;
		let luck = self.work.rng.clone();
		let mut sum = [0.0f64; 3];
		self.set_level(100.0, 10.0);
		for _ in 0..12 {
			sum[0] += self.score_as(&[*c, blank], &[0]);
			sum[1] += if self.board || self.fist { 0.0 } else { self.score_as(&[*c, blank], &[1]) };
			sum[2] += self.score_as(&[blank], &[0]);
			if !self.chancy {
				break;
			}
		}
		// Where chips and mult are huge, only what multiplies still shows.
		let mut big = [0.0f64; 2];
		if self.ordered {
			self.set_level(1e7, 1e7);
			for _ in 0..12 {
				big[0] += self.score_as(&[*c], &[0]);
				big[1] += self.score_as(&[blank], &[0]);
				if !self.chancy {
					break;
				}
			}
		}
		self.work.rng.clone_from(&luck);
		self.chancy |= chancy;
		self.base.blind = blind;
		self.base.hands[HandType::HighCard] = level;
		let held = if self.board || self.fist { sum[2] } else { sum[1] };
		let mut worth = if sum[2] > 0.0 { 100.0 * (sum[0] - held) / sum[2] } else { c.chip_bonus() };
		if c.seal == Some(Seal::Gold) {
			worth += 5.0;
		}
		let x = Gain { worth, times: big[0] > 1.02 * big[1] };
		if usual {
			self.plain[at] = x;
		} else {
			self.special.push((face, x));
		}
		x
	}

	fn set_level(&mut self, chips: f64, mult: f64) {
		let level = &mut self.base.hands[HandType::HighCard];
		(level.chips, level.mult) = (chips, mult);
	}

	/// What playing the cards `mask` of `hand` scores, in the order of `order`.
	fn score(&mut self, hand: &[PlayingCard], mask: u32) -> f64 {
		let (cards, n) = self.order(hand, mask);
		self.score_as(hand, &cards[..n])
	}

	/// What playing the cards of `hand` at the places `cards` scores, in that order.
	fn score_as(&mut self, hand: &[PlayingCard], cards: &[usize]) -> f64 {
		let Scorer { base, work, .. } = self;
		let (from, to) = (&base.areas, &mut work.areas);
		to.hand.cards.clear();
		to.play.clear();
		for &i in cards {
			let mut c = hand[i];
			c.forced = Forced::No;
			c.times_played += 1;
			if !base.setup.steamodded {
				c.played_this_ante = true;
			}
			to.play.push(c);
		}
		for (i, c) in hand.iter().enumerate() {
			if !cards.contains(&i) {
				let mut c = *c;
				c.forced = Forced::No;
				to.hand.cards.push(c);
			}
		}
		to.jokers.clone_from(&from.jokers);
		to.consumables.clone_from(&from.consumables);
		to.joker_buffer = from.joker_buffer;
		to.consumable_buffer = from.consumable_buffer;
		to.last_id = from.last_id;
		work.run = base.run;
		work.flow = base.flow;
		work.history = base.history;
		work.round = base.round;
		work.blind = base.blind;
		work.hands = base.hands;
		let before = work.rng.draws();
		round::evaluate_derived(work);
		if work.rng.draws() != before {
			self.chancy = true;
		}
		self.work.run.last_hand_score
	}

	fn push(&mut self, hand: &[PlayingCard], kind: HandType, core: u32, stones: u32, worth: &[f64; MAX_HAND]) {
		let all = (1u32 << hand.len()) - 1;
		let mut mask = core;
		let room = |m: u32| 5usize.saturating_sub(m.count_ones() as usize);
		if room(mask) > 0 && stones & !mask != 0 {
			mask |= top(stones & !mask, room(mask), worth);
		}
		if self.splash && room(mask) > 0 {
			let good = (0..hand.len()).filter(|&i| worth[i] > 0.0).fold(0u32, |m, i| m | 1 << i);
			mask |= top(good & !mask, room(mask), worth);
		}
		let level = &self.base.hands[kind];
		let mut chips = level.chips;
		for (i, c) in hand.iter().enumerate() {
			if mask >> i & 1 == 1 {
				chips += c.chip_bonus();
			}
		}
		let estimate = (chips * level.mult).max(1.0);
		if (mask.count_ones() as usize) < self.min_cards {
			mask |= bottom(all & !mask, self.min_cards - mask.count_ones() as usize, worth);
		}
		let kind = kind.index();
		self.plays.push(Core {
			expected: estimate * self.ratio[kind].0,
			estimate,
			kind,
			mask,
		});
		if self.board || self.fist {
			let mut with = Vec::new();
			if self.board {
				let smeared = self.flags.smeared;
				let red = (0..hand.len()).filter(|&i| !hand[i].is_black(smeared)).fold(0u32, |m, i| m | 1 << i);
				if (red | mask).count_ones() <= 5 {
					with.push(red | mask);
				}
			}
			if self.fist && room(mask) > 0 {
				// The hand is sorted by rank, high to low.
				let mut m = mask;
				for i in (0..hand.len()).rev() {
					if room(m) > 0 && !hand[i].is_stone() {
						m |= 1 << i;
					}
				}
				with.push(m);
			}
			for m in with {
				if m != mask {
					self.plays.push(Core {
						expected: estimate * self.ratio[TYPES + kind].0,
						estimate,
						kind: TYPES + kind,
						mask: m,
					});
				}
			}
		}
	}

	/// Lists the plays worth scoring of `hand` (sorted by rank, high to low)
	/// and gives the class of what it could still become.
	fn cores(&mut self, hand: &[PlayingCard]) -> usize {
		self.plays.clear();
		let n = hand.len();
		if n == 0 {
			return 0;
		}
		let mut w = [0.0f64; MAX_HAND];
		let mut by_rank = [0u32; 15];
		let mut by_suit = [0u32; 4];
		let (mut stones, mut ranks) = (0u32, 0u32);
		for (i, c) in hand.iter().enumerate() {
			w[i] = self.gain(c).worth;
			if c.is_stone() {
				stones |= 1 << i;
				continue;
			}
			by_rank[usize::from(c.rank.id())] |= 1 << i;
			ranks |= 1 << c.rank.id();
			for (s, suit) in Suit::ALL.into_iter().enumerate() {
				if c.is_suit(suit, SuitTest::Flush, self.flags.smeared) {
					by_suit[s] |= 1 << i;
				}
			}
		}
		if ranks >> 14 & 1 == 1 {
			ranks |= 1 << 1;
		}
		let easy = usize::from(self.flags.four_fingers);
		let suited = by_suit.iter().map(|m| m.count_ones() as usize).max().unwrap_or(0) + easy;
		let window = (1..=10).map(|low| (ranks >> low & 31).count_ones() as usize).max().unwrap_or(0) + easy;
		// The groups of a rank, highest rank first.
		let (mut pairs, mut n_pairs) = ([0usize; 13], 0);
		let (mut trips, mut n_trips) = ([0usize; 13], 0);
		for r in (2..15).rev() {
			let k = by_rank[r].count_ones();
			if k >= 2 {
				pairs[n_pairs] = r;
				n_pairs += 1;
			}
			if k >= 3 {
				trips[n_trips] = r;
				n_trips += 1;
			}
		}
		let made = if n_trips > 0 || n_pairs > 1 { 2 } else { usize::from(n_pairs > 0) };
		let class = (suited.saturating_sub(2).min(3) * 4 + window.saturating_sub(2).min(3)) * 3 + made;
		// Cards of a rank.
		let first = (0..n).find(|&i| stones >> i & 1 == 0);
		if let Some(i) = first {
			self.push(hand, HandType::HighCard, 1 << i, stones, &w);
			let other = top(((1u32 << n) - 1) & !stones, 1, &w);
			if other != 1 << i {
				self.push(hand, HandType::HighCard, other, stones, &w);
			}
		} else {
			self.push(hand, HandType::HighCard, 0, stones, &w);
		}
		for a in 0..n_pairs {
			let ra = by_rank[pairs[a]];
			self.push(hand, HandType::Pair, top(ra, 2, &w), stones, &w);
			for &rb in &pairs[a + 1..n_pairs] {
				self.push(hand, HandType::TwoPair, top(ra, 2, &w) | top(by_rank[rb], 2, &w), stones, &w);
			}
		}
		for &t in &trips[..n_trips] {
			let rt = by_rank[t];
			self.push(hand, HandType::ThreeOfAKind, top(rt, 3, &w), stones, &w);
			for &p in &pairs[..n_pairs] {
				if p != t {
					self.push(hand, HandType::FullHouse, top(rt, 3, &w) | top(by_rank[p], 2, &w), stones, &w);
				}
			}
			if rt.count_ones() >= 4 {
				self.push(hand, HandType::FourOfAKind, top(rt, 4, &w), stones, &w);
			}
			if rt.count_ones() >= 5 {
				self.push(hand, HandType::FiveOfAKind, top(rt, 5, &w), 0, &w);
			}
		}
		if self.flags.four_fingers || self.flags.shortcut {
			// Straights and flushes of other rules: every subset of four or five cards.
			let mut found = Vec::new();
			for m in 1u32..1 << n {
				if !(4..=5).contains(&m.count_ones()) {
					continue;
				}
				let mut cards = [&hand[0]; 5];
				let mut k = 0;
				for (i, c) in hand.iter().enumerate() {
					if m >> i & 1 == 1 {
						cards[k] = c;
						k += 1;
					}
				}
				if let Some(t) = hand_eval::evaluate(&cards[..k], self.flags).top
					&& matches!(t.hand, HandType::Straight | HandType::Flush | HandType::StraightFlush)
				{
					found.push((t.hand, m));
				}
			}
			for (kind, m) in found {
				self.push(hand, kind, m, 0, &w);
			}
			return class;
		}
		for m in by_suit {
			if m.count_ones() >= 5 {
				self.push(hand, HandType::Flush, top(m, 5, &w), 0, &w);
			}
		}
		for low in 1..=10usize {
			if ranks >> low & 31 != 31 {
				continue;
			}
			let pick = |within: u32| {
				(low..low + 5)
					.map(|r| top(by_rank[if r == 1 { 14 } else { r }] & within, 1, &w))
					.fold(Some(0u32), |m, c| if c == 0 { None } else { m.map(|m| m | c) })
			};
			if let Some(m) = pick(u32::MAX) {
				self.push(hand, HandType::Straight, m, 0, &w);
			}
			for m in by_suit {
				if m.count_ones() >= 5
					&& let Some(m) = pick(m)
				{
					self.push(hand, HandType::StraightFlush, m, 0, &w);
				}
			}
		}
		class
	}

	/// The score of the best play of `hand` (sorted by rank, high to low) and
	/// the class of what it could still become.
	fn best(&mut self, hand: &[PlayingCard]) -> (f64, usize) {
		let class = self.cores(hand);
		let mut plays = std::mem::take(&mut self.plays);
		plays.sort_unstable_by(|a, b| b.expected.total_cmp(&a.expected));
		// Every play meets the same luck.
		let luck: Option<PseudoRandom> = self.chancy.then(|| self.work.rng.clone());
		let mut most: f64 = 0.0;
		let mut mask = 0;
		let mut tried = 0;
		for p in &plays {
			let known = self.ratio[p.kind].1 >= 6.0;
			if known && (tried >= 8 || (tried >= 2 && p.expected * 1.8 < most)) {
				continue;
			}
			tried += 1;
			if let Some(luck) = &luck {
				self.work.rng.clone_from(luck);
			}
			let s = self.score(hand, p.mask);
			let (mean, k) = &mut self.ratio[p.kind];
			*k = (*k + 1.0).min(400.0);
			*mean += (s / p.estimate - *mean) / *k;
			if s > most {
				most = s;
				mask = p.mask;
			}
		}
		if self.fussy && most > 0.0 {
			for i in 0..hand.len() {
				let m = mask ^ 1 << i;
				let count = m.count_ones() as usize;
				if count > 5 || count < self.min_cards {
					continue;
				}
				if let Some(luck) = &luck {
					self.work.rng.clone_from(luck);
				}
				let s = self.score(hand, m);
				if s > most {
					most = s;
					mask = m;
				}
			}
		}
		self.plays = plays;
		(most, class)
	}
}

/// What a score depends on beside its cards and what the state holds, as the
/// round goes on: the last hand (Acrobat, Dusk), the discards left (Mystic
/// Summit, Banner) and the hands played (Loyalty Card).
#[derive(Debug, Clone)]
struct Times {
	/// The hands and discards left at which each of them is first met.
	met: Vec<(usize, usize)>,
	/// Which of them it is with so many hands and discards left.
	of: Vec<usize>,
	discards: usize,
}

impl Times {
	fn new(g: &Game, hands: usize, discards: usize) -> Times {
		let heart = g.blind.active(BlindKind::FinalHeart);
		let owns = |j| !heart && g.areas.owns_joker(j);
		let last = owns(Joker::Acrobat) || owns(Joker::Dusk);
		let (none, each) = (owns(Joker::MysticSummit), owns(Joker::Banner));
		let pays = |h: usize| {
			g.areas.jokers.iter().any(|c| {
				let played = g.run.hands_played + num::float(hands - h) - c.core.hands_played_at_create;
				!heart && c.kind == Kind::Joker(Joker::LoyaltyCard) && (4.0 - played).rem_euclid(6.0) == 5.0
			})
		};
		let (mut keys, mut met, mut of) = (Vec::new(), Vec::new(), Vec::new());
		for h in 0..=hands {
			let h = h.max(1);
			for d in 0..=discards {
				let key = (last && h == 1, if each { d } else { usize::from(none && d > 0) }, pays(h));
				let at = keys.iter().position(|&k| k == key).unwrap_or_else(|| {
					keys.push(key);
					met.push((h, d));
					keys.len() - 1
				});
				of.push(at);
			}
		}
		Times { met, of, discards }
	}

	fn at(&self, hands: usize, discards: usize) -> usize {
		self.of[hands * (self.discards + 1) + discards]
	}

	/// Scores with each of them (against The Crimson Heart: with each joker
	/// off in turn). Card Sharp pays for a second hand of a kind:
	/// what the table deals comes after a hand was played, mostly one of the
	/// kinds that can be played again.
	fn scorers(&self, g: &Game, hands: usize) -> Vec<Scorer> {
		let sharp = g.areas.owns_joker(Joker::CardSharp);
		if g.blind.active(BlindKind::FinalHeart) && g.areas.jokers.len() > 1 {
			let n = g.areas.jokers.len();
			return (0..n)
				.map(|off| {
					let mut g = g.clone();
					for i in 0..n {
						flow::set_debuff_joker(&mut g, i, i == off);
					}
					Scorer::new(&g)
				})
				.collect();
		}
		self.met
			.iter()
			.map(|&(h, d)| {
				let mut g = g.clone();
				g.round.hands_left = num::float(h);
				g.round.discards_left = num::float(d);
				g.run.hands_played += num::float(hands - h);
				if sharp {
					for t in [HandType::HighCard, HandType::Pair] {
						let level = &mut g.hands[t];
						level.played_this_round = level.played_this_round.max(1.0);
					}
				}
				Scorer::new(&g)
			})
			.collect()
	}
}

/// The value of every (hands left, discards left, chips needed, class of the
/// hand in view) of one blind: the chance that the blind is beaten, and
/// `bonus` for every hand left over then. Moves are chosen by it; the chance
/// itself is kept beside it.
#[derive(Debug, Clone)]
pub struct BlindTable {
	hands: usize,
	discards: usize,
	bins: usize,
	/// The chips of one bin of what is needed.
	step: f64,
	bonus: f64,
	/// The chips that may be missing after the last hand (Mr. Bones).
	spared: f64,
	times: Times,
	/// The least score of each score bin but the first, for each of the times.
	edges: Vec<Vec<f64>>,
	/// (value, chance).
	values: Vec<[f32; 2]>,
	/// What the blind is worth before a hand is seen: the mean over the dealt
	/// hands with all hands, discards and chips to go.
	start: Worth,
}

/// A value and the chance in it.
type Worth = [f64; 2];

/// What it is worth to be saved by Mr. Bones, who goes then.
const SPARED: Worth = [0.95, 1.0];

impl BlindTable {
	fn at(&self, hands: usize, discards: usize, bin: usize) -> usize {
		((hands * (self.discards + 1) + discards) * (self.bins + 1) + bin) * CLASSES
	}

	fn class(&self, time: usize, best: f64, potential: usize) -> usize {
		self.edges[time].partition_point(|&e| e <= best) * POTENTIALS + potential
	}

	fn beaten(&self, hands_left: usize) -> Worth {
		[1.0 + self.bonus * num::float(hands_left), 1.0]
	}

	/// The value of a hand in view whose best play scores `best`, with `hands`
	/// hands, `discards` discards and `need` chips to go.
	fn value(&self, hands: usize, discards: usize, need: f64, best: f64, potential: usize) -> Worth {
		let (h, d) = (hands.min(self.hands), discards.min(self.discards));
		self.known(hands, d, need, best, self.class(self.times.at(h, d), best, potential))
	}

	/// The same, of a hand whose class is known.
	#[inline]
	fn known(&self, hands: usize, discards: usize, need: f64, best: f64, class: usize) -> Worth {
		if need <= 0.0 {
			return self.beaten(hands);
		}
		if hands == 0 {
			return if need <= self.spared { SPARED } else { [0.0; 2] };
		}
		if best >= need {
			return self.beaten(hands - 1);
		}
		let bin = num::trunc((need / self.step).ceil()).clamp(1, self.bins);
		self.values[self.at(hands.min(self.hands), discards, bin) + class].map(f64::from)
	}
}

/// A play or a discard of a dealt hand.
struct Tried {
	mask: u32,
	/// What it scores, for each of the times.
	score: Vec<f64>,
	/// For each of the times: the score of the best play and the class (at
	/// first what the hand could still become) of the hand after every draw.
	next: Vec<Vec<(f64, usize)>>,
}

/// One dealt hand of the table: for each of the times the score of its best
/// play and its class, and the moves worth a look.
struct Deal {
	best: Vec<(f64, usize)>,
	plays: Vec<Tried>,
	discards: Vec<Tried>,
}

fn sort_hand(hand: &mut [PlayingCard]) {
	hand.sort_unstable_by_key(|c| std::cmp::Reverse(if c.is_stone() { 0 } else { c.rank.id() }));
}

/// The cards that can still be drawn, in an order that tells nothing.
fn drawable(mut cards: Vec<PlayingCard>) -> Vec<PlayingCard> {
	for c in &mut cards {
		c.core.face_down = false;
		c.forced = Forced::No;
	}
	cards.sort_by_key(|c| (canon_key(c), c.core.id));
	cards
}

/// How many cards are drawn onto `kept` cards of a hand of `size`.
fn n_drawn(kept: usize, size: usize, serpent: bool, deck: usize) -> usize {
	if serpent { 3 } else { size.saturating_sub(kept) }.min(deck)
}

/// Keeps the moves of `all` that are among the best few for some chips needed.
fn worth_a_look(all: Vec<Tried>, need: f64, each: usize) -> Vec<Tried> {
	let mut keep = vec![false; all.len()];
	for time in 0..all.first().map_or(0, |t| t.next.len()) {
		for part in [0.08, 0.16, 0.27, 0.4, 0.6, 0.8, 1.0] {
			let goal = part * need;
			let mut rank: Vec<(f64, usize)> = all
				.iter()
				.enumerate()
				.map(|(i, t)| {
					let (sc, next) = (t.score[time], &t.next[time]);
					let k = num::float(next.len().max(1));
					let clear = num::float(next.iter().filter(|(b, _)| sc + b >= goal).count()) / k;
					let mean = next.iter().map(|(b, _)| (b / goal).min(1.0)).sum::<f64>() / k;
					(clear + 0.5 * mean + 0.5 * (sc / goal).min(1.0), i)
				})
				.collect();
			rank.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
			for &(_, i) in rank.iter().take(each) {
				keep[i] = true;
			}
		}
	}
	all.into_iter().zip(keep).filter_map(|(m, k)| k.then_some(m)).collect()
}

/// How a table is made.
#[derive(Debug, Clone, Copy)]
pub struct PlanSize {
	/// Hands dealt.
	pub deals: usize,
	/// Draws after each move of a dealt hand that is worth a look (a quarter
	/// of them, after every move, say which are).
	pub draws: usize,
	/// Bins of the chips needed.
	pub bins: usize,
	/// The worth of a hand left over when the blind is beaten, in chances to beat it.
	pub bonus: f64,
	/// What the table says is too low where discards are left, by a class of
	/// hands and not by the cards: with d of them (3 at most) a chance's logit
	/// x is x + d (lift.0 + lift.1 x).
	pub lift: (f64, f64),
}

/// The table of the blind `g` is in; `None` outside a round, or while
/// something that scores is face down.
#[must_use]
pub fn blind_table(g: &Game, size: PlanSize, seed: u64) -> Option<BlindTable> {
	table_of(g, size, seed, false)
}

/// The chance to beat the blind that `g` has just entered, before its hand is
/// seen: that hand counts as cards still to be drawn.
#[must_use]
pub fn blind_start(g: &Game, size: PlanSize, seed: u64) -> Option<f64> {
	table_of(g, size, seed, true).map(|t| t.start[1])
}

/// A number that two games share where `blind_start` says the same of their
/// blinds: made of the cards, of what is asked, and of what some hands score.
#[must_use]
pub fn blind_key(g: &Game) -> Option<u64> {
	if g.flow.phase != Phase::Round {
		return None;
	}
	let pillar = g.blind.active(BlindKind::Pillar);
	let mut pool = g.areas.deck.clone();
	pool.extend(g.areas.hand.cards.iter().copied());
	let pool = drawable(pool);
	let (hands, discards) = (num::trunc(g.round.hands_left).min(12), num::trunc(g.round.discards_left).min(8));
	let limit = num::trunc(g.areas.hand.limit.limit).clamp(1, MAX_HAND - 3).min(pool.len());
	let mut key = DefaultHasher::new();
	for c in &pool {
		(canon_key(c).face, c.core.debuff, pillar && c.played_this_ante).hash(&mut key);
	}
	(g.blind.chips - g.round.chips).to_bits().hash(&mut key);
	(g.blind.kind, g.blind.disabled, hands, discards, limit, g.areas.has_joker(Joker::MrBones)).hash(&mut key);
	let times = Times::new(g, hands, discards);
	let mut order: Vec<usize> = (0..pool.len()).collect();
	let mut rng = Fast::new(7, 7);
	for mut s in times.scorers(g, hands.max(1)) {
		for _ in 0..8 {
			for i in 0..limit {
				let j = i + rng.below(order.len() - i);
				order.swap(i, j);
			}
			let mut hand: Vec<PlayingCard> = order[..limit].iter().map(|&i| pool[i]).collect();
			sort_hand(&mut hand);
			s.best(&hand).0.to_bits().hash(&mut key);
		}
	}
	Some(key.finish())
}

fn table_of(g: &Game, size: PlanSize, seed: u64, whole: bool) -> Option<BlindTable> {
	if g.flow.phase != Phase::Round || hidden_scoring_state(&g.areas) || g.blind.active(BlindKind::FinalLeaf) {
		return None;
	}
	// What these allow depends on what is played from now on.
	if g.round.hands_left > 1.0 && g.blind.active(BlindKind::Mouth) && g.blind.only_hand.is_none()
		|| g.round.hands_left > 2.0 && g.blind.active(BlindKind::Eye)
	{
		return None;
	}
	let need = g.blind.chips - g.round.chips;
	let (hands, discards) = (num::trunc(g.round.hands_left).min(12), num::trunc(g.round.discards_left).min(8));
	let limit = num::trunc(g.areas.hand.limit.limit).clamp(1, MAX_HAND - 3);
	if need <= 0.0 || hands == 0 {
		return None;
	}
	let mut pool = g.areas.deck.clone();
	if whole || pool.len() < limit + 5 {
		pool.extend(g.areas.hand.cards.iter().copied());
	}
	if pool.len() < limit + 5 {
		pool.extend(g.areas.discard.iter().copied());
	}
	let pool = drawable(pool);
	let limit = limit.min(pool.len());
	let (hook, serpent) = (g.blind.active(BlindKind::Hook), g.blind.active(BlindKind::Serpent));
	let times = Times::new(g, hands, discards);
	let scorers = times.scorers(g, hands);
	// Against The Crimson Heart: how many jokers take turns at being off.
	let off = if g.blind.active(BlindKind::FinalHeart) { scorers.len() } else { 1 };
	let min_cards = scorers[0].min_cards;
	let mut order: Vec<usize> = (0..pool.len()).collect();
	let first = (size.draws / 4).max(4).min(size.draws);
	// Every deal's hand, and the cards each draw would give, the same for every move.
	let dealt: Vec<(Vec<PlayingCard>, Vec<Vec<PlayingCard>>, Fast)> = (0..size.deals)
		.map(|k| {
			let mut rng = Fast::new(seed, k as u64);
			for i in 0..limit {
				let j = i + rng.below(order.len() - i);
				order.swap(i, j);
			}
			let mut hand: Vec<PlayingCard> = order[..limit].iter().map(|&i| pool[i]).collect();
			sort_hand(&mut hand);
			let rest = &mut order[limit..];
			let most = rest.len().min(7);
			let drawn = (0..size.draws)
				.map(|_| {
					for i in 0..most {
						let j = i + rng.below(rest.len() - i);
						rest.swap(i, j);
					}
					rest[..most].iter().map(|&i| pool[i]).collect()
				})
				.collect();
			(hand, drawn, rng)
		})
		.collect();
	let deal = |k: usize, scorers: &mut Vec<Scorer>| {
		let (hand, drawn, mut rng) = (&dealt[k].0, &dealt[k].1, dealt[k].2.clone());
		let mut next_hand: Vec<PlayingCard> = Vec::with_capacity(MAX_HAND);
		let now = if off > 1 { k % off..k % off + 1 } else { 0..scorers.len() };
		let best: Vec<(f64, usize)> = scorers[now.clone()].iter_mut().map(|s| s.best(hand)).collect();
		// What comes after the cards `mask` are gone, with some of the draws.
		let mut look = |scorers: &mut [Scorer], t: &mut Tried, draws: std::ops::Range<usize>, lose: bool, play: bool| {
			for q in draws {
				let then = if off > 1 && play { (k + 1 + q % (off - 1)) % off } else { now.start };
				let then = if off > 1 { then..then + 1 } else { now.clone() };
				next_hand.clear();
				next_hand.extend(hand.iter().enumerate().filter(|(i, _)| t.mask >> i & 1 == 0).map(|(_, c)| *c));
				if lose {
					for _ in 0..2 {
						if !next_hand.is_empty() {
							next_hand.swap_remove(rng.below(next_hand.len()));
						}
					}
				}
				let n = n_drawn(next_hand.len(), limit, serpent, drawn[q].len());
				next_hand.extend_from_slice(&drawn[q][..n]);
				sort_hand(&mut next_hand);
				for (s, next) in scorers[then].iter_mut().zip(&mut t.next) {
					next.push(s.best(&next_hand));
				}
			}
		};
		let none = best.len();
		let (mut plays, mut throws) = (Vec::new(), Vec::new());
		for mask in 1u32..1 << hand.len() {
			let count = mask.count_ones() as usize;
			if count > 5 {
				continue;
			}
			let mut thrown = Tried { mask, score: vec![0.0; none], next: vec![Vec::with_capacity(size.draws); none] };
			look(scorers, &mut thrown, 0..first, false, false);
			if hands > 1 {
				// (Fewer than five cards can be played against The Psychic, for nothing but the cards drawn after them.)
				let score =
					scorers[now.clone()].iter_mut().map(|s| if count < min_cards { 0.0 } else { s.score(hand, mask) }).collect();
				let mut play = Tried { mask, score, next: Vec::new() };
				if hook || off > 1 {
					play.next = vec![Vec::with_capacity(size.draws); none];
					look(scorers, &mut play, 0..first, hook, true);
				} else {
					play.next.clone_from(&thrown.next);
				}
				plays.push(play);
			}
			if discards > 0 {
				throws.push(thrown);
			}
		}
		let (mut plays, mut throws) = (worth_a_look(plays, need, 5), worth_a_look(throws, need, 5));
		for t in &mut plays {
			look(scorers, t, first..size.draws, hook, true);
		}
		for t in &mut throws {
			match plays.iter().find(|p| p.mask == t.mask && !hook && off == 1) {
				Some(p) => t.next.clone_from(&p.next),
				None => look(scorers, t, first..size.draws, false, false),
			}
		}
		Deal { best, plays, discards: throws }
	};
	let mut deals: Vec<Deal> = (0..size.deals.div_ceil(SHARED))
		.into_par_iter()
		.flat_map_iter(|c| {
			let mut scorers = times.scorers(g, hands);
			(c * SHARED..((c + 1) * SHARED).min(size.deals)).map(|k| deal(k, &mut scorers)).collect::<Vec<Deal>>()
		})
		.collect();
	let edges = (0..times.met.len())
		.map(|time| {
			let mut scores: Vec<f64> = deals.iter().map(|d| d.best[time].0).collect();
			scores.sort_unstable_by(f64::total_cmp);
			(1..SCORE_BINS).map(|i| scores[(i * scores.len() / SCORE_BINS).min(scores.len() - 1)]).collect()
		})
		.collect();
	let mut t = BlindTable {
		hands,
		discards,
		bins: size.bins,
		step: need / num::float(size.bins),
		bonus: size.bonus,
		spared: if g.areas.has_joker(Joker::MrBones) { 0.75 * g.blind.chips } else { 0.0 },
		times,
		edges,
		values: Vec::new(),
		start: [0.0; 2],
	};
	for deal in &mut deals {
		for (time, b) in deal.best.iter_mut().enumerate() {
			b.1 = t.class(time, b.0, b.1);
		}
		for tried in deal.plays.iter_mut().chain(&mut deal.discards) {
			for (time, next) in tried.next.iter_mut().enumerate() {
				for b in next {
					b.1 = t.class(time, b.0, b.1);
				}
			}
		}
	}
	t.values = vec![[0.0; 2]; t.at(hands, discards, size.bins) + CLASSES];
	for h in 1..=hands {
		for d in 0..=discards {
			let bins: Vec<(Vec<[f32; 2]>, Worth)> =
				(1..=size.bins).into_par_iter().map(|bin| fit(&t, &deals, h, d, t.step * num::float(bin))).collect();
			for (i, (values, mean)) in bins.into_iter().enumerate() {
				let at = t.at(h, d, i + 1);
				t.values[at..at + CLASSES].copy_from_slice(&values);
				t.start = mean;
			}
		}
	}
	if size.lift != (0.0, 0.0) {
		for h in 1..=hands {
			for d in 1..=discards {
				let k = num::float(d.min(3));
				let from = t.at(h, d, 1);
				let to = t.at(h, d, size.bins) + CLASSES;
				for v in &mut t.values[from..to] {
					let p = f64::from(v[1]).clamp(1e-6, 1.0 - 1e-6);
					let x = (p / (1.0 - p)).ln();
					let q = 1.0 / (1.0 + (-(x + k * (size.lift.0 + size.lift.1 * x))).exp());
					v[0] += num::feat(q - p);
					v[1] = num::feat(q);
				}
			}
		}
	}
	Some(t)
}

/// What the table alone says of the hand in view: (value, chance).
#[must_use]
pub fn table_worth(g: &Game, t: &BlindTable) -> Option<[f64; 2]> {
	if g.flow.phase != Phase::Round || hidden_scoring_state(&g.areas) || g.areas.hand.cards.len() > MAX_HAND {
		return None;
	}
	let mut hand = g.areas.hand.cards.clone();
	sort_hand(&mut hand);
	let (best, potential) = Scorer::new(g).best(&hand);
	let need = g.blind.chips - g.round.chips;
	Some(t.value(num::trunc(g.round.hands_left), num::trunc(g.round.discards_left), need, best, potential))
}

/// The best of some moves by each half of their draws, and what the other half
/// says of it.
#[derive(Default)]
struct Halves {
	first: Option<(f64, Worth)>,
	second: Option<(f64, Worth)>,
}

impl Halves {
	fn look(&mut self, next: &[(f64, usize)], value: impl Fn(f64, usize) -> Worth) {
		let half = next.len().div_ceil(2);
		let mean = |part: &[(f64, usize)]| {
			let mut sum = [0.0; 2];
			for &(b, p) in part {
				let v = value(b, p);
				sum[0] += v[0];
				sum[1] += v[1];
			}
			sum.map(|x| x / num::float(part.len().max(1)))
		};
		let a = mean(&next[..half]);
		let b = if half < next.len() { mean(&next[half..]) } else { a };
		if self.first.is_none_or(|x| a[0] > x.0) {
			self.first = Some((a[0], b));
		}
		if self.second.is_none_or(|x| b[0] > x.0) {
			self.second = Some((b[0], a));
		}
	}

	fn value(&self) -> Worth {
		match (self.first, self.second) {
			(Some((_, x)), Some((_, y))) => [0.5 * (x[0] + y[0]), 0.5 * (x[1] + y[1])],
			_ => [0.0; 2],
		}
	}
}

/// The values of `h` hands, `d` discards and `need` chips by the class of the hand, and their mean over the dealt hands.
fn fit(t: &BlindTable, deals: &[Deal], h: usize, d: usize, need: f64) -> (Vec<[f32; 2]>, Worth) {
	// (the sums of value and chance, the number of hands)
	let mut full = vec![[0.0f64; 3]; CLASSES];
	let mut rough = vec![[0.0f64; 3]; SCORE_BINS * 3];
	let mut all = [0.0f64; 3];
	let now = t.times.at(h, d);
	for deal in deals {
		let (best, c) = deal.best[now];
		let v = if best >= need {
			t.beaten(h - 1)
		} else {
			// The best move by one half of its draws is worth what the other half
			// says, both ways: the best of many noisy means would be too good.
			let mut pick = Halves::default();
			if h > 1 {
				let then = t.times.at(h - 1, d);
				for play in &deal.plays {
					let left = need - play.score[now];
					pick.look(&play.next[then], |b, c| t.known(h - 1, d, left, b, c));
				}
			} else if need - best <= t.spared {
				pick.first = Some((SPARED[0], SPARED));
				pick.second = pick.first;
			}
			if d > 0 {
				let then = t.times.at(h, d - 1);
				for throw in &deal.discards {
					pick.look(&throw.next[then], |b, c| t.known(h, d - 1, need, b, c));
				}
			}
			pick.value()
		};
		let r = c / POTENTIALS * 3 + c % 3;
		for cell in [&mut full[c], &mut rough[r], &mut all] {
			cell[0] += v[0];
			cell[1] += v[1];
			cell[2] += 1.0;
		}
	}
	let mean = [all[0] / all[2].max(1.0), all[1] / all[2].max(1.0)];
	let of = |c: usize, k: usize| {
		let (f, r) = (&full[c], &rough[c / POTENTIALS * 3 + c % 3]);
		let prior = (r[k] + 2.0 * mean[k]) / (r[2] + 2.0);
		num::feat((f[k] + 3.0 * prior) / (f[2] + 3.0))
	};
	((0..CLASSES).map(|c| [of(c, 0), of(c, 1)]).collect(), mean)
}

/// A play or a discard and what it is worth.
#[derive(Debug, Clone, Copy)]
pub struct PlannedMove {
	pub play: bool,
	pub mask: CardMask,
	/// The places of its cards in the hand, a play's in the order to play them in.
	pub cards: [usize; 5],
	pub count: usize,
	/// The mean over `worlds` draws of the table's value of what comes after.
	pub value: f64,
	/// The same of the chance that the blind is beaten.
	pub chance: f64,
	pub worlds: u32,
}

/// A state after a move, and what could be drawn there.
struct After {
	game: Game,
	kept: Vec<PlayingCard>,
	pool: Vec<PlayingCard>,
	drawn: usize,
}

struct Trial {
	mv: PlannedMove,
	/// Never dropped.
	kept: bool,
	sum: Worth,
	/// The share of the luck that ends the blind at once, and what it is worth.
	ended: f64,
	end: Worth,
	after: Vec<After>,
}

/// Every legal play and discard of `g` with its worth by `t`, best first.
/// `stages`: how many moves are still looked at, and with how many draws in
/// all, one stage after the other (the first number of the first stage is not
/// used: every move is looked at). The moves `also` (whether it is a play, its
/// cards) stay to the end.
#[must_use]
pub fn planned_moves(
	g: &Game, t: &BlindTable, stages: &[(usize, usize)], also: &[(bool, CardMask)], seed: u64,
) -> Vec<PlannedMove> {
	let n = g.areas.hand.cards.len();
	if g.flow.phase != Phase::Round || hidden_scoring_state(&g.areas) || n > MAX_HAND {
		return Vec::new();
	}
	let held: Vec<u32> = g.areas.hand.cards.iter().map(|c| c.core.id).collect();
	let mut scratch = Scratch::default();
	let mut scorer = Scorer::new(g);
	// (Cards that must be played come first in any order.)
	let ordered = scorer.ordered && !g.areas.hand.cards.iter().any(|c| c.forced.is_locked());
	let mut luck: Vec<PseudoRandom> = Vec::new();
	let mut trials: Vec<Trial> = Vec::new();
	for play in [true, false] {
		for bits in 1u32..1 << n {
			if bits.count_ones() > 5 {
				continue;
			}
			let mask = CardMask::from_bits(bits);
			let action = if play { Action::Play(mask) } else { Action::Discard(mask) };
			if g.check(action).is_err() {
				continue;
			}
			let (mut cards, mut count) = ([0usize; 5], 0);
			for i in mask.indices() {
				cards[count] = i;
				count += 1;
			}
			if play && ordered && count > 1 {
				let hand = &g.areas.hand.cards;
				let (other, _) = scorer.order(hand, bits);
				if other != cards {
					let luck = scorer.work.rng.clone();
					let mine = scorer.score_as(hand, &cards[..count]);
					scorer.work.rng.clone_from(&luck);
					if scorer.score_as(hand, &other[..count]) > mine {
						cards = other;
					}
				}
			}
			let mut trial = Trial {
				mv: PlannedMove { play, mask, cards, count, value: 0.0, chance: 0.0, worlds: 0 },
				kept: also.contains(&(play, mask)),
				sum: [0.0; 2],
				ended: 0.0,
				end: [0.0; 2],
				after: Vec::new(),
			};
			let (mut variants, mut w) = (1, 0);
			while w < variants {
				if luck.len() <= w {
					luck.push(PseudoRandom::new_untraced(&format!("OURS~plan~{seed}~{w}")));
				}
				let copy = scratch.copy(g, &luck[w]);
				let mut action = action;
				if play && cards[..count].windows(2).any(|w| w[0] > w[1]) {
					// The hand's cards are moved as the environment moves them.
					let place = |copy: &Game, i: usize| copy.areas.hand.cards.iter().position(|c| c.core.id == held[i]).unwrap_or(0);
					for pair in cards[..count].windows(2) {
						let (p, q) = (place(copy, pair[1]), place(copy, pair[0]));
						if p < q {
							let c = copy.areas.hand.cards.remove(p);
							copy.areas.hand.cards.insert(q, c);
						}
					}
					action = Action::Play(cards[..count].iter().map(|&i| place(copy, i)).collect());
				}
				let before = copy.rng.draws();
				if copy.step(action).is_err() {
					break;
				}
				if w == 0 && copy.rng.draws() != before {
					variants = 8;
				}
				w += 1;
				match copy.flow.phase {
					Phase::GameOver => trial.ended += 1.0,
					Phase::Round => {
						let (kept, new): (Vec<PlayingCard>, Vec<PlayingCard>) =
							copy.areas.hand.cards.iter().partition(|c| held.contains(&c.core.id));
						let mut pool = copy.areas.deck.clone();
						pool.extend(new.iter().copied());
						trial.after.push(After {
							drawn: new.len(),
							kept: drawable(kept),
							pool: drawable(pool),
							game: copy.clone(),
						});
					}
					_ => {
						let bones = |g: &Game| g.areas.count_joker(Joker::MrBones);
						let v = if bones(copy) < bones(g) {
							SPARED
						} else {
							t.beaten(num::trunc(g.round.hands_left).saturating_sub(1))
						};
						trial.ended += 1.0;
						trial.end[0] += v[0];
						trial.end[1] += v[1];
					}
				}
			}
			if w > 0 {
				trial.end = trial.end.map(|x| x / trial.ended.max(1.0));
				trial.ended /= num::float(w);
				trials.push(trial);
			}
		}
	}
	for (stage, &(keep, worlds)) in stages.iter().enumerate() {
		if stage > 0 {
			trials.sort_by(|a, b| b.mv.value.total_cmp(&a.mv.value));
		}
		let todo: Vec<&mut Trial> =
			trials.iter_mut().enumerate().filter(|(at, trial)| stage == 0 || *at < keep || trial.kept).map(|x| x.1).collect();
		let side = (todo.len() / 16).clamp(1, 16);
		let look = |trial: &mut Trial, scorer: &mut Scorer, order: &mut Vec<usize>, hand: &mut Vec<PlayingCard>| {
			let from = num::index(trial.mv.worlds);
			let variants = trial.after.len();
			for (v, a) in trial.after.iter().enumerate() {
				scorer.set(&a.game);
				let need = a.game.blind.chips - a.game.round.chips;
				let (h, d) = (num::trunc(a.game.round.hands_left), num::trunc(a.game.round.discards_left));
				for q in (from..worlds).filter(|q| q % variants == v) {
					let mut rng = Fast::new(seed ^ 0x5bd1_e995, q as u64);
					order.clear();
					order.extend(0..a.pool.len());
					let k = a.drawn.min(order.len()).min(MAX_HAND.saturating_sub(a.kept.len()));
					hand.clear();
					hand.extend_from_slice(&a.kept);
					for i in 0..k {
						let j = i + rng.below(order.len() - i);
						order.swap(i, j);
						hand.push(a.pool[order[i]]);
					}
					sort_hand(hand);
					let (best, potential) = scorer.best(hand);
					let x = t.value(h, d, need, best, potential);
					trial.sum[0] += x[0];
					trial.sum[1] += x[1];
				}
			}
			trial.mv.worlds = num::index32(worlds);
			let of = |k: usize| trial.ended * trial.end[k] + (1.0 - trial.ended) * trial.sum[k] / num::float(worlds.max(1));
			(trial.mv.value, trial.mv.chance) = (of(0), of(1));
		};
		todo.into_par_iter().chunks(side).for_each(|part| {
			let (mut scorer, mut order, mut hand) = (Scorer::new(g), Vec::new(), Vec::with_capacity(MAX_HAND));
			for trial in part {
				look(trial, &mut scorer, &mut order, &mut hand);
			}
		});
	}
	let mut out: Vec<PlannedMove> = trials.into_iter().map(|t| t.mv).collect();
	// The moves looked at longest come first: the others were dropped for being worse.
	out.sort_by(|a, b| b.worlds.cmp(&a.worlds).then(b.value.total_cmp(&a.value)));
	out
}

/// The best score of the hand in view as the plan sees it (a check against the
/// game's own preview of every play).
#[must_use]
pub fn plan_best(g: &Game) -> Option<f64> {
	if g.flow.phase != Phase::Round || hidden_scoring_state(&g.areas) || g.areas.hand.cards.len() > MAX_HAND {
		return None;
	}
	let mut hand = g.areas.hand.cards.clone();
	sort_hand(&mut hand);
	Some(Scorer::new(g).best(&hand).0)
}
