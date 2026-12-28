//! OURS (Balatro model, docs/03 section 39): the scores of many plays of one
//! state, the same as [`preview_play`](super::preview_play)'s, without
//! copying the whole game and running the play's animation for each.

use crate::card::{CardMask, Forced};
use crate::event::EventQueue;
use crate::game::{Game, Scratch, State};
use crate::rng::PseudoRandom;
use crate::{flow, round};

/// What a play scores and whether that drew randomness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scored {
	pub(crate) score: f64,
	pub(crate) chance: bool,
}

/// Scores the plays of one state, each in one of the chance scenarios `alts`.
pub(crate) struct PlayScorer<'game> {
	game: &'game Game,
	alts: &'game [PseudoRandom],
	/// `None` if something more than moving the played cards can happen
	/// between the play and its scoring: then each play runs in `scratch`.
	ready: Option<Ready>,
	scratch: Scratch,
}

/// The game as `evaluate_play` finds it, but for the played cards.
struct Ready {
	/// As left by everything that happens before the scoring, with the played
	/// cards still in the hand. Never scored in.
	base: Game,
	/// What the plays are scored in, put back to `base` for each.
	work: Game,
	/// Which of `alts` the work's randomness is a copy of.
	alt: Option<usize>,
}

impl Ready {
	/// `None` for a state whose plays are not all alike up to the scoring:
	/// events are pending, cards are face down, or the blind acts when the
	/// hand is played (The Hook's discards, The Tooth's dollars).
	fn new(g: &Game) -> Option<Ready> {
		if g.flow.state != State::SelectingHand
			|| !g.events.is_empty()
			|| !g.areas.play.is_empty()
			|| g.areas.hand.cards.iter().any(|c| c.core.face_down)
		{
			return None;
		}
		let mut base = g.clone();
		// `do_play` and its events up to `EvaluatePlay`.
		base.blind.triggered = false;
		for c in base.areas.playing_cards_mut() {
			c.forced = Forced::No;
		}
		base.flow.hand_text_cleared = false;
		if round::press_play(&base.areas.jokers, &mut base.blind, &mut base.events) {
			return None;
		}
		base.flow.state = State::HandPlayed;
		base.flow.state_complete = true;
		base.flow.scored = false;
		flow::ease_hands_played(&mut base.round, -1.0);
		for c in &mut base.areas.hand.cards {
			c.times_played += 1;
			if !base.setup.steamodded {
				c.played_this_ante = true;
			}
		}
		// What `evaluate_play` starts with. It reads the cards wherever they
		// are, so it is the same for every play.
		base.update_derived();
		base.events = EventQueue::muted();
		Some(Ready {
			work: base.clone(),
			base,
			alt: None,
		})
	}

	/// Puts `work` back to `base` with the cards `mask` played: everything the
	/// scoring can change. The cards left in the hand were not played.
	fn set_up(&mut self, g: &Game, mask: CardMask) {
		let Ready { base, work, .. } = self;
		let (from, to) = (&base.areas, &mut work.areas);
		to.hand.cards.clear();
		to.play.clear();
		for (i, (left, played)) in g.areas.hand.cards.iter().zip(&from.hand.cards).enumerate() {
			if mask.contains(i) {
				to.play.push(*played);
			} else {
				let mut c = *left;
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
	}

	/// Whether the parts [`Ready::set_up`] does not put back are untouched.
	fn rest_is_untouched(&self) -> bool {
		let Ready { base, work, .. } = self;
		let (a, b) = (&base.areas, &work.areas);
		a.deck == b.deck
			&& a.discard == b.discard
			&& a.hand.limit == b.hand.limit
			&& a.hand.order == b.hand.order
			&& a.limits == b.limits
			&& a.shop_jokers == b.shop_jokers
			&& a.shop_vouchers == b.shop_vouchers
			&& a.shop_boosters == b.shop_boosters
			&& a.pack_cards == b.pack_cards
			&& a.consumed == b.consumed
			&& base.setup == work.setup
			&& base.blind_select == work.blind_select
			&& base.shop == work.shop
			&& base.pack == work.pack
			&& base.tags == work.tags
			&& work.events.is_empty()
	}
}

impl<'game> PlayScorer<'game> {
	pub(crate) fn new(game: &'game Game, alts: &'game [PseudoRandom]) -> PlayScorer<'game> {
		PlayScorer {
			game,
			alts,
			ready: Ready::new(game),
			scratch: Scratch::default(),
		}
	}

	/// What playing `mask` now scores in scenario `alt`. `None` if the play is
	/// not legal.
	pub(crate) fn score(&mut self, mask: CardMask, alt: usize) -> Option<Scored> {
		let rng = &self.alts[alt];
		let Some(ready) = &mut self.ready else {
			let copy = self.scratch.copy(self.game, rng);
			let before = copy.rng.draws();
			let score = copy.preview_play(mask).ok()?;
			return Some(Scored {
				score,
				chance: copy.rng.draws() != before,
			});
		};
		self.game.check(super::Action::Play(mask)).ok()?;
		ready.set_up(self.game, mask);
		let work = &mut ready.work;
		if ready.alt != Some(alt) || work.rng.draws() != rng.draws() {
			work.rng.clone_from(rng);
			ready.alt = Some(alt);
		}
		round::evaluate_derived(work);
		let scored = Scored {
			score: work.run.last_hand_score,
			chance: work.rng.draws() != rng.draws(),
		};
		debug_assert!(
			ready.rest_is_untouched(),
			"scoring a hand changed something that is not put back"
		);
		Some(scored)
	}
}

#[cfg(test)]
mod tests {
	use std::collections::BTreeSet;

	use super::*;
	use crate::actions::Action;
	use crate::card::Kind;
	use crate::data::{
		ALL_BACKS, ALL_JOKERS, ALL_PLANETS, ALL_VOUCHERS, BlindKind, Edition, Enhancement, HandType, Rank, Seal,
		Suit,
	};
	use crate::game::{Phase, Stake};
	use crate::inject::{Consumable, Inject};
	use crate::joker::{CardArea, ScoringCtx, unasked_answer};
	use crate::num;
	use crate::rng::Xorshift;

	const EDITIONS: [Option<Edition>; 6] = [
		None,
		None,
		Some(Edition::Foil),
		Some(Edition::Holo),
		Some(Edition::Polychrome),
		Some(Edition::Negative),
	];
	const ENHANCEMENTS: [Enhancement; 9] = [
		Enhancement::Base,
		Enhancement::Bonus,
		Enhancement::Mult,
		Enhancement::Wild,
		Enhancement::Glass,
		Enhancement::Steel,
		Enhancement::Stone,
		Enhancement::Gold,
		Enhancement::Lucky,
	];

	struct Dice(Xorshift);

	impl Dice {
		fn below(&mut self, n: usize) -> usize {
			num::pick(self.0.next_u64() >> 7, n)
		}

		fn of<T: Copy>(&mut self, from: &[T]) -> T {
			from[self.below(from.len())]
		}
	}

	/// New jokers and a few odd cards, whatever the game held before.
	fn shake(g: &mut Game, d: &mut Dice, next_joker: &mut usize) {
		g.areas.jokers.clear();
		for _ in 0..1 + d.below(7) {
			// Every joker comes up, not only the ones drawn.
			let joker = if d.below(2) == 0 {
				*next_joker += 1;
				ALL_JOKERS[*next_joker % ALL_JOKERS.len()]
			} else {
				d.of(&ALL_JOKERS)
			};
			g.inject(Inject::Joker {
				joker,
				edition: d.of(&EDITIONS),
				eternal: false,
			});
		}
		if g.areas.consumables.len() < 2 && d.below(2) == 0 {
			let card = Consumable::Planet(d.of(&ALL_PLANETS));
			g.inject(Inject::Consumable { card, edition: None });
		}
		for i in 0..g.areas.hand.cards.len() {
			if d.below(3) == 0 {
				let c = &mut g.areas.hand.cards[i];
				c.enhancement = d.of(&ENHANCEMENTS);
				c.core.edition = d.of(&EDITIONS[..5]);
				c.seal = d.of(&[None, Some(Seal::Red), Some(Seal::Gold), Some(Seal::Blue)]);
			}
		}
		g.update_derived();
	}

	/// The jokers that scoring does not ask have no answer and change nothing.
	fn check_unasked(g: &Game, mask: CardMask, alt: &PseudoRandom) {
		let Some(mut ready) = Ready::new(g) else {
			return;
		};
		ready.set_up(g, mask);
		let work = &mut ready.work;
		work.rng.clone_from(alt);
		let sc = round::scoring_hand(&work.areas, &mut work.history, &mut work.hands);
		let n_play = work.areas.play.len();
		let mut ctxs = vec![
			ScoringCtx::DebuffedHand,
			ScoringCtx::Before,
			ScoringCtx::After,
			ScoringCtx::Main,
			ScoringCtx::OtherJoker { other: None },
		];
		ctxs.extend((0..work.areas.jokers.len()).map(|i| ScoringCtx::OtherJoker { other: Some(i) }));
		for other in 0..n_play {
			ctxs.push(ScoringCtx::DestroyingCard {
				play_idx: other,
				full_len: n_play,
			});
		}
		for (area, n) in [
			(CardArea::Play, n_play),
			(CardArea::Hand, work.areas.hand.cards.len()),
		] {
			for other in 0..n {
				ctxs.push(ScoringCtx::Individual { area, other });
				for effects in [false, true] {
					ctxs.push(ScoringCtx::Repetition {
						area,
						other,
						effects,
					});
				}
			}
		}
		let (areas, run, hands) = (work.areas.clone(), work.run, work.hands);
		for ctx in ctxs {
			for ji in 0..work.areas.jokers.len() {
				let kind = work.areas.jokers[ji].kind;
				let answer = unasked_answer(work, ji, ctx, &sc);
				assert!(answer.is_none(), "{kind:?} answers {ctx:?}");
			}
		}
		assert!(work.areas == areas && work.run == run && work.hands == hands);
		assert_eq!(work.rng.draws(), alt.draws());
	}

	/// Each play of many odd states scores what it does in a copy that runs
	/// the play up to its scoring, bit for bit, in any order of scenarios.
	#[test]
	fn scores_like_preview_play() {
		let mut d = Dice(Xorshift::new(20_261_220));
		let alts: Vec<_> = (0..3)
			.map(|k| PseudoRandom::new_untraced(&format!("TEST{k}")))
			.collect();
		let mut next_joker = 0;
		let (mut states, mut slow, mut plays, mut chances) = (0, 0, 0usize, 0usize);
		let (mut jokers, mut blinds) = (BTreeSet::new(), BTreeSet::new());
		let mut acts = Vec::new();
		let mut scratch = Scratch::default();
		for seed in 0..150 {
			let back = d.of(&ALL_BACKS[..15]);
			let mut g = Game::new_run(&format!("SCORER{seed}"), back, Stake::Gold);
			g.setup.steamodded = seed % 2 == 0;
			if seed % 3 == 0 {
				g.blind_select.boss = d.of(&[
					BlindKind::FinalAcorn,
					BlindKind::FinalLeaf,
					BlindKind::FinalVessel,
					BlindKind::FinalHeart,
					BlindKind::FinalBell,
				]);
			}
			for h in HandType::ALL {
				g.hands.level_up(h, 60.0);
			}
			for _ in 0..4 {
				g.inject(Inject::Voucher(d.of(&ALL_VOUCHERS)));
			}
			for _ in 0..6 {
				g.inject(Inject::Card {
					suit: d.of(&Suit::ALL),
					rank: d.of(&Rank::ALL),
					enhancement: d.of(&ENHANCEMENTS),
					edition: d.of(&EDITIONS[..5]),
					seal: None,
				});
			}
			for _ in 0..140 {
				if g.is_terminal() {
					break;
				}
				if g.flow.phase == Phase::Round {
					if d.below(3) == 0 {
						shake(&mut g, &mut d, &mut next_joker);
					}
					states += 1;
					for c in &g.areas.jokers {
						if let Kind::Joker(j) = c.kind {
							jokers.insert(j.index());
						}
					}
					blinds.insert(format!("{:?}", g.blind.kind));
					let mut scorer = PlayScorer::new(&g, &alts);
					slow += usize::from(scorer.ready.is_none());
					let n = g.areas.hand.cards.len().min(12);
					for _ in 0..60 {
						let bits = num::index32(d.below(1 << n));
						if bits == 0 || bits.count_ones() > 6 {
							continue;
						}
						let (mask, alt) = (CardMask::from_bits(bits), d.below(alts.len()));
						let copy = scratch.copy(&g, &alts[alt]);
						let before = copy.rng.draws();
						let want = copy.preview_play(mask).ok().map(|score| (
							score.to_bits(),
							copy.rng.draws() != before,
						));
						let got = scorer.score(mask, alt).map(|s| (s.score.to_bits(), s.chance));
						assert_eq!(
							got,
							want,
							"seed {seed}, blind {:?}, play {bits:b}, jokers {:?}",
							g.blind.kind,
							g.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>()
						);
						if plays % 16 == 0 && want.is_some() {
							check_unasked(&g, mask, &alts[alt]);
						}
						plays += 1;
						chances += usize::from(want.is_some_and(|w| w.1));
					}
				}
				g.legal_actions(&mut acts);
				let a = match g.flow.phase {
					Phase::Shop if d.below(3) > 0 => Action::EndShop,
					Phase::BlindSelect => Action::SelectBlind,
					_ => d.of(&acts),
				};
				g.step(a).expect("a legal action steps");
			}
		}
		println!(
			"{states} states ({slow} run in full), {plays} plays ({chances} with chance), {} jokers, {} blinds: {blinds:?}",
			jokers.len(),
			blinds.len()
		);
		assert_eq!(jokers.len(), ALL_JOKERS.len());
		assert!(slow * 4 < states && chances > 1000 && blinds.len() == 30);
	}
}
