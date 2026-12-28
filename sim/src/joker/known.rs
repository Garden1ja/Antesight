//! OURS (Balatro model docs/03 section 62): what a careful player still
//! knows of the jokers the Amber Acorn turned over and shuffled.
//!
//! - Whoever holds one joker with the mouse while the blind is set sees where
//!   it goes ([`HELD`]). The held one is picked by rule, before
//!   the shuffle ([`to_hold`]).
//! - When a hand scores, every joker shows what it does, face down or not. A
//!   joker that did what no other face-down one did is known from then on,
//!   and so is the last one left.
//!
//! A known joker lies face up in the simulator: that changes what is seen
//! and nothing that the game computes.

use super::{OrderRole, order_role};
use crate::actions::Action;
use crate::card::{Card, Kind};
use crate::data::{BlindKind, Edition, Joker};
use crate::game::Game;

/// `Setup::know_jokers` from which on one is held while the blind is set; from
/// 1 on they are known by what they do when a hand scores.
const HELD: u8 = 2;

/// What the jokers showed while a hand scored: the joker's id and what it did.
pub(crate) type Shown = Vec<(u32, String)>;

/// The id of the joker to hold: the strongest multiplier of the joker pass,
/// else a copy joker, else the first.
fn to_hold(jokers: &[Card]) -> Option<u32> {
	let worth = |c: &Card| {
		let Kind::Joker(j) = c.kind else { return 0.0 };
		if c.core.debuff {
			return 0.0;
		}
		let role: OrderRole = order_role(j);
		if c.ability.x_mult > 1.0 {
			10.0 + c.ability.x_mult
		} else if role.multiplies_the_hand() {
			10.0
		} else if matches!(j, Joker::Blueprint | Joker::Brainstorm) {
			5.0
		} else {
			1.0
		}
	};
	let mut best: Option<(f64, u32)> = None;
	for c in jokers {
		let w = worth(c);
		if best.is_none_or(|(b, _)| w > b) {
			best = Some((w, c.core.id));
		}
	}
	best.map(|(_, id)| id)
}

/// Runs `a` with `run` and turns up the jokers the player then knows.
pub(crate) fn watched(g: &mut Game, a: Action, run: impl FnOnce(&mut Game, Action)) {
	let held = (a == Action::SelectBlind && g.setup.know_jokers >= HELD)
		.then(|| to_hold(&g.areas.jokers))
		.flatten();
	let hidden = g.areas.jokers.iter().any(|c| c.core.face_down);
	g.shown = (matches!(a, Action::Play(_)) && hidden).then(Vec::new);
	run(g, a);
	let shown = g.shown.take();
	if !g.blind.active(BlindKind::FinalAcorn) {
		return;
	}
	let jokers = &mut g.areas.jokers;
	if let Some(shown) = shown {
		let did = |c: &Card| {
			let mut all: String = shown
				.iter()
				.filter(|(id, _)| *id == c.core.id)
				.map(|(_, what)| what.as_str())
				.collect();
			if !c.core.debuff && !matches!(c.core.edition, None | Some(Edition::Negative)) {
				all += &format!("{:?}", c.core.edition);
			}
			all
		};
		let down: Vec<(u32, String)> = jokers
			.iter()
			.filter(|c| c.core.face_down)
			.map(|c| (c.core.id, did(c)))
			.collect();
		for c in jokers.iter_mut().filter(|c| c.core.face_down) {
			let own = down.iter().find(|(id, _)| *id == c.core.id);
			let alike = down
				.iter()
				.filter(|(_, what)| own.is_some_and(|(_, w)| w == what));
			if alike.count() == 1 {
				c.core.face_down = false;
			}
		}
	}
	for c in jokers.iter_mut() {
		if held == Some(c.core.id) {
			c.core.face_down = false;
		}
	}
	if jokers.iter().filter(|c| c.core.face_down).count() == 1 {
		for c in jokers.iter_mut() {
			c.core.face_down = false;
		}
	}
}
