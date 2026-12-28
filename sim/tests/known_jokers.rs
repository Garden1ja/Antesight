//! OURS (Balatro model docs/03 section 62): what a careful player still knows
//! of the jokers under the Amber Acorn.

use sim::data::BlindKind;
use sim::game::BlindSlot;
use sim::inject::Inject;
use sim::{Action, Back, CardMask, Game, Joker, Stake};

/// A run whose next blind is the Amber Acorn, with `jokers` owned.
fn before_the_acorn(seed: &str, know: u8, jokers: &[Joker]) -> Game {
	let mut g = Game::new_run(seed, Back::Blue, Stake::White);
	for &j in jokers {
		g.inject(Inject::joker(j));
	}
	g.setup.know_jokers = know;
	g.blind_select.on_deck = Some(BlindSlot::Boss);
	g.blind_select.boss = BlindKind::FinalAcorn;
	g
}

/// Sets the blind, which no hand here beats (that would turn every joker up).
fn enter(g: &mut Game) {
	g.step(Action::SelectBlind).unwrap();
	g.blind.chips = 1e9;
}

fn known(g: &Game) -> Vec<Joker> {
	let up = |c: &&sim::Card| !c.core.face_down;
	let mut all: Vec<Joker> = g.areas.jokers.iter().filter(up).filter_map(|c| c.joker()).collect();
	all.sort_by_key(|&j| j as usize);
	all
}

const FOUR: [Joker; 4] = [Joker::Joker, Joker::Cavendish, Joker::Banner, Joker::EvenSteven];

#[test]
fn nothing_is_known_without_the_option() {
	let mut g = before_the_acorn("KNOWN1", 0, &FOUR);
	enter(&mut g);
	assert_eq!(known(&g), []);
	g.step(Action::Play(CardMask::from_bits(1))).unwrap();
	assert_eq!(known(&g), []);
}

#[test]
fn a_held_joker_stays_known_through_the_shuffle() {
	let mut g = before_the_acorn("KNOWN2", 2, &FOUR);
	enter(&mut g);
	assert_eq!(known(&g), [Joker::Cavendish]);
	let mut g = before_the_acorn("KNOWN2", 1, &FOUR);
	enter(&mut g);
	assert_eq!(known(&g), []);
}

#[test]
fn a_hand_tells_the_jokers_apart_that_do_different_things() {
	let mut g = before_the_acorn("KNOWN3", 1, &FOUR);
	enter(&mut g);
	g.step(Action::Play(CardMask::from_bits(1))).unwrap();
	assert_eq!(known(&g).len(), 4);
}

#[test]
fn two_jokers_that_do_the_same_stay_unknown() {
	let two = [Joker::Joker, Joker::Cavendish, Joker::Joker];
	let mut g = before_the_acorn("KNOWN4", 1, &two);
	enter(&mut g);
	g.step(Action::Play(CardMask::from_bits(1))).unwrap();
	assert_eq!(known(&g), [Joker::Cavendish]);
	// Seen again, still two that nobody can tell apart.
	g.step(Action::Play(CardMask::from_bits(1))).unwrap();
	assert_eq!(known(&g), [Joker::Cavendish]);
}

#[test]
fn what_is_known_changes_nothing_the_game_computes() {
	let play = |know| {
		let mut g = before_the_acorn("KNOWN5", know, &FOUR);
		enter(&mut g);
		for _ in 0..3 {
			g.step(Action::Play(CardMask::from_bits(0b11))).unwrap();
		}
		let order: Vec<u32> = g.areas.jokers.iter().map(|c| c.core.id).collect();
		(g.round.chips, g.run.dollars, order, g.areas.hand.cards.len())
	};
	assert_eq!(play(0), play(1));
	assert_eq!(play(0), play(2));
}
