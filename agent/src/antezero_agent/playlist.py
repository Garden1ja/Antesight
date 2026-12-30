"""OURS (Balatro model, docs/12): runs one after another in the real game, to be watched or filmed.

    python -m antezero_agent.bot --replay GAMES.json.gz            recorded runs, played again from their seeds
    python -m antezero_agent.bot CKPT --fresh 100 [bot's options]  new runs on seeds drawn as the game draws them

The game must be open at the main menu, with the mod installed. The mod deals every run (az_show), names it on the strip
at the top (its number, the runs won in a row, the seed) and leaves the player's profile and saved run alone. The game's
own speed is the player's to choose, and the bot's too (Mods > Antesight > Config) unless `--speed` says.

A recorded run is a list of the simulator's action codes; no network is asked. The simulator plays it along, and before
every action the game must be where the simulator is, or the run is given up and the next one starts: what is on screen
is the recorded run or none. Moves of cards that change nothing are left out as ever (antezero_agent.arrange).

Every run's start and end, by the clock, are written to `show_*.jsonl` in --log, to find the runs in the film. If the
game closes, the playlist waits and goes on with the run it was at once the game is open again (`--game` opens it, given
what starts it, such as steam://rungameid/2379780); `--first` starts later in the list."""

from __future__ import annotations

import gzip
import json
import os
import secrets
import time
from collections import deque
from pathlib import Path

import antezero_sim as az

from .arrange import but_order, moved, places

SEED = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"   # as the game's own seeds
# What may differ between the game and the simulator that plays the run from its seed, with the run the same: the random
# streams Steamodded has of its own, and the numbers of the cards (display copies of vouchers take some).
OWN_WAYS = ("rng.", "used_jokers", "sort_id")


# Where the card lies that an action is about, by the name of the mod's action.
AREAS = {"use": "consumables", "sell_consumable": "consumables", "sell_joker": "jokers", "buy": "shop_jokers",
         "buy_and_use": "shop_jokers", "redeem": "shop_vouchers", "open": "shop_booster", "pick": "pack"}


def look() -> float:
    """For about how many seconds every choice stands marked before it is made (az_show); 0: no marks."""
    return float(os.environ.get("AZ_LOOK") or 0)


class Diverged(Exception):
    """The game is not where the recorded run is."""


def recorded(path) -> list[dict]:
    """The runs of a file: a JSON list of {seed, back, stake, codes, won}, gzipped or not."""
    raw = Path(path).read_bytes()
    runs = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    for r in runs:
        if not (isinstance(r.get("seed"), str) and isinstance(r.get("codes"), list) and r["codes"]):
            raise SystemExit(f"{path} does not hold recorded runs (seed, back, stake, codes)")
    return runs


def fresh(n: int, back: str, stake: int) -> list[dict]:
    return [{"seed": "".join(secrets.choice(SEED) for _ in range(8)), "back": back, "stake": stake} for _ in range(n)]


def differences(mine: dict, game: dict) -> list[tuple]:
    """Where the canonical state `game` is not the simulator's own, `mine`, but for OWN_WAYS and what nothing looks
    at and the moves that are left out change (arrange.outcome): the order of the discard pile, and by how much a blind is
    beaten."""
    from antezero_bridge import canon

    over = mine.get("state") == game.get("state") == "ROUND_EVAL"
    piles = ("discard", *(["deck"] if over else []))
    (mine, cards), (game, others) = (but_order({k: v for k, v in s.items() if not k.endswith(".id")}, piles) for s in (mine, game))
    out = [d for d in canon.diff(mine, game) if not (d[0].startswith(OWN_WAYS) or over and d[0] == "chips")]
    return out + ([("the cards of " + " and ".join(piles), len(cards), len(others))] if cards != others else [])


def rounded(path: str, mine: str, game: str) -> bool:
    """Whether this difference is only a chip for every hand of the round."""
    try:
        return path == "chips" and abs(float(mine) - float(game)) <= 8
    except ValueError:
        return False


class Recorded:
    """In a Pilot's place in bot.play_run: the recorded actions, as long as the game is where the simulator is."""

    guarded = searched = workers = None
    search = "none"
    idle = ""
    cfg = {"max_steps": 1 << 30}
    # The mod has a recorded run go by the original's rules (core.lua, AZB.faithful), also where Steamodded has its own: which
    # cards The Pillar takes for played, how a legendary joker is rolled. So the simulator goes by them as well. How a x Mult
    # rounds stays Steamodded's: a hand may score a chip more or less.
    original = True

    def __init__(self, seed: str, back: str, stake: int, codes: list[str]):
        self.codes, self.back, self.stake = deque(codes), back, int(stake)
        self.sim = az.Game(seed, back, int(stake))
        self.sent = 0

    def set_search(self, _search) -> bool:
        return False

    def load(self, state: str, _steamodded: bool, _reordered: bool) -> list[str]:
        """The recorded actions up to the next that is not a move of cards. `state`: the game with the cards as the run
        has them."""
        game = az.Game("SHOW", self.back, self.stake)
        game.load_state(state)
        if wrong := [d for d in differences(self.sim.canonical(), game.canonical()) if not rounded(*d)]:
            raise Diverged(f"after {self.sent} actions the game is not where the recorded run is: "
                           + "; ".join(f"{p}: {a} | {b}" for p, a, b in wrong[:6]))
        plan = []
        while self.codes:
            plan.append(self.codes.popleft())
            if not plan[-1].startswith("move_"):
                break
        if not plan or plan[-1].startswith("move_"):
            raise Diverged(f"the recorded run ends after {self.sent} actions, and the game's does not")
        for code in plan:
            self.sim.step(code)
        self.sent += len(plan)
        return plan

    def ahead(self, game, rest: list[str], orders) -> dict | None:
        """The next action that is not a move of cards, its cards by number, for the mod to mark while the one before it is
        still being carried out. `game`: the state it meets (a simulator that has played that one); `rest`: what is left of
        the plan; `orders`: the jokers and the hand as the run has them once the plan is done (arrange.Arrangement)."""
        from antezero_bridge.actions import parse_action

        if not look():
            return None
        jokers, hand = places(game) if rest or orders is None else orders
        for code in rest or self.codes:
            a = parse_action(code)
            if a.op == "move_joker":
                jokers = moved(jokers, *a.args)
            elif a.op == "move_hand":
                hand = moved(hand, *a.args)
            else:
                break
        else:
            return None
        h, state = a.harness(), game.canonical()
        out = {"type": h["type"]}
        if area := AREAS.get(h["type"]):
            i = h["index"] - 1
            out["card"] = jokers[i] if area == "jokers" else int(float(state[f"{area}.{i}.id"]))
        if h.get("cards"):
            out["cards"] = [hand[i - 1] for i in h["cards"]]
        return out


def said(zh: str, en: str) -> str:
    """The words for the player of the package's scripts (package/run.py sets the language)."""
    return zh if os.environ.get("ANTESIGHT_LANG") == "zh" else en


def seek(client) -> bool:
    """Finds the port at which the game listens: the usual one, or one of the next nine if another program had taken that one
    (mod/src/server.lua does the same). Returns whether the game answers. With AZB_PORT set there is only that one."""
    import httpx
    from antezero_bridge.client import ProtocolError, RPCError

    first = seek.first.setdefault(id(client), client.port)
    for port in [client.port, *(p for p in range(first, first + (1 if os.environ.get("AZB_PORT") else 10)) if p != client.port)]:
        was, client.port = client.port, port
        try:
            client.az_info(timeout=5.0)
            return True
        except (httpx.HTTPError, ProtocolError, RPCError, ValueError):   # (nobody there, or another program)
            client.port = was
    return False


seek.first = {}


def begin(client, item: dict, number: int, total: int, streak: int, speed: float = 0.0, wait: float = 3600.0, search: str = "") -> dict:
    """Has the mod deal the run; returns the bot's turn at it. Waits while the player is not in the main menu. `search`: what the game's
    menu says from now on (it can be changed there, and what it says counts)."""
    told, until = None, time.monotonic() + wait
    before = (client.az_bot().get("run") or {}).get("id")   # the run on screen, which stays there while the screen wipes
    while True:
        r = client.call("az_show", {"seed": item["seed"], "back": item["back"], "stake": int(item["stake"]), "number": number,
                                    "streak": streak, "replay": "codes" in item, **({} if os.environ.get("AZ_NO_TOTAL") else {"total": total}),
                                    **({"speed": speed} if speed else {}), **({"look": look()} if look() else {}),
                                    **({"search": search} if search else {})})
        if r.get("started"):
            break
        if r.get("why") != told:
            told = r.get("why")
            print(f"{said('等待：', 'waiting: ')}{said({'not in the main menu': '请回到主菜单', 'busy': '游戏正忙'}.get(told, told), told)}", flush=True)
        if time.monotonic() > until:
            raise SystemExit("the game did not start the run")
        time.sleep(1.0)
    until = time.monotonic() + 60
    while time.monotonic() < until:
        s = client.az_bot()
        if s["active"] and s["run"]["id"] != before and s["run"]["seed"] == item["seed"] and s["run"].get("show") == number:
            return s["run"]
        time.sleep(0.1)
    raise RuntimeError("the run did not come up")


def closed(client, secs: float = 6.0) -> bool:
    """Whether the game's program has ended: for `secs` seconds every call is refused or cut off (as it is while the program is
    ending). One that hangs or shows an error takes the call and says nothing."""
    import httpx

    until = time.monotonic() + secs
    while True:
        try:
            client.az_bot()
            return False
        except httpx.ConnectTimeout:
            pass
        except (httpx.TimeoutException, httpx.HTTPStatusError):
            return False
        except httpx.HTTPError:
            pass
        if time.monotonic() > until:
            return True
        time.sleep(0.5)


def show(items: list[dict], client, env, pilot, play_run, log, folder=None, first: int = 1, last: int = 0,
         linger: float = 6.0, speed: float = 0.0, start=None, search: str = "", reopen: bool = True) -> list[dict]:
    """Plays `items` (recorded or fresh) from number `first` to `last` (0: all). `pilot()`: the network's, for fresh runs; `play_run`:
    bot.play_run; `log(run)`: the run's RunLog; `start()` opens the game when it does not answer; `search`: the one that
    the fresh runs begin with; `reopen`: open it again too when it is closed later on, else the list ends then. Returns one
    record per run."""
    import httpx

    book = None
    if folder is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        book = open(Path(folder) / f"show_{time.strftime('%Y%m%d-%H%M%S')}.jsonl", "a", encoding="utf-8")
    done, streak = [], 0
    seek(client)
    for item in items[:first - 1]:   # as recorded
        streak = streak + 1 if item.get("won", True) else 0
    n, last, met = first, last or len(items), False   # met: the game has been there
    while n <= last:
        item, run, lines = items[n - 1], None, None
        started = time.time()
        try:
            run = begin(client, item, n, len(items), streak, speed, search=search)
            search, met = "", True   # (the search once: from here on it is as the player leaves it)
            started = time.time()
            print(f"[{n}/{len(items)}] {item['seed']}  won in a row: {streak}", flush=True)
            lines = log(run)
            who = Recorded(item["seed"], item["back"], item["stake"], item["codes"]) if "codes" in item else pilot()
            end = play_run(client, env, run, who, lines)
        except Diverged as e:
            end = f"stopped: {e}"
        except httpx.HTTPError:
            if met and not reopen and closed(client):
                print(said("游戏关闭了，到此为止。", "the game was closed: the playlist ends"), flush=True)
                break
            print(said(f"连不上游戏，正在等它（端口 {client.port} 起的 10 个都会试）。游戏开着却一直连不上时，请看模组 Antesight 是否已启用。",
                       "the game does not answer: waiting for it"), flush=True)
            opened, quiet = None, time.monotonic()
            while True:
                if start and time.monotonic() - quiet > 10 and (opened is None or time.monotonic() - opened > 240):
                    print(said("正在打开游戏", "opening the game"), flush=True)
                    opened = time.monotonic()
                    start()
                time.sleep(3.0)
                if seek(client):
                    break
            continue   # the same run again
        finally:
            if lines is not None:
                lines.close()
        rec = {"number": n, "seed": item["seed"], "streak": streak, "start": round(started, 2), "end": round(time.time(), 2),
               "result": end, "won": bool(end and end.startswith("won"))}
        done.append(rec)
        print(f"[{n}/{len(items)}] {item['seed']}  {end}  ({(rec['end'] - started) / 60:.1f} min)", flush=True)
        if book:
            book.write(json.dumps(rec, ensure_ascii=False) + "\n")
            book.flush()
        if end is None:   # the player took the run back or left it
            print(said("对局已交还给玩家，到此为止。", "the player has the game: the playlist ends"), flush=True)
            break
        if end.startswith("stopped"):
            client.az_bot(run=run["id"], stop=end.split(":")[0] + ": the next run starts" if n < last else "stopped")
        time.sleep(linger)
        streak = streak + 1 if (item.get("won", True) if "codes" in item else rec["won"]) else 0
        n += 1
    if book:
        book.close()
    bad = [r["number"] for r in done if r["result"] and r["result"].startswith("stopped")]
    print(f"{len(done)} runs, {sum(r['won'] for r in done)} won" + (f"; not finished: {bad}" if bad else ""), flush=True)
    return done
