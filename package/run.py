"""Antesight's own program: python\\python.exe run.py install | replay | fresh | agent | check. The .bat files start it, and the
mod in this folder does (agent), when the player chooses advice or auto-play in a run."""
import ctypes
import os
import re
import shutil
import sys
import time
import winreg
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = "2379780"   # Balatro on Steam
MODS = Path(os.environ["APPDATA"]) / "Balatro" / "Mods"
LOGS = Path(os.environ.get("AZ_LOGS") or ROOT / "logs")   # (another copy of the game can have its own)
CHINESE = os.environ.get("ANTESIGHT_LANG", "zh" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 4 else "en") == "zh"


def t(zh, en):
    return zh if CHINESE else en


def game_dir():
    """Where Steam has the game, or None."""
    if own := os.environ.get("BALATRO_GAME_DIR"):
        return Path(own)
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            steam = Path(winreg.QueryValueEx(k, "SteamPath")[0])
    except OSError:
        return None
    libraries = [steam]
    listed = steam / "steamapps" / "libraryfolders.vdf"
    if listed.exists():
        libraries += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', listed.read_text("utf-8", "replace"))]
    for lib in libraries:
        d = lib / "steamapps" / "common" / "Balatro"
        if (d / "Balatro.exe").exists():
            return d
    return None


def network_options():
    """The levels: without a search (its own network), at key moments, everywhere (the options in everywhere.txt); and the one of deep.txt, if it is there."""
    nets = ROOT / "models"; more = nets / "deep.txt"
    return [*(["--deep", str(more)] if more.exists() else []), str(nets / "s1" / "ckpts" / "ckpt_final.pt"), "--head", str(nets / "win_head_s1.pt"), "--solo", str(nets / "w11v_14" / "ckpts" / "ckpt_final.pt"),
            "--best", str(nets / "everywhere.txt"), "--rich", "160", "--use", "1", "--more", "SELECT_BLIND,SKIP_BLIND,REROLL,OPEN", "--int8", "1",
            "--stages", "8:60 8:20 16:1", "--know", "1", "--richer", "1", "--guard", "odds", "--log", str(LOGS)]


def fail(text):
    print("\n" + text)
    return 1


def check():
    """What is missing, as text; "" if nothing."""
    game = game_dir()
    if game is None:
        return t("没有找到 Steam 版 Balatro。请先在这台电脑的 Steam 里装好并启动过一次。\n"
                 "如果装在别处，先设环境变量 BALATRO_GAME_DIR 为 Balatro.exe 所在的文件夹。",
                 "The Steam version of Balatro was not found. Install it and start it once.\n"
                 "If it is somewhere else, set the environment variable BALATRO_GAME_DIR to the folder of Balatro.exe.")
    if not (game / "winmm.dll").exists() and not (game / "version.dll").exists():
        return t(f"缺少 Lovely（mod 加载器）。从 https://github.com/ethangreen-dev/lovely-injector/releases 下载 Windows 版，\n把里面的 dll 放进 {game}",
                 f"Lovely (the mod loader) is missing. Download it for Windows from https://github.com/ethangreen-dev/lovely-injector/releases\nand put its dll into {game}")
    if not any((d / "version.lua").exists() and (d / "lovely").is_dir() and not (d / ".lovelyignore").exists() for d in MODS.glob("*")):
        return t(f"缺少 Steamodded。从 https://github.com/Steamodded/smods 下载，解压后整个文件夹放进 {MODS}",
                 f"Steamodded is missing. Download it from https://github.com/Steamodded/smods and put its whole folder into {MODS}")
    return ""


def install():
    """Puts this folder into the game's Mods folder, if it is not there, and tries the networks."""
    if missing := check():
        return fail(missing)
    here = MODS / "Antesight"
    if ROOT.parent.resolve() != MODS.resolve():
        print(t(f"正在复制到 {here} ……", f"Copying to {here} ..."), flush=True)
        new = MODS / "Antesight.new"
        shutil.rmtree(new, ignore_errors=True)
        shutil.copytree(ROOT, new, ignore=shutil.ignore_patterns("__pycache__", "logs"))
        if here.exists():
            shutil.rmtree(here)
        new.rename(here)
    if (MODS / "AnteZero").is_dir():
        (MODS / "AnteZero" / ".lovelyignore").touch()   # (the mod this one is built on: only one of the two can run)
    print(t("正在试一下网络，约半分钟……", "Trying the networks, half a minute..."), flush=True)
    from antezero_agent import bot

    bot.main([*network_options(), "--try"])
    moved = ROOT.parent.resolve() != MODS.resolve()
    print(t("\n装好了。打开游戏，进入一局后按 Esc，就能选“完整建议”“局外建议”“自动打牌”和搜索档位。",
            "\nInstalled. Start the game and, in a run, press Esc to choose \"Full advice\", \"Outside blinds\" or \"Auto-play\", and the search.")
          + (t("\n现在这个文件夹可以删掉了。", "\nThis folder can be deleted now.") if moved else ""))
    return 0


def agent(args):
    """What the mod starts."""
    from antezero_agent import bot

    bot.main([*network_options(), "--search", "none", *args])
    return 0


def ask(text, default, kind=int):
    said = input(t(f"{text}（直接回车 = {default}）：", f"{text} (Enter = {default}): ")).strip()
    try:
        return kind(said) if said else default
    except ValueError:
        return default


def keep_awake():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)   # the system and the screen, while this runs


def watch(options):
    if missing := check():
        return fail(missing)
    keep_awake()
    from antezero_agent import bot

    print(t("\n游戏未打开时会自动打开；停在主菜单时开始。关闭本窗口或关闭游戏即停止。\n",
            "\nThe game is opened if it is closed; it begins at the main menu. To stop, close this window or the game.\n"), flush=True)
    bot.main([*options, "--once", "--game", os.environ.get("AZ_GAME", f"steam://rungameid/{APP}"), "--log", str(LOGS),
              "--port", os.environ.get("AZB_PORT", "12346")])
    return 0


def replay(args):
    from antezero_agent.playlist import recorded

    lists = sorted((ROOT / "games").glob("*.json.gz"))
    if not lists:
        return fail(t("games 文件夹里没有录好的对局。", "There are no recorded runs in the folder games."))
    path = Path(os.environ["AZ_GAMES"]) if os.environ.get("AZ_GAMES") else lists[0]
    n = len(recorded(path))
    first, last, speed = (args + [None] * 3)[:3] if args else (None, None, None)
    print(t(f"{path.name}：{n} 局，按种子重放。", f"{path.name}: {n} runs, played again from their seeds."))
    first = int(first) if first else ask(t("从第几局开始", "First run"), 1)
    last = int(last) if last else ask(t("到第几局结束", "Last run"), n)
    speed = float(speed) if speed else ask(t("倍速（在游戏自己的速度设置之上，0.5 到 16）", "Speed (times the game's own, 0.5 to 16)"), 2.0, float)
    return watch(["--replay", str(path), "--first", str(first), "--last", str(last), "--speed", str(speed)])


def fresh(args):
    n = int(args[0]) if args else ask(t("连续打几局新的（蓝色牌组，金注）", "How many new runs (Blue Deck, Gold Stake)"), 10)
    speed = float(args[1]) if len(args) > 1 else ask(t("倍速", "Speed"), 2.0, float)
    more = (ROOT / "models" / "deep.txt").exists()
    said = (t("搜索：1 不搜索（最快）  2 关键时搜索  3 全程搜索（一步约 1–4 秒）  4 深度搜索（一步 20 秒到数分钟）", "Search: 1 none (fastest)  2 key moments  3 everywhere (about 1–4 seconds a step)  4 deep (20 seconds to several minutes a step)")
            if more else t("搜索：1 不搜索（最快）  2 关键时搜索  3 全程搜索（最强，最慢）", "Search: 1 none (fastest)  2 key moments  3 everywhere (strongest, slowest)"))
    search = args[2] if len(args) > 2 else {1: "none", 2: "key", 3: "best", 4: "deep" if more else "best"}.get(ask(said, 1), "none")
    return watch([*network_options(), "--search", search, "--fresh", str(n), "--speed", str(speed)])


def main():
    what, args = (sys.argv[1] if len(sys.argv) > 1 else "check"), sys.argv[2:]
    if what == "install":
        return install()
    if what in ("replay", "record"):
        return replay(args)
    if what == "fresh":
        return fresh(args)
    if what == "agent":
        return agent(args)
    missing = check()
    print(missing or t(f"都齐了。游戏在 {game_dir()}", f"Nothing is missing. The game is in {game_dir()}"))
    return bool(missing)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    code = 1
    try:
        code = main()
    except KeyboardInterrupt:
        pass
    except SystemExit as e:
        print(e.code if isinstance(e.code, str) else "")
    except Exception:   # noqa: BLE001 - shown, and kept
        import traceback

        LOGS.mkdir(exist_ok=True)
        (LOGS / f"error_{time.strftime('%Y%m%d-%H%M%S')}.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
    sys.exit(code)
