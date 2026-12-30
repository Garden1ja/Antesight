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
    return [*(["--deep", str(more)] if more.exists() else []), str(nets / "s1" / "ckpts" / "ckpt_final.pt"), "--head", str(nets / "win_head_s1.pt"),
            "--solo", str(nets / "w17r0" / "ckpts" / "ckpt_final.pt"),
            "--cb-r1", str(nets / "adv_a2" / "ckpt_final.pt"), str(nets / "w17r0" / "cb-r1_a2.fit.npz"),
            "--best", str(nets / "everywhere.txt"), "--rich", "160", "--use", "1", "--more", "SELECT_BLIND,SKIP_BLIND,REROLL,OPEN", "--int8", "1",
            "--stages", "8:60 8:20 16:1", "--know", "1", "--richer", "1", "--guard", "odds", "--log", str(LOGS)]


def fail(text):
    print("\n" + text)
    return 1


def steamodded(d):
    return (d / "version.lua").exists() and (d / "lovely").is_dir() and not (d / ".lovelyignore").exists()


def check():
    """What is missing, as text; "" if nothing."""
    game = game_dir()
    if game is None:
        return t("没有找到 Steam 版 Balatro。请先在这台电脑的 Steam 里装好并启动过一次。\n"
                 "如果装在别处，先设环境变量 BALATRO_GAME_DIR 为 Balatro.exe 所在的文件夹。",
                 "The Steam version of Balatro was not found. Install it and start it once.\n"
                 "If it is somewhere else, set the environment variable BALATRO_GAME_DIR to the folder of Balatro.exe.")
    if not (game / "winmm.dll").exists() and not (game / "version.dll").exists():
        return t("缺少 Lovely（模组加载器）。从 https://github.com/ethangreen-dev/lovely-injector/releases\n"
                 f"下载 lovely-x86_64-pc-windows-msvc.zip，把里面的 winmm.dll 放进 {game}\n如果放进去以后又不见了，看一下杀毒软件的隔离区。",
                 "Lovely (the mod loader) is missing. Download lovely-x86_64-pc-windows-msvc.zip from\n"
                 f"https://github.com/ethangreen-dev/lovely-injector/releases and put the winmm.dll in it into {game}\n"
                 "If the file disappears again, look into the quarantine of your antivirus program.")
    MODS.mkdir(parents=True, exist_ok=True)
    if not any(steamodded(d) for d in MODS.glob("*")):
        if deeper := next((d for d in MODS.glob("*/*") if steamodded(d)), None):
            return t(f"Steamodded 多套了一层文件夹。请把 {deeper}\n整个移到 {MODS} 里，再运行一次。",
                     f"Steamodded lies one folder too deep. Move the folder {deeper}\ninto {MODS} and run this again.")
        return t("缺少 Steamodded。从 https://github.com/Steamodded/smods/releases 下载最新版的 Source code (zip) 并解压，\n"
                 f"把直接含有 version.lua 的那个文件夹放进 {MODS}",
                 "Steamodded is missing. Download \"Source code (zip)\" of the latest release from https://github.com/Steamodded/smods/releases,\n"
                 f"unzip it and put the folder that directly contains version.lua into {MODS}")
    return ""


def blocked(e):
    """In plain words, if the program could not load one of its own files: usually a security program holds it back."""
    if not isinstance(e, ImportError) and not (isinstance(e, OSError) and getattr(e, "winerror", None) in (126, 225, 577, 1260, 4551)):
        return ""
    name = getattr(e, "name", None) or getattr(e, "filename", None) or ""
    return t(f"有一个程序文件加载不了{f'（{name}）' if name else ''}，多半是被安全软件拦下或删掉了。\n"
             "请看一下：杀毒软件的隔离区；Windows 11 的“设置 → 隐私和安全性 → Windows 安全中心 → 应用和浏览器控制 → 智能应用控制”是否开着\n"
             "（开着时它会拦下没有签名的程序，不能单独放行；要不要关掉请自己决定）。文件不见了就重新解压安装包。",
             f"A file of the program could not be loaded{f' ({name})' if name else ''}: a security program has probably blocked or removed it.\n"
             "Look into the quarantine of your antivirus program, and whether Smart App Control is on (Windows 11: Settings > Privacy & security >\n"
             "Windows Security > App & browser control). It blocks unsigned programs and has no exceptions; whether to turn it off is up to you.\n"
             "If a file is gone, unzip the package again.")


def running(program):
    """Whether this .exe file is running (Windows then lets nobody write to it)."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype, k.CloseHandle.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    h = k.CreateFileW(str(program), 0x40000000, 7, None, 3, 0, None)   # (GENERIC_WRITE, shared with all, OPEN_EXISTING: nothing is written)
    if h == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() == 32   # (ERROR_SHARING_VIOLATION)
    k.CloseHandle(h)
    return False


def move(folder, to):
    """Renames a folder; again for some seconds if it is refused, for a virus scanner may still be reading the new files."""
    for i in range(10):
        try:
            return folder.rename(to)
        except PermissionError:
            if i == 9:
                raise
            time.sleep(1)


def tidy(old, here):
    """The replaced folder `old` goes; the logs in it move to `here`."""
    if (old / "logs").is_dir():
        shutil.copytree(old / "logs", here / "logs", dirs_exist_ok=True)
    shutil.rmtree(old, ignore_errors=True)


def put_in():
    """This folder as Mods/Antesight, in place of the one there; False, with nothing changed, if that one is in use. The new and
    the old one stand beside Mods meanwhile, where the game does not look for mods."""
    mods = MODS.resolve()   # (it may be a link to another drive; a folder is renamed within one)
    here, new, old = mods / "Antesight", mods.parent / "Antesight.new", mods.parent / "Antesight.old"
    for left in (new, mods / "Antesight.new"):   # (of an installation that was broken off, by 1.0.1 in Mods)
        shutil.rmtree(left, ignore_errors=True)
    if old.exists():
        tidy(old, here) if here.exists() else move(old, here)
    if here.exists():
        if running(here / "python" / "python.exe") or running(game_dir() / "Balatro.exe"):
            return False
        try:   # (whether it can be moved, before anything is copied)
            here.rename(old)
            move(old, here)
        except (PermissionError, FileExistsError):
            return False
    print(t(f"正在复制到 {here} ……", f"Copying to {here} ..."), flush=True)
    try:
        shutil.copytree(ROOT, new, ignore=shutil.ignore_patterns("__pycache__", "logs"))
    except OSError:   # (the disk is full)
        shutil.rmtree(new, ignore_errors=True)
        raise
    if here.exists():
        try:
            here.rename(old)
        except PermissionError:
            shutil.rmtree(new, ignore_errors=True)
            return False
    try:
        move(new, here)
    except OSError:
        if old.exists():
            move(old, here)
        raise
    if old.exists():
        tidy(old, here)
    return True


def others():
    """Says what the other mods for programs that play mean for this one."""
    ante = MODS / "AnteZero"   # (the mod this one is built on: only one of the two can run)
    if ante.is_dir() and not (ante / ".lovelyignore").exists():
        (ante / ".lovelyignore").touch()
        print(t(f"\n已停用 AnteZero（两个不能同时用）。想恢复它：停用 Antesight，再删除 {ante / '.lovelyignore'}",
                f"\nAnteZero is now disabled (only one of the two can run). To get it back, disable Antesight and delete {ante / '.lovelyignore'}"))
    for d in MODS.glob("*"):
        if (d / "balatrobot.json").exists() and not (d / ".lovelyignore").exists():
            print(t(f"\n注意：装着 BalatroBot（{d}）。它会改游戏的设置，也用同一个端口，建议先停用：在那个文件夹里新建一个名为 .lovelyignore 的空文件。",
                    f"\nNote: BalatroBot is installed ({d}). It changes the game's settings and uses the same port. Better disable it: put an empty file named .lovelyignore into that folder."))


def two_loaders():
    """Says so if an old Lovely (version.dll, up to 0.9.0) stands beside the new one (winmm.dll)."""
    game = game_dir()
    if game is not None and (game / "winmm.dll").exists() and (game / "version.dll").exists():
        print(t(f"\n注意：{game} 里同时有 winmm.dll 和 version.dll。version.dll 多半是旧版 Lovely 留下的，两个一起用可能出问题。\n如果它是旧版 Lovely 的，请先关闭游戏，再删掉 version.dll。",
                f"\nNote: {game} holds both winmm.dll and version.dll. The second is probably left from an old Lovely, and the two together may cause trouble.\nIf it is Lovely's, close the game and delete version.dll."))


def install():
    """Puts this folder into the game's Mods folder, if it is not there, and tries the networks."""
    if missing := check():
        return fail(missing)
    moved = ROOT.parent.resolve() != MODS.resolve()
    if moved and not put_in():
        return fail(t("旧版还在使用中。请先关闭游戏和名为 Antesight bot 的窗口，再运行一次。现在什么都没有改动。",
                      "The version that is installed is in use. Close the game and the window \"Antesight bot\", then run this again. Nothing has been changed."))
    others()
    two_loaders()
    print(t("正在试一下网络，约半分钟……", "Trying the networks, half a minute..."), flush=True)
    from antezero_agent import bot

    bot.main([*network_options(), "--try"])
    print(t("\n装好了。启动游戏（已经开着的要重开），进入一局后按 Esc，就能选“完整建议”“局外建议”“自动打牌”和搜索档位。",
            "\nInstalled. Start the game (or restart it) and, in a run, press Esc to choose \"Full advice\", \"Outside blinds\" or \"Auto-play\", and the search.")
          + (t("\n现在这个文件夹可以删掉了。", "\nThis folder can be deleted now.") if moved else ""))
    return 0


def agent(args):
    """What the mod starts. Why it could not go on stays: in this window until a key is pressed, in the logs, and for the mod as
    logs/ended.txt, which it looks for."""
    note = ROOT / "logs" / "ended.txt"
    note.unlink(missing_ok=True)
    try:
        from antezero_agent import bot

        bot.main([*network_options(), "--search", "none", *args])
        return 0
    except (Exception, SystemExit) as e:   # noqa: BLE001 - shown, and kept
        import traceback

        why = str(e) if isinstance(e, SystemExit) else (blocked(e) + "\n\n" if blocked(e) else "") + traceback.format_exc()
        if type(e).__name__ == "NoGame":
            why = t(f"连不上游戏（{e}）。可能是安全软件拦下了本机连接，或者游戏已经关了。",
                    f"The game does not answer ({e}). A security program may block connections within this computer, or the game was closed.")
    note.parent.mkdir(exist_ok=True)
    note.write_text(why, encoding="utf-8")
    log = keep(why)
    print(t(f"\n程序停下了：\n{why}\n\n已记在 {log}", f"\nThe program ended:\n{why}\n\nKept in {log}"), flush=True)
    try:
        input(t("\n按回车键关闭本窗口。", "\nPress Enter to close this window."))
    except (EOFError, RuntimeError):   # (there is no window)
        pass
    return 1


def keep(text):
    """Writes the text of an error into the logs; the file."""
    LOGS.mkdir(parents=True, exist_ok=True)
    f = LOGS / f"error_{time.strftime('%Y%m%d-%H%M%S')}.txt"
    f.write_text(text, encoding="utf-8")
    return f


def ask(text, default, low, high, kind=int):
    """A number from `low` to `high` that the player types; it asks again until it is one."""
    while True:
        said = input(t(f"{text}（{low} 到 {high}，直接回车 = {default}）：", f"{text} ({low} to {high}, Enter = {default}): ")).strip()
        if not said:
            return default
        try:
            if low <= kind(said) <= high:
                return kind(said)
        except ValueError:
            pass
        print(t(f"请输入 {low} 到 {high} 之间的数。", f"Please type a number from {low} to {high}."))


def keep_awake():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)   # the system and the screen, while this runs


def watch(options):
    if missing := check():
        return fail(missing)
    keep_awake()
    from antezero_agent import bot

    os.environ["ANTESIGHT_LANG"] = "zh" if CHINESE else "en"   # (what antezero_agent.playlist says)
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
    first = int(first) if first else ask(t("从第几局开始", "First run"), 1, 1, n)
    last = int(last) if last else ask(t("到第几局结束", "Last run"), n, first, n)
    speed = float(speed) if speed else ask(t("倍速，乘在游戏自己的速度设置上", "Speed, times the game's own"), 2.0, 0.5, 16, float)
    return watch(["--replay", str(path), "--first", str(first), "--last", str(last), "--speed", str(speed)])


def fresh(args):
    n = int(args[0]) if args else ask(t("连续打几局新的（蓝色牌组，金注）", "How many new runs (Blue Deck, Gold Stake)"), 10, 1, 9999)
    speed = float(args[1]) if len(args) > 1 else ask(t("倍速，乘在游戏自己的速度设置上", "Speed, times the game's own"), 2.0, 0.5, 16, float)
    levels = ["none", "key", "best"] + ["deep"] * (ROOT / "models" / "deep.txt").exists()
    said = (t("搜索：1 不搜索（最快）  2 关键时  3 全程（平均一步约 1–4 秒）", "Search: 1 none (fastest)  2 key moments  3 everywhere (about 1–4 seconds a step on average)")
            + (t("  4 深度（平均一步 1–2 分钟）", "  4 deep (1–2 minutes a step on average)") if len(levels) > 3 else "") + "\n" + t("选哪个", "Which"))
    search = args[2] if len(args) > 2 else levels[ask(said, 1, 1, len(levels)) - 1]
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
    except Exception as e:   # noqa: BLE001 - shown, and kept
        import traceback

        keep((blocked(e) + "\n\n" if blocked(e) else "") + traceback.format_exc())
        traceback.print_exc()
        if blocked(e):
            print("\n" + blocked(e))
    sys.exit(code)
