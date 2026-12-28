"""Builds the package that runs without Python installed:

    python package/build_package.py OUT/Antesight --python PYTHON --models MODELS --games GAMES

OUT is a new folder, itself a mod: it goes into the game's Mods folder. Zip it to publish it.
PYTHON: a portable Python with torch, numpy, httpx, pyyaml and the simulator (antezero_sim.pyd, built from sim/py); made from python.org's and PyPI's files.
MODELS: the networks that run.py and models/everywhere.txt name. GAMES: the recorded runs that run.py replays.
The program and the mod are those of the repository this file is in. Nothing of the game's own files and nothing of others' mods is ever copied."""
import argparse
import re
import shlex
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OURS = {"antezero_agent", "antezero_bridge"}   # (put in anew from the repository)
PERSONAL = re.compile(rb"/scratch/\w+|[A-Z]:[\\/]+Users[\\/]+\w+|" + re.escape(Path.home().name).encode(), re.I)   # paths and the account of the computer


def tree(src, dst, skip=()):
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in skip or n == "__pycache__" or n.endswith((".lib", ".pdb", ".pyc"))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--python", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--games", required=True)
    ap.add_argument("--everywhere", default=str(ROOT / "models" / "everywhere.txt"), help="the options of the search everywhere")
    ap.add_argument("--deep", default=str(ROOT / "models" / "deep.txt"), help="the options of the deep search (\"\": a package without it)")
    a = ap.parse_args()
    out, models = Path(a.out), Path(a.models)
    out.mkdir(parents=True)   # (never into one that is there)
    tree(a.python, out / "python", OURS)
    site = out / "python" / "Lib" / "site-packages"
    tree(ROOT / "agent" / "src" / "antezero_agent", site / "antezero_agent")
    tree(ROOT / "bridge" / "src" / "antezero_bridge", site / "antezero_bridge")
    for f in (ROOT / "mod").iterdir():   # (the whole folder is the mod)
        (tree if f.is_dir() else shutil.copy2)(f, out / f.name)
    shutil.copytree(HERE / "licenses", out / "licenses")
    shutil.copy2(ROOT / "LICENSE", out / "licenses" / "LICENSE.txt")
    shutil.copy2(ROOT / "MODEL_LICENSE.md", out / "MODEL_LICENSE.md")

    nets = out / "models"
    nets.mkdir()

    def add(name):
        """A network with the config.json of its run, or a win head; without the paths of the computers they were made on."""
        if (nets / name).exists():
            return
        (nets / name).parent.mkdir(parents=True, exist_ok=True)
        d = torch.load(models / name, map_location="cpu", weights_only=False)
        if "model" in d:
            d = {"model": d["model"], "config": d["config"]}
            run = Path(name).parts[0]
            (nets / run / "config.json").write_text(re.sub(r"/scratch/[^/]+/balatro/", "", (models / run / "config.json").read_text("utf-8")), encoding="utf-8", newline="\n")
        else:
            d["meta"]["checkpoint"] = "/".join(d["meta"]["checkpoint"].split("/")[-3:])
        torch.save(d, nets / name)

    for name in ("s1/ckpts/ckpt_final.pt", "win_head_s1.pt", "w11v_14/ckpts/ckpt_final.pt"):   # (run.py's first two levels)
        add(name)
    for level, options in (("everywhere", a.everywhere), ("deep", a.deep)):
        if options:
            text = Path(options).read_text(encoding="utf-8")
            for line in text.splitlines():
                for w in shlex.split(line, comments=True):
                    for pt in re.findall(r"[^\s+;]+\.pt", w):
                        add(pt)
            (nets / f"{level}.txt").write_text(text, encoding="utf-8", newline="\n")
    for f in HERE.glob("*.bat"):
        (out / f.name).write_text(f.read_text("utf-8"), encoding="utf-8", newline="\r\n")
    for f in HERE.glob("*.txt"):
        (out / f.name).write_text(f.read_text("utf-8"), encoding="utf-8-sig", newline="\r\n")   # (for Notepad)
    shutil.copy2(HERE / "run.py", out / "run.py")
    (out / "games").mkdir()
    shutil.copy2(a.games, out / "games" / Path(a.games).name)

    found = [f for f in out.rglob("*") if f.is_file() and PERSONAL.search(f.read_bytes())]
    for f in found:
        print("LOOK AT:", f.relative_to(out), sorted({m.group(0) for m in PERSONAL.finditer(f.read_bytes())})[:4])
    files = [f for f in out.rglob("*") if f.is_file()]
    print(f"{out}: {sum(f.stat().st_size for f in files) / 2 ** 20:.0f} MB, {len(files)} files")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
