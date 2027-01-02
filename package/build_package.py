"""Builds the package that runs without Python installed:

    python package/build_package.py OUT/Antesight --python PYTHON --models MODELS --games GAMES

OUT is a new folder, itself a mod: it goes into the game's Mods folder. Zip it to publish it.
PYTHON: a portable Python with torch, numpy, httpx, pyyaml and the simulator (antezero_sim.pyd, built from sim/py); made from python.org's and PyPI's files.
MODELS: the networks that run.py and models/deep.txt name. GAMES: the recorded runs that run.py replays.
Use --sim PATH to replace an older runtime extension with the current build of sim/py.
With --base-models, reuse the packaged search files from a verified previous release unchanged.
Use Rust on Windows x64 to build the two CPU helpers. Supply models/fa3/average.pt from the release.
The program and the mod are those of the repository this file is in. Nothing of the game's own files and nothing of others' mods is ever copied."""
import argparse
import subprocess
import hashlib
import re
import shlex
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OURS = {"antezero_agent", "antezero_bridge", "live465", "fa3"}   # (put in anew from the repository)
PERSONAL = re.compile(rb"/scratch/\w+|[A-Z]:[\\/]+Users[\\/]+\w+|" + re.escape(Path.home().name).encode(), re.I)   # paths and the account of the computer
SOLO = "w17r0/ckpts/ckpt_final.pt"
# These four unchanged wheel files in the previous Windows package mention build
# machines or example paths. Any change to them still requires a manual review.
WHEEL_METADATA = {
    "numpy/__config__.py": "1fb91f993df142549089f3856a6a328f217a17471bb42bb0576d80aba7fefb78",
    "numpy-2.5.5.dist-info/DELVEWHEEL": "29da0068328723898e70d1ab141c7cdeef3f14864f77d7e178897a056048177b",
    "torch/share/cmake/ATen/ATenConfig.cmake": "89475f3ccbd24df5b0c1b566bc0e809721b691bae12dd030cc15bbcfd6575fa4",
    "setuptools/_vendor/platformdirs-4.4.0.dist-info/METADATA": "bbc5216d5f4c77bfbc57227264d52e66bccde71ccf79e75e1a6046d029d30223",
}


def search_options(text, use_solo):
    """Change both search roles together, leaving all other parameters alone."""
    if not use_solo:
        return text
    for role in ("small", "voter"):
        text, count = re.subn(rf"(?<!\S)--{role}\s+[^\s#]+\.pt(?=\s|$)", f"--{role} {SOLO}", text)
        if count != 1:
            raise ValueError(f"expected exactly one --{role} in the search options")
    return text


def tree(src, dst, skip=()):
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in skip or n == "__pycache__" or n.endswith((".lib", ".pdb", ".pyc"))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--python", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--sim", type=Path, help="newly compiled antezero_sim.pyd for a reused Python runtime")
    ap.add_argument("--base-models", type=Path, help="models directory of the previous Windows package (search only)")
    ap.add_argument("--search-w17r0", action="store_true", help="experimental: use w17r0 for --small and --voter in both searches")
    ap.add_argument("--games", required=True)
    ap.add_argument("--deep", default=str(ROOT / "models" / "deep.txt"), help="the options of the deep search (\"\": a package without it)")
    a = ap.parse_args()
    out, models = Path(a.out), Path(a.models)
    sim = a.sim or Path(a.python) / "Lib/site-packages/antezero_sim.pyd"
    if hashlib.sha256(sim.read_bytes()).hexdigest() == "360090cd35639782e8b8c95167d6c34cdb985988c116a4b135ab21c1152bf1ec":
        ap.error("the 1.0.3 simulator lacks the preview fix. Rebuild sim/py and specify --sim")
    out.mkdir(parents=True)   # (never into one that is there)
    tree(a.python, out / "python", OURS)
    site = out / "python" / "Lib" / "site-packages"
    if a.sim:
        shutil.copy2(sim, site / "antezero_sim.pyd")
    tree(ROOT / "agent" / "src" / "antezero_agent", site / "antezero_agent")
    tree(ROOT / "bridge" / "src" / "antezero_bridge", site / "antezero_bridge")
    for f in (ROOT / "mod").iterdir():   # (the whole folder is the mod)
        (tree if f.is_dir() else shutil.copy2)(f, out / f.name)
    shutil.copytree(HERE / "licenses", out / "licenses")
    shutil.copy2(ROOT / "LICENSE", out / "licenses" / "LICENSE.txt")
    shutil.copy2(ROOT / "MODEL_LICENSE.md", out / "MODEL_LICENSE.md")
    shutil.copy2(ROOT / "CHANGELOG.md", out / "CHANGELOG.md")

    nets = out / "models"
    nets.mkdir()
    for name in ("fa3", "live465"):
        tree(ROOT / "agent" / "src" / name, site / name)
    target = site / "live465"
    module = target / "ranking.py"
    content = module.read_text(encoding="utf8")
    for name, previous in (("ranking560", "81ad554d0762327d4b01b6ff88a7cc7bf05f1b0728f2b1f9071060a66da391e3"),
                           ("blind678", "8a98c28297647fe8de014dcf3718df2c6b7f28e572c9d80e668f934594202147")):
        dll = target / (name + ".dll")
        subprocess.run(["rustc", "--edition", "2021", "--crate-type=cdylib", "-C",
                        "opt-level=3" if name == "blind678" else "opt-level=2", "-C", "panic=abort",
                        "-C", "codegen-units=1", "-C", "strip=symbols", str(ROOT / "agent" / "native" / (name + ".rs")),
                        "-o", str(dll)], check=True)
        content = content.replace(previous, hashlib.sha256(dll.read_bytes()).hexdigest())
    module.write_text(content, encoding="utf8", newline=chr(10))
    weights = models / "fa3" / "average.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != "d35484d52ef8cbf26aa92a1b281773bbb4d589e148e44bfb991f61d3899446c9":
        ap.error("Expected the 1.0.5 fa3 checkpoint")
    (nets / "fa3").mkdir()
    shutil.copy2(weights, nets / "fa3" / "average.pt")

    def add(name):
        """A network with the config.json of its run, or a win head; without the paths of the computers they were made on."""
        if (nets / name).exists():
            return
        (nets / name).parent.mkdir(parents=True, exist_ok=True)
        if a.base_models and name != SOLO:
            shutil.copy2(a.base_models / name, nets / name)
            if name.endswith("/ckpts/ckpt_final.pt"):
                cfg = Path(name).parents[1] / "config.json"
                shutil.copy2(a.base_models / cfg, nets / cfg)
            return
        d = torch.load(models / name, map_location="cpu", weights_only=True)
        if "model" in d:
            keys = ("model", "outside", "config") if name == SOLO else ("model", "config")
            d = {key: d[key] for key in keys}
            run = Path(name).parts[0]
            (nets / run / "config.json").write_text(re.sub(r"/scratch/[^/]+/balatro/", "", (models / run / "config.json").read_text("utf-8")), encoding="utf-8", newline="\n")
        else:
            d["meta"]["checkpoint"] = "/".join(d["meta"]["checkpoint"].split("/")[-3:])
        torch.save(d, nets / name)

    for name in ("s1/ckpts/ckpt_final.pt", "win_head_s1.pt", SOLO):
        add(name)
    advisor = "adv_a2/ckpt_final.pt"
    (nets / "adv_a2").mkdir()
    d = torch.load(models / advisor, map_location="cpu", weights_only=True)
    torch.save({key: d[key] for key in ("model", "config")}, nets / advisor)
    fit = "w17r0/cb-r1_a2.fit.npz"
    shutil.copy2(models / fit, nets / fit)
    for level, options in (("deep", a.deep),):
        if options:
            text = search_options(Path(options).read_text(encoding="utf-8"), a.search_w17r0)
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

    found = [f for f in out.rglob("*") if f.is_file() and PERSONAL.search(f.read_bytes())
             and not (f.is_relative_to(site) and WHEEL_METADATA.get(f.relative_to(site).as_posix()) == hashlib.sha256(f.read_bytes()).hexdigest())]
    for f in found:
        print("LOOK AT:", f.relative_to(out), sorted({m.group(0) for m in PERSONAL.finditer(f.read_bytes())})[:4])
    files = [f for f in out.rglob("*") if f.is_file()]
    print(f"{out}: {sum(f.stat().st_size for f in files) / 2 ** 20:.0f} MB, {len(files)} files")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
