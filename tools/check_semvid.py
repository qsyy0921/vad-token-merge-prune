"""Check the upstream SemVID checkout and, optionally, the local Campus run records."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "baseline/semvid"
SETTINGS = {
    "semvid_campus12": ("semvid", "semvid_ds"),
    "campus12_prompt": ("semvid", "semvid_ds"),
    "semvid_pool_ablation": ("mean", "mean_ds", "patch", "patch_ds"),
}
FILES = (
    "src/models/models/modeling_qwen3_vl_semvid.py",
    "configs/_base_/methods/semvid_qwen3.py",
)


def git(folder, *args):
    return subprocess.check_output(
        ["git", "-C", str(folder), *args], text=True, encoding="utf-8"
    ).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def upstream():
    entry = git(ROOT, "ls-tree", "HEAD", "baseline/semvid").split()
    require(entry[:2] == ["160000", "commit"], "SemVID gitlink missing in HEAD")
    revision = entry[2]
    require((VENDOR / ".git").exists(), "Run git submodule update --init --recursive")
    require(git(VENDOR, "rev-parse", "HEAD") == revision, "SemVID commit differs from HEAD")
    for path in FILES:
        require(
            git(VENDOR, "hash-object", path) == git(VENDOR, "rev-parse", f"{revision}:{path}"),
            f"SemVID file differs from pinned revision: {path}",
        )
    dirty = git(VENDOR, "status", "--porcelain", "--untracked-files=all")
    require(not dirty, "SemVID working tree changed:\n" + dirty)
    print(f"SemVID {revision} (clean)")
    return revision


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_runs(folder, revision):
    runs = folder / "run"
    code = (folder / "infer.py").read_bytes()
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    ids = {}
    signatures = set()
    expected = read(ROOT / "methods/dap/results/whole/sampling.json")["stats"]
    for rank in (0, 1):
        name = runs / f"config{rank}.json"
        cfg = read(name)
        require(cfg["version"] == revision, f"{name}: upstream commit")
        require(cfg["script_sha"] == sha256(code).hexdigest(), f"{name}: infer.py")
        require(cfg["prompt_sha"] == sha256(prompt.encode()).hexdigest(), f"{name}: prompt.txt")
        signed = {k: v for k, v in cfg.items() if k not in {"signature", "gpu", "videos"}}
        sig = sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()
        require(cfg["signature"] == sig, f"{name}: config signature")
        signatures.add(sig)
        for clip in cfg["videos"]:
            require(clip not in ids, f"{name}: duplicate clip {clip}")
            ids[clip] = rank
    require(len(signatures) == 1, f"{folder.name}: ranks have different configurations")
    require(len(ids) == 107 and set(ids) == {s["video"] for s in expected}, "clip list changed")
    for ext in ("json", "npz"):
        require({p.stem for p in runs.glob(f"??_????.{ext}")} == set(ids), f"{folder}: {ext} files")
    for clip, rank in ids.items():
        name = runs / f"{clip}.json"
        rec = read(name)
        require(rec["video"] == clip and rec["rank"] == rank, f"{name}: wrong shard")
        require(rec["signature"] in signatures, f"{name}: stale run")
        require(set(rec["answers"]) == set(SETTINGS[folder.name]), f"{name}: answers")
        require(rec["kept"] == round(rec["visual"] * 0.10), f"{name}: token budget")
        with ZipFile(name.with_suffix(".npz")) as archive:
            arrays = {"keep.npy"} if "semvid" in rec["answers"] else {"mean_keep.npy", "patch_keep.npy"}
            require(arrays <= set(archive.namelist()), f"{name}: selection missing")
            require(archive.testzip() is None, f"{name}: damaged NPZ")
    print(f"  verified both shards and {len(ids)} JSON/NPZ pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", action="store_true", help="also verify local two-shard run records")
    args = parser.parse_args()
    revision = upstream()
    for name in SETTINGS:
        folder = ROOT / "experiments" / name
        path = folder / "infer.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        pins = [
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "PIN" for t in node.targets)
        ]
        require(pins == [revision], f"{path}: PIN mismatch")
        print(f"{name}: PIN OK")
        if args.runs:
            check_runs(folder, revision)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Check failed: {exc}")
