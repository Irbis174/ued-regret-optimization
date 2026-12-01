"""Verify submitted measurements and archive integrity without loading JAX."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[1]
LEVELS = ["SixteenRooms", "SixteenRooms2", "Labyrinth", "LabyrinthFlipped",
          "Labyrinth2", "StandardMaze", "StandardMaze2", "StandardMaze3"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (BUNDLE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_hashes(base, manifest):
    for relative, expected in manifest.items():
        path = base / relative
        require(path.is_file(), f"Missing archive file: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"SHA-256 mismatch: {path}")


def close(actual, expected, label):
    require(np.isclose(actual, float(expected), rtol=0, atol=1e-12),
            f"Value mismatch for {label}: {actual} != {expected}")


def verify():
    manifest = json.loads((BUNDLE / "artifact_manifest.json").read_text(encoding="utf-8"))
    check_hashes(BUNDLE, manifest["files"])
    checkpoint_manifest = json.loads((BUNDLE / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    check_hashes(ROOT, checkpoint_manifest)
    source = ROOT / "reports/pace_v2/source"
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    check_hashes(source, source_manifest)

    records = rows("runs.csv")
    require(len(records) == 18, "Expected 18 policies")
    reference = {(x["method"], int(x["seed"])): x for x in rows("tables/two_series_results.csv")}
    require(len(reference) == 18, "Duplicate or missing reference policies")
    rates, level_rates = {}, {}
    seen = set()
    for run in records:
        method, seed = run["method"], int(run["seed"])
        key = (method, seed)
        require(key not in seen and key in reference, f"Unexpected or duplicate policy: {key}")
        seen.add(key)
        with np.load(BUNDLE / run["evaluation"], allow_pickle=False) as data:
            rewards = data["cum_rewards"]
            lengths = data["episode_lengths"]
            require(data["levels"].tolist() == LEVELS, f"Wrong levels: {key}")
            require(rewards.shape == lengths.shape == (10, 8), f"Wrong episode count: {key}")
            require(np.isfinite(rewards).all() and np.isfinite(lengths).all(), f"Nonfinite metric: {key}")
            require(((lengths > 0) & (lengths <= 250)).all(), f"Invalid episode length: {key}")
            solved = rewards > 0
        successes, episodes = int(solved.sum()), solved.size
        rate = float(solved.mean())
        for entry in [run, reference[key]]:
            require(successes == int(entry["successes"]) and episodes == int(entry["episodes"]),
                    f"Episode totals differ: {key}")
            close(rate, entry["solve_rate"], key)
        original_hash = reference[key]["result_sha256"]
        close_hash = hashlib.sha256((BUNDLE / run["evaluation"]).read_bytes()).hexdigest()
        require(close_hash == original_hash, f"NPZ differs from original audit: {key}")
        config = json.loads((BUNDLE / run["config"]).read_text(encoding="utf-8"))
        require(int(config["seed"]) == seed, f"Config seed differs: {key}")
        require(int(config["num_updates"]) == int(run["updates"]) == 30000, f"Wrong budget: {key}")
        require(int(config["num_train_envs"]) == 32 and int(config["num_steps"]) == 256,
                f"Wrong rollout: {key}")
        require(int(run["environment_steps"]) == 30000 * 32 * 256, f"Wrong environment steps: {key}")
        require(int(config["checkpoint_save_interval"]) == int(run["checkpoint_interval"]),
                f"Wrong checkpoint interval: {key}")
        rates.setdefault(method, {})[seed] = rate
        level_rates.setdefault(method, []).append(solved.mean(axis=0))

    stats = rows("tables/two_series_statistics.csv")
    require(len(stats) == len(rates) == 6, "Expected six methods")
    for stat in stats:
        method = stat["method"]
        require(set(rates[method]) == {0, 1, 2}, f"Wrong seeds: {method}")
        values = np.array([rates[method][seed] for seed in range(3)])
        require(int(stat["count"]) == 3, f"Wrong sample count: {method}")
        for field, value in [("mean", values.mean()), ("std", values.std(ddof=1)),
                             ("min", values.min()), ("max", values.max())]:
            close(value, stat[field], f"{method}/{field}")
        for seed in range(3):
            close(values[seed], stat[f"seed_{seed}"], f"{method}/seed-{seed}")
        print(f"{method}: {100*values.mean():.2f}% +/- {100*values.std(ddof=1):.2f} pp")
    for index, row in enumerate(rows("tables/two_series_per_level.csv")):
        require(row["level"] == LEVELS[index], "Unexpected per-level table order")
        for method, values in level_rates.items():
            column = "PACE v2" if method == "PACE v2 · 4" else method
            close(np.mean(values, axis=0)[index], row[column], f"{method}/{row['level']}")
    print(f"OK: 18 policies, 1440 episodes, {len(source_manifest)} source files, "
          f"{len(checkpoint_manifest)} checkpoint files; archive hashes and tables agree.")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
