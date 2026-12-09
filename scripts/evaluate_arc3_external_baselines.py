"""
scripts/evaluate_arc3_external_baselines.py: Version-Pinned, Zero-Leakage
External Baseline Evaluation Suite for ARC-AGI-3 (Local CPU).

Evaluates six strictly domain-agnostic, zero-leakage external baseline agents
(`darksnail.arc3_external_baselines`) across the 25 public offline ARC-AGI-3
environments (`data/arc_agi_3_environments`, 183 levels, 17,135 human baseline
actions) under exact action-budget parity and official `arc_agi` RHAE scoring:

  1. `sdk_random`              (arcprize/ARC-AGI-3-Agents random template replica)
  2. `blind_cyclic_probe`      (Liew Keong Han, arXiv:2605.25931 — zero-obs floor)
  3. `frontier_bfs_raw`        (Vanilla state-graph BFS + scipy.ndimage.label centroids)
  4. `rudakov_graph_explore`   (Rudakov et al., arXiv:2512.24156 / arc-agi-3-just-explore)
  5. `tabular_ucb_exploration` (Strehl & Littman / Bellemare count-based intrinsic RL)
  6. `empirical_dyna_uct`      (Zero-leakage learned-model UCT/MCTS, no simulator cloning)

Outputs a unified pinned receipt JSON to `results/arc3_external_baselines_summary.json`
with ZERO local filesystem path leaks, paired `scipy.stats.wilcoxon` + exact sign test
+ bootstrap 95% CIs against pinned `DarkSnailArc3Agent` receipts, a dual-budget check
(`max_actions=2500` on the 6 games whose 1x human baseline exceeds 1000 actions), and
dated published 2025–2026 ARC-AGI-3 literature anchors.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from arc_agi import Arcade, OperationMode
except ImportError:  # pragma: no cover - optional on Python <3.12 CI runners
    Arcade = None  # type: ignore[assignment]
    OperationMode = None  # type: ignore[assignment]

try:
    import arcengine
except ImportError:  # pragma: no cover - optional on Python <3.12 CI runners
    arcengine = None  # type: ignore[assignment]

from darksnail.arc3_external_baselines import (
    EXTERNAL_BASELINE_REGISTRY,
    make_external_baseline,
    run_external_agent_episode,
)

SCHEMA_VERSION = "darksnail.external_baseline_receipt.v1"

PUBLIC_25_GAME_IDS: List[str] = [
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
]

# Six public games whose 1x human baseline action sum strictly exceeds 1,000 actions
HUMAN_GT_1000_GAME_IDS: List[str] = ["dc22", "lf52", "m0r0", "re86", "sk48", "wa30"]
SMOKE_3_GAME_IDS: List[str] = ["ls20", "ft09", "ar25"]

PUBLISHED_ARC3_LITERATURE_ANCHORS: List[Dict[str, Any]] = [
    {
        "method": "Human Baseline (First-Time Upper Median)",
        "date": "2026-03",
        "citation": "Chollet et al. / ARC Prize Foundation, arXiv:2603.24621",
        "url": "https://arxiv.org/abs/2603.24621",
        "split": "All ARC-AGI-3 splits (25 public / 55 semi-private / 110 Kaggle private)",
        "rhae_pct": 100.0,
        "caveats": "Defines the 100% RHAE reference via upper-median first-time human action counts per level.",
    },
    {
        "method": "Launch Frontier LLMs (Standard Zero-Shot Harness: Gemini 3.1 Pro, Claude Opus 4.6, GPT-5.4 High, Grok 4.20)",
        "date": "2026-03",
        "citation": "ARC Prize Foundation Launch Leaderboard / arXiv:2603.24621",
        "url": "https://arcprize.org",
        "split": "Semi-Private / Public Launch",
        "rhae_pct": 0.51,
        "caveats": "All launch frontier models scored <1% RHAE (0.00%–0.51%) under standard zero-shot harnesses without coding/world-model scaffolds.",
    },
    {
        "method": "Graph-Based Exploration (`arc-agi-3-just-explore`, Training-Free CPU)",
        "date": "2025-12",
        "citation": "Rudakov, Shock & Cowley, arXiv:2512.24156",
        "url": "https://github.com/dolphin-in-a-coma/arc-agi-3-just-explore",
        "split": "6-game ARC-AGI-3 Preview Challenge (52 levels)",
        "rhae_pct": None,
        "caveats": "Solved median 30/52 levels (3rd place private LB) on the pre-March-2026 6-game preview split (reported in levels solved rather than 25-game RHAE).",
    },
    {
        "method": "AERA (Qwen2.5-0.5B Epistemic EXPLORE/VERIFY/PLAN Agent)",
        "date": "2026-05",
        "citation": "Liew Keong Han, arXiv:2605.25931",
        "url": "https://arxiv.org/abs/2605.25931",
        "split": "25 Public Games (and 55 Private Eval)",
        "rhae_pct": 21.16,
        "caveats": "21.16% RHAE (4/25 games won) on 25 public games; 30.0% RHAE on 55-game private eval; random & no-explore baselines scored 0.00%. Paper notes all 25 public games have levels reachable by blind/BFS probing.",
    },
    {
        "method": "Executable World Models (Coding Agents + Replay Verification)",
        "date": "2026-05",
        "citation": "Sergey Rodionov, arXiv:2605.05138 & arXiv:2607.15439",
        "url": "https://github.com/astroseger/arc-3-agents-baseline1",
        "split": "25 Public Games",
        "rhae_pct": 58.12,
        "caveats": "32.58%–58.12% mean per-game RHAE (up to 15/25 games won) using frontier coding LLMs with persistent Python simulator synthesis; high API/compute budget.",
    },
    {
        "method": "Late-2026 Frontier Leaderboard (Claude Opus 5 / Sonnet 5.5 / Fable 5.2, Gemini 3.8 / 4 Carbon, GPT-6 / 6.2 Astra)",
        "date": "2026-11",
        "citation": "ARC Prize 2026 Verified Leaderboard (Jul–Nov 2026)",
        "url": "https://arcprize.org",
        "split": "Semi-Private / Provider Harnesses",
        "rhae_pct": 100.0,
        "caveats": "Scores range 30.2%–100.0% depending on model generation and Standard vs Provider coding-agent harness (persistent code execution + memory); not compute-matched to zero-LLM CPU agents.",
    },
]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT_DIR), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> Optional[str]:
    try:
        return md.version(name)
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_silent_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


def build_game_manifest(env_dir: Path, game_ids: Sequence[str]) -> Dict[str, Any]:
    """
    Computes a sanitized, version-pinned manifest of offline ARC-AGI-3 games
    (SHA-256 of every `.py` and `metadata.json`, zero local filesystem paths).
    """
    entries: List[Dict[str, Any]] = []
    agg_hash = hashlib.sha256()
    total_levels = 0
    total_human_actions = 0

    for meta_path in sorted(env_dir.rglob("metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        full_id = str(meta["game_id"])
        base_id = full_id.split("-")[0]
        if base_id not in game_ids and full_id not in game_ids:
            continue
        py_files = sorted(meta_path.parent.glob("*.py"))
        py_sha = _sha256_file(py_files[0]) if py_files else None
        meta_sha = _sha256_file(meta_path)
        ba = [int(x) for x in (meta.get("baseline_actions") or [])]
        total_levels += len(ba)
        total_human_actions += sum(ba)
        entries.append(
            {
                "game_id": full_id,
                "levels": len(ba),
                "sum_human_baseline_actions": sum(ba),
                "exceeds_1000_actions_at_1x_human": bool(sum(ba) > 1000),
                "tags": list(meta.get("tags") or []),
                "default_fps": meta.get("default_fps"),
                "py_sha256": py_sha,
                "metadata_sha256": meta_sha,
            }
        )
        agg_hash.update(f"{full_id}:{py_sha}:{meta_sha}\n".encode("utf-8"))

    entries.sort(key=lambda e: e["game_id"])
    return {
        "num_games": len(entries),
        "total_levels": total_levels,
        "total_human_baseline_actions": total_human_actions,
        "games_exceeding_1000_at_1x_human": [
            e["game_id"].split("-")[0] for e in entries if e["exceeds_1000_actions_at_1x_human"]
        ],
        "manifest_sha256": agg_hash.hexdigest(),
        "games": entries,
    }


def compute_paired_stats(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    seed: int = 1729,
) -> Dict[str, Any]:
    """
    Paired non-parametric comparison (`a_vals - b_vals`) using SciPy and an
    isolated PCG64 RNG (zero mutation of global NumPy RNG state):
      - `scipy.stats.wilcoxon(zero_method='wilcox')` two-sided & one-sided (`greater`)
      - Exact two-sided binomial sign test via `scipy.stats.binomtest`
      - 10,000-sample paired bootstrap 95% CI + median / IQR of differences
    """
    arr_a = np.asarray(a_vals, dtype=np.float64)
    arr_b = np.asarray(b_vals, dtype=np.float64)
    diffs = arr_a - arr_b
    n = int(diffs.size)
    pos = int(np.sum(diffs > 0))
    neg = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    n_eff = pos + neg

    if n_eff == 0:
        sign_p = 1.0
        wilcox_two = 1.0
        wilcox_greater = 1.0
    else:
        sign_p = float(binomtest(min(pos, neg), n_eff, 0.5, alternative="two-sided").pvalue)
        wilcox_two = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        wilcox_greater = float(wilcoxon(diffs, zero_method="wilcox", alternative="greater").pvalue)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    boot_idx = rng.integers(0, max(1, n), size=(10000, max(1, n)))
    boot_means = diffs[boot_idx].mean(axis=1) if n > 0 else np.zeros(1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    q25, med, q75 = (
        (float(np.percentile(diffs, 25)), float(np.median(diffs)), float(np.percentile(diffs, 75)))
        if n > 0
        else (0.0, 0.0, 0.0)
    )

    if pos > neg and wilcox_two < 0.05:
        winner = "target_significantly_better"
    elif neg > pos and wilcox_two < 0.05:
        winner = "baseline_significantly_better"
    else:
        winner = "no_significant_difference"

    return {
        "n_pairs": n,
        "mean_diff": round(float(diffs.mean()) if n > 0 else 0.0, 6),
        "median_diff": round(med, 6),
        "iqr_diff": [round(q25, 6), round(q75, 6)],
        "sum_diff": round(float(diffs.sum()) if n > 0 else 0.0, 6),
        "wins": pos,
        "losses": neg,
        "ties": ties,
        "sign_test_p_value": sign_p,
        "wilcoxon_two_sided_p": wilcox_two,
        "wilcoxon_one_sided_greater_p": wilcox_greater,
        "bootstrap_95_ci": [round(ci_low, 6), round(ci_high, 6)],
        "directional_verdict": winner,
    }


def evaluate_external_baseline(
    baseline_name: str,
    env_dir: Path,
    game_ids: Sequence[str],
    max_actions: int,
    seed: int,
    include_undo: bool = True,
) -> Dict[str, Any]:
    """Runs a single external baseline across `game_ids` with strict scorecard/budget parity."""
    # Quiet arc_agi.scorecard INFO spam during offline benchmark sweeps
    sc_logger = logging.getLogger("arc_agi.scorecard")
    prev_sc_level = sc_logger.level
    sc_logger.setLevel(logging.WARNING)
    try:
        arc = Arcade(
            operation_mode=OperationMode.OFFLINE,
            environments_dir=str(env_dir),
            logger=_make_silent_logger(f"arc3_silent_{baseline_name}"),
        )
        scorecard_id = arc.create_scorecard()
        t0 = time.perf_counter_ns()
        per_game: List[Dict[str, Any]] = []
        agent_proto = make_external_baseline(baseline_name, include_undo=include_undo)

        for idx, gid in enumerate(game_ids):
            env = arc.make(gid, scorecard_id=scorecard_id)
            if env is None:
                raise RuntimeError(f"Failed to load offline ARC-AGI-3 game {gid!r}.")
            agent = make_external_baseline(baseline_name, include_undo=include_undo)
            res = run_external_agent_episode(
                env,
                agent,
                max_actions=max_actions,
                seed=seed + idx,
                include_undo=include_undo,
            )
            assert res["actions_taken"] <= max_actions, (
                f"Budget violation: {baseline_name} took {res['actions_taken']} > {max_actions} on {gid}"
            )
            per_game.append(res)

        scorecard = arc.close_scorecard(scorecard_id)
        wall_sec = (time.perf_counter_ns() - t0) / 1e9
    finally:
        sc_logger.setLevel(prev_sc_level)

    sc_dict = scorecard.model_dump() if scorecard is not None else {}
    env_by_id = {item["id"]: item for item in sc_dict.get("environments", [])}

    for g_res in per_game:
        env_item = env_by_id.get(g_res["game_id"], {})
        runs = env_item.get("runs", [])
        # Strict single-run parity check: forbids multi-run full_reset score farming
        assert len(runs) == 1, (
            f"Multi-run scorecard violation on {g_res['game_id']} for {baseline_name}: runs={len(runs)}"
        )
        card_actions = int(env_item.get("actions", 0))
        assert card_actions == int(g_res["actions_taken"]), (
            f"Action count mismatch vs arc_agi scorecard on {g_res['game_id']} ({baseline_name}): "
            f"runner={g_res['actions_taken']} vs scorecard={card_actions}"
        )
        g_res["official_rhae_score"] = round(float(env_item.get("score", 0.0)), 6)

    total_levels_completed = sum(int(g["levels_completed"]) for g in per_game)
    total_levels_available = sum(int(g["win_levels"]) for g in per_game)
    games_ge1 = sum(1 for g in per_game if int(g["levels_completed"]) >= 1)
    full_won = sum(1 for g in per_game if bool(g["won"]))
    total_actions = sum(int(g["actions_taken"]) for g in per_game)
    total_resets = sum(int(g["resets_taken"]) for g in per_game)

    return {
        "condition": baseline_name,
        "citation": agent_proto.citation,
        "category": agent_proto.category,
        "uses_visual_centroids": agent_proto.uses_visual_centroids,
        "max_actions_per_game": int(max_actions),
        "include_undo": bool(include_undo),
        "num_games": len(game_ids),
        "total_levels_available": total_levels_available,
        "total_levels_completed": total_levels_completed,
        "level_completion_rate_pct": round(
            100.0 * float(total_levels_completed) / float(max(1, total_levels_available)), 2
        ),
        "games_with_at_least_1_level_completed": games_ge1,
        "games_with_at_least_1_level_pct": round(
            100.0 * float(games_ge1) / float(max(1, len(game_ids))), 2
        ),
        "full_games_won": full_won,
        "official_rhae_scorecard_score_pct": round(float(sc_dict.get("score", 0.0)), 4),
        "total_actions_taken": total_actions,
        "total_resets_taken": total_resets,
        "mean_ms_per_action": round(1000.0 * wall_sec / max(1, total_actions), 4),
        "wall_time_sec": round(wall_sec, 3),
        "per_game": per_game,
    }


def evaluate_darksnail_live(
    env_dir: Path,
    game_ids: Sequence[str],
    max_actions: int,
    seed: int,
) -> Dict[str, Any]:
    """Runs `DarkSnailArc3Agent` live on `game_ids` (used for smoke verification)."""
    from darksnail.arc3 import DarkSnailArc3Agent

    sc_logger = logging.getLogger("arc_agi.scorecard")
    prev_sc_level = sc_logger.level
    sc_logger.setLevel(logging.WARNING)
    try:
        arc = Arcade(
            operation_mode=OperationMode.OFFLINE,
            environments_dir=str(env_dir),
            logger=_make_silent_logger("arc3_silent_darksnail_live"),
        )
        scorecard_id = arc.create_scorecard()
        t0 = time.perf_counter_ns()
        per_game: List[Dict[str, Any]] = []
        for idx, gid in enumerate(game_ids):
            gt0 = time.perf_counter_ns()
            env = arc.make(gid, scorecard_id=scorecard_id)
            if env is None:
                raise RuntimeError(f"Failed to load offline ARC-AGI-3 game {gid!r}.")
            agent = DarkSnailArc3Agent(max_actions=max_actions, seed=seed + idx)
            res = agent.play_game(env, max_actions=max_actions)
            res["wall_time_sec"] = round((time.perf_counter_ns() - gt0) / 1e9, 4)
            per_game.append(res)
        scorecard = arc.close_scorecard(scorecard_id)
        wall_sec = (time.perf_counter_ns() - t0) / 1e9
    finally:
        sc_logger.setLevel(prev_sc_level)

    sc_dict = scorecard.model_dump() if scorecard is not None else {}
    env_by_id = {item["id"]: item for item in sc_dict.get("environments", [])}
    for g_res in per_game:
        env_item = env_by_id.get(g_res["game_id"], {})
        g_res["official_rhae_score"] = round(float(env_item.get("score", 0.0)), 6)

    total_lvls = sum(int(g["levels_completed"]) for g in per_game)
    total_avail = sum(int(g["win_levels"]) for g in per_game)
    games_ge1 = sum(1 for g in per_game if int(g["levels_completed"]) >= 1)
    full_won = sum(1 for g in per_game if bool(g["won"]))
    total_actions = sum(int(g["actions_taken"]) for g in per_game)

    return {
        "condition": "darksnail_v2_arc3_live",
        "max_actions_per_game": int(max_actions),
        "num_games": len(game_ids),
        "total_levels_available": total_avail,
        "total_levels_completed": total_lvls,
        "level_completion_rate_pct": round(100.0 * total_lvls / max(1, total_avail), 2),
        "games_with_at_least_1_level_completed": games_ge1,
        "games_with_at_least_1_level_pct": round(100.0 * games_ge1 / max(1, len(game_ids)), 2),
        "full_games_won": full_won,
        "official_rhae_scorecard_score_pct": round(float(sc_dict.get("score", 0.0)), 4),
        "total_actions_taken": total_actions,
        "wall_time_sec": round(wall_sec, 3),
        "per_game": per_game,
    }


def load_pinned_darksnail_receipt(filename: str, game_ids: Sequence[str]) -> Optional[Dict[str, Any]]:
    path = ROOT_DIR / "results" / filename
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    cond = data.get("conditions", {}).get("darksnail_v2_arc3")
    if not cond:
        return None
    by_base = {g["game_id"].split("-")[0]: g for g in cond.get("per_game", [])}
    aligned = [by_base[gid] for gid in game_ids if gid in by_base]
    if len(aligned) != len(game_ids):
        return None
    return {
        "source_receipt": filename,
        "source_receipt_sha256": _sha256_file(path),
        "max_actions_per_game": int(data.get("max_actions_per_game", 1000)),
        "num_games": len(aligned),
        "total_levels_available": sum(int(g["win_levels"]) for g in aligned),
        "total_levels_completed": sum(int(g["levels_completed"]) for g in aligned),
        "level_completion_rate_pct": round(
            100.0
            * sum(int(g["levels_completed"]) for g in aligned)
            / max(1, sum(int(g["win_levels"]) for g in aligned)),
            2,
        ),
        "games_with_at_least_1_level_completed": sum(
            1 for g in aligned if int(g["levels_completed"]) >= 1
        ),
        "full_games_won": sum(1 for g in aligned if bool(g["won"])),
        "official_rhae_scorecard_score_pct": round(
            sum(float(g.get("official_rhae_score", 0.0)) for g in aligned) / max(1, len(aligned)),
            4,
        ),
        "wall_time_sec": cond.get("wall_time_sec"),
        "per_game_aligned": [
            {
                "game_id": g["game_id"],
                "levels_completed": int(g["levels_completed"]),
                "win_levels": int(g["win_levels"]),
                "won": bool(g["won"]),
                "actions_taken": int(g["actions_taken"]),
                "official_rhae_score": round(float(g.get("official_rhae_score", 0.0)), 6),
            }
            for g in aligned
        ],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-leakage external baselines on offline ARC-AGI-3 games."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_DIR / "results" / "arc3_external_baselines_summary.json"),
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--max-actions",
        type=int,
        default=1000,
        help="Primary action budget per game (default: 1000 for exact DarkSnail parity).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed (per-game seed = seed + game_index).",
    )
    parser.add_argument(
        "--baselines",
        type=str,
        nargs="*",
        default=list(EXTERNAL_BASELINE_REGISTRY.keys()),
        choices=list(EXTERNAL_BASELINE_REGISTRY.keys()),
        help="Subset of external baselines to run (default: all 6).",
    )
    parser.add_argument(
        "--game-ids",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of 4-char game IDs.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke gate (3 games x 200 actions + live DarkSnail smoke verification).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run evaluation and print summary without writing JSON.",
    )
    parser.add_argument(
        "--dual-budget",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also run human-feasible max_actions=2500 on the 6 games with 1x human baseline > 1000 (disabled in --smoke).",
    )
    parser.add_argument(
        "--high-budget",
        type=int,
        default=2500,
        help="Action budget for the human-feasible dual-budget check (default: 2500).",
    )
    parser.add_argument(
        "--include-undo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include ACTION7 (Undo) whenever present in obs.available_actions (default: True).",
    )
    parser.add_argument(
        "--include-darksnail-live",
        action="store_true",
        help="Also run DarkSnailArc3Agent live on the evaluated game subset.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t_total0 = time.perf_counter_ns()

    env_dir = ROOT_DIR / "data" / "arc_agi_3_environments"
    if not env_dir.exists():
        raise FileNotFoundError("Offline ARC-AGI-3 environments directory not found at data/arc_agi_3_environments.")

    if args.smoke:
        game_ids = list(SMOKE_3_GAME_IDS)
        max_actions = min(int(args.max_actions), 200)
        run_dual = False
        run_darksnail_live = True
    else:
        game_ids = list(args.game_ids) if args.game_ids else list(PUBLIC_25_GAME_IDS)
        max_actions = int(args.max_actions)
        run_dual = bool(args.dual_budget) and set(HUMAN_GT_1000_GAME_IDS).issubset(set(game_ids))
        run_darksnail_live = bool(args.include_darksnail_live)

    manifest = build_game_manifest(env_dir, game_ids)

    primary_conditions: Dict[str, Any] = {}
    for bname in args.baselines:
        print(
            f"[ARC-3 External] Running {bname} ({len(game_ids)} games x {max_actions} actions)...",
            flush=True,
        )
        cond_res = evaluate_external_baseline(
            baseline_name=bname,
            env_dir=env_dir,
            game_ids=game_ids,
            max_actions=max_actions,
            seed=args.seed,
            include_undo=args.include_undo,
        )
        primary_conditions[bname] = cond_res
        print(
            f"  -> {bname:24s}: lvls={cond_res['total_levels_completed']:2d}/{cond_res['total_levels_available']} "
            f"({cond_res['level_completion_rate_pct']:5.2f}%) "
            f"games>=1={cond_res['games_with_at_least_1_level_completed']:2d}/{cond_res['num_games']} "
            f"won={cond_res['full_games_won']} "
            f"RHAE={cond_res['official_rhae_scorecard_score_pct']:6.4f}% "
            f"wall={cond_res['wall_time_sec']:.2f}s",
            flush=True,
        )

    darksnail_live_res: Optional[Dict[str, Any]] = None
    if run_darksnail_live:
        print(
            f"[ARC-3 Live Verification] Running DarkSnailArc3Agent ({len(game_ids)} games x {max_actions} actions)...",
            flush=True,
        )
        darksnail_live_res = evaluate_darksnail_live(
            env_dir=env_dir,
            game_ids=game_ids,
            max_actions=max_actions,
            seed=args.seed,
        )
        print(
            f"  -> {'darksnail_v2_arc3_live':24s}: lvls={darksnail_live_res['total_levels_completed']:2d}/{darksnail_live_res['total_levels_available']} "
            f"({darksnail_live_res['level_completion_rate_pct']:5.2f}%) "
            f"won={darksnail_live_res['full_games_won']} "
            f"RHAE={darksnail_live_res['official_rhae_scorecard_score_pct']:6.4f}% "
            f"wall={darksnail_live_res['wall_time_sec']:.2f}s",
            flush=True,
        )

    # Dual-budget check on the 6 games where 1x human baseline > 1000 actions
    dual_budget_results: Optional[Dict[str, Any]] = None
    if run_dual:
        high_budget = int(args.high_budget)
        dual_games = list(HUMAN_GT_1000_GAME_IDS)
        print(
            f"\n[ARC-3 Dual-Budget] Running 6 human-baseline>1000 games at max_actions={high_budget}: {dual_games}",
            flush=True,
        )
        dual_conds: Dict[str, Any] = {}
        for bname in args.baselines:
            dres = evaluate_external_baseline(
                baseline_name=bname,
                env_dir=env_dir,
                game_ids=dual_games,
                max_actions=high_budget,
                seed=args.seed,
                include_undo=args.include_undo,
            )
            dual_conds[bname] = dres
            print(
                f"  -> {bname:24s}@{high_budget}: lvls={dres['total_levels_completed']:2d}/{dres['total_levels_available']} "
                f"won={dres['full_games_won']} RHAE={dres['official_rhae_scorecard_score_pct']:6.4f}% "
                f"wall={dres['wall_time_sec']:.2f}s",
                flush=True,
            )
        dual_budget_results = {
            "game_ids": dual_games,
            "max_actions_per_game": high_budget,
            "rationale": "Six public games have 1x human baseline action sums strictly > 1,000 (dc22=1228, lf52=1339, m0r0=1107, re86=1255, sk48=1070, wa30=1843); max_actions=2500 verifies human-feasible regime without reading metadata.json.",
            "conditions": dual_conds,
        }

    # Load pinned DarkSnail CPU references for paired statistical tests at max_actions=1000
    pinned_refs: Dict[str, Any] = {}
    for ref_key, ref_file in (
        ("darksnail_r4_v4_cpu", "darksnail_r4_arc3_cpu_v4_summary.json"),
        ("darksnail_v030_cpu", "darksnail_v030_arc3_cpu_summary.json"),
    ):
        loaded = load_pinned_darksnail_receipt(ref_file, game_ids)
        if loaded is not None:
            pinned_refs[ref_key] = loaded

    paired_stats: Dict[str, Any] = {}
    if not args.smoke and max_actions == 1000 and "darksnail_r4_v4_cpu" in pinned_refs:
        primary_ds = pinned_refs["darksnail_r4_v4_cpu"]["per_game_aligned"]
        ds_levels = [g["levels_completed"] for g in primary_ds]
        ds_rhae = [g["official_rhae_score"] for g in primary_ds]
        for bname, bres in primary_conditions.items():
            b_levels = [g["levels_completed"] for g in bres["per_game"]]
            b_rhae = [g["official_rhae_score"] for g in bres["per_game"]]
            paired_stats[f"darksnail_r4_v4_vs_{bname}"] = {
                "levels_completed": compute_paired_stats(ds_levels, b_levels),
                "official_rhae_score": compute_paired_stats(ds_rhae, b_rhae),
            }
        if "darksnail_v030_cpu" in pinned_refs:
            v030_ds = pinned_refs["darksnail_v030_cpu"]["per_game_aligned"]
            v030_levels = [g["levels_completed"] for g in v030_ds]
            v030_rhae = [g["official_rhae_score"] for g in v030_ds]
            best_ext_name = max(
                primary_conditions.keys(),
                key=lambda k: (
                    primary_conditions[k]["official_rhae_scorecard_score_pct"],
                    primary_conditions[k]["total_levels_completed"],
                ),
            )
            best_ext = primary_conditions[best_ext_name]
            paired_stats[f"darksnail_v030_vs_best_external_{best_ext_name}"] = {
                "levels_completed": compute_paired_stats(
                    v030_levels, [g["levels_completed"] for g in best_ext["per_game"]]
                ),
                "official_rhae_score": compute_paired_stats(
                    v030_rhae, [g["official_rhae_score"] for g in best_ext["per_game"]]
                ),
            }
    elif darksnail_live_res is not None:
        ds_levels = [g["levels_completed"] for g in darksnail_live_res["per_game"]]
        ds_rhae = [g["official_rhae_score"] for g in darksnail_live_res["per_game"]]
        for bname, bres in primary_conditions.items():
            b_levels = [g["levels_completed"] for g in bres["per_game"]]
            b_rhae = [g["official_rhae_score"] for g in bres["per_game"]]
            paired_stats[f"darksnail_live_vs_{bname}"] = {
                "levels_completed": compute_paired_stats(ds_levels, b_levels),
                "official_rhae_score": compute_paired_stats(ds_rhae, b_rhae),
            }

    best_ext_key = max(
        primary_conditions.keys(),
        key=lambda k: (
            primary_conditions[k]["official_rhae_scorecard_score_pct"],
            primary_conditions[k]["total_levels_completed"],
        ),
    )
    best_ext_summary = primary_conditions[best_ext_key]

    total_wall_sec = (time.perf_counter_ns() - t_total0) / 1e9
    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_suite": "arc_agi_3_external_baselines_offline_25games",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_tier": "cpu_local_offline",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "arc_agi_version": _pkg_version("arc-agi"),
            "arcengine_version": _pkg_version("arcengine"),
            "arc_agi_dist_version": _pkg_version("arc-agi"),
            "arcengine_dist_version": _pkg_version("arcengine"),
            "arcengine_dunder_version_note": f"arcengine.__version__={getattr(arcengine, '__version__', None)!r} (stale upstream string vs dist-info {_pkg_version('arcengine')!r})",
            "numpy_version": _pkg_version("numpy"),
            "scipy_version": _pkg_version("scipy"),
            "torch_version": _pkg_version("torch"),
            "environments_source": "data/arc_agi_3_environments",
            "game_manifest": manifest,
        },
        "protocol": {
            "operation_mode": "OperationMode.OFFLINE",
            "smoke_mode": bool(args.smoke),
            "max_actions_per_game": int(max_actions),
            "seed_schedule": f"per_game_seed = {args.seed} + game_index",
            "include_undo_action7": bool(args.include_undo),
            "reset_counting_rule": "Every GameAction.RESET (full_reset=False) increments both resets_taken and actions_taken by 1, verified against arc_agi.scorecard.Card; single run per game enforced.",
            "rhae_formula_installed_sdk": "arc-agi 0.9.9 scorecard.py: per_level = min(115.0, 100*(h_k/a_k)^2), linearly level-weighted w_k=k, env_score = min(weighted_avg, 100*sum_{completed} k / sum_{all} k), unweighted mean across games, no 5x zeroing cutoff.",
            "zero_leakage_rules": [
                "Zero imports from darksnail.arc3 solver modules in external baselines",
                "Zero game-ID branching or metadata.json inspection at runtime",
                "Zero env._game cloning or simulator lookahead",
            ],
        },
        "results": {
            "primary_budget_conditions": primary_conditions,
            "darksnail_live_verification": darksnail_live_res,
            "darksnail_pinned_references": pinned_refs,
            "dual_budget_human_feasible_6games": dual_budget_results,
            "published_literature_anchors": PUBLISHED_ARC3_LITERATURE_ANCHORS,
        },
        "paired_statistics": paired_stats,
        "summary": {
            "num_games": len(game_ids),
            "total_levels": manifest["total_levels"],
            "max_actions_per_game": int(max_actions),
            "best_external_baseline": best_ext_key,
            "best_external_levels_completed": best_ext_summary["total_levels_completed"],
            "best_external_level_completion_pct": best_ext_summary["level_completion_rate_pct"],
            "best_external_rhae_pct": best_ext_summary["official_rhae_scorecard_score_pct"],
            "darksnail_r4_v4_levels_completed": (
                pinned_refs["darksnail_r4_v4_cpu"]["total_levels_completed"]
                if "darksnail_r4_v4_cpu" in pinned_refs
                else None
            ),
            "darksnail_r4_v4_rhae_pct": (
                pinned_refs["darksnail_r4_v4_cpu"]["official_rhae_scorecard_score_pct"]
                if "darksnail_r4_v4_cpu" in pinned_refs
                else None
            ),
            "total_wall_time_sec": round(total_wall_sec, 3),
        },
    }

    if not args.no_write:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"\nSaved ARC-AGI-3 external baseline receipt to {args.output}", flush=True)

    print("\n| Condition | Levels | Level % | Games>=1 | Won | Official RHAE (%) | Wall (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for bname, c in primary_conditions.items():
        print(
            f"| `{bname}` | {c['total_levels_completed']}/{c['total_levels_available']} "
            f"| {c['level_completion_rate_pct']:.2f}% "
            f"| {c['games_with_at_least_1_level_completed']}/{c['num_games']} "
            f"| {c['full_games_won']}/{c['num_games']} "
            f"| {c['official_rhae_scorecard_score_pct']:.4f}% "
            f"| {c['wall_time_sec']:.2f} |"
        )
    if darksnail_live_res is not None:
        c = darksnail_live_res
        print(
            f"| `{c['condition']}` | {c['total_levels_completed']}/{c['total_levels_available']} "
            f"| {c['level_completion_rate_pct']:.2f}% "
            f"| {c['games_with_at_least_1_level_completed']}/{c['num_games']} "
            f"| {c['full_games_won']}/{c['num_games']} "
            f"| {c['official_rhae_scorecard_score_pct']:.4f}% "
            f"| {c['wall_time_sec']:.2f} |"
        )
    for rkey, r in pinned_refs.items():
        if not args.smoke and max_actions == r["max_actions_per_game"]:
            print(
                f"| `{rkey}` (pinned) | {r['total_levels_completed']}/{r['total_levels_available']} "
                f"| {r['level_completion_rate_pct']:.2f}% "
                f"| {r['games_with_at_least_1_level_completed']}/{r['num_games']} "
                f"| {r['full_games_won']}/{r['num_games']} "
                f"| {r['official_rhae_scorecard_score_pct']:.4f}% "
                f"| {r['wall_time_sec']} |"
            )

    return receipt


if __name__ == "__main__":
    main()
