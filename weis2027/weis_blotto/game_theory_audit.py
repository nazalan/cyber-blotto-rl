"""Exploratory game-theoretic extensions; original frozen protocol unchanged.

Usage (from weis2027):
    python -m weis_blotto.game_theory_audit self-test
    python -m weis_blotto.game_theory_audit configs
    python -m weis_blotto.game_theory_audit stage --data data/2025_2026.csv \
        --output results/game_stage --workers 4
    python -m weis_blotto.game_theory_audit stage --data data/2025_2026.csv \
        --output results/game_double_oracle --stride 7 --double-oracle --workers 4
    python -m weis_blotto.game_theory_audit information \
        --input results/game_information/daily.csv --output results/game_information/analysis

The stage audit is a full-information, zero-switching-cost, cold-history
benchmark. It is not a Bayesian or dynamic Nash equilibrium. Each date
is a separate fixed simultaneous game. Deviations range over all integer
allocations, not just the ten templates. The double-oracle solver gives
a certified bracket even when stopped before the requested tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from filelock import FileLock

from .data import read_data, sha256
from .game import History, REGIMES, candidates, days_from_data, make_view, solve


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def matrix(a, d, weights, failure):
    return (1 - failure) * np.einsum("ijk,k->ij", a[:, None, :] > d[None, :, :], weights)


def allocate_dp(scores, budget, maximize):
    """Exact separable integer resource allocation, O(n * B**2).
    scores[i, x] is contribution of allocating x units to field i.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 2 or s.shape[1] != budget + 1 or not np.isfinite(s).all():
        raise ValueError("Invalid resource allocation scores")
    values = s if maximize else -s
    n = len(s)
    dp = np.full((n + 1, budget + 1), -np.inf)
    choose = np.zeros((n + 1, budget + 1), dtype=int)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for remaining in range(budget + 1):
            xs = np.arange(remaining + 1)
            options = dp[i - 1, remaining - xs] + values[i - 1, xs]
            best = int(np.argmax(options))
            dp[i, remaining] = options[best]
            choose[i, remaining] = best
    allocation = np.zeros(n, dtype=int)
    remaining = budget
    for i in range(n, 0, -1):
        allocation[i - 1] = choose[i, remaining]
        remaining -= allocation[i - 1]
    if remaining != 0:
        raise RuntimeError("DP returned an infeasible allocation")
    return allocation, float(s[np.arange(n), allocation].sum())


def best_response(opponent, probs, budget, weights, failure, role):
    """Complete integer allocation best response to an opponent mixture."""
    n = len(weights)
    x = np.arange(budget + 1)
    if role == 0:
        # A wins strictly if a_i > d_i.
        win = x[None, None, :] > opponent[:, :, None]
    else:
        # D minimizes the attacker's loss index, with ties favoring D.
        win = opponent[:, :, None] > x[None, None, :]
    scores = (1 - failure) * weights[:, None] * np.einsum("s,six->ix", probs, win)
    return allocate_dp(scores, budget, maximize=role == 0)


def stage_stats(a, d, weights, failure, ba, bd):
    m = matrix(a, d, weights, failure)
    p, q = solve(m)
    value = float(p @ m @ q)
    ar, upper = best_response(d, q, ba, weights, failure, 0)
    dr, lower = best_response(a, p, bd, weights, failure, 1)
    # Verify both DP objective values against the literal game payoff.
    if abs(upper - float(matrix(ar[None, :], d, weights, failure)[0] @ q)) > 1e-8:
        raise RuntimeError("Attacker DP objective mismatch")
    if abs(lower - float(p @ matrix(a, dr[None, :], weights, failure)[:, 0])) > 1e-8:
        raise RuntimeError("Defender DP objective mismatch")
    if lower > value + 1e-7 or value > upper + 1e-7:
        raise RuntimeError("Invalid full-game bracket")
    return dict(value=value, lower=lower, upper=upper,
                gap=max(0.0, upper - lower),
                attacker_gap=max(0.0, upper - value),
                defender_gap=max(0.0, value - lower),
                restricted_gap=max(0.0, float(np.max(m @ q) - np.min(p @ m))),
                attacker_support=int(np.sum(p > 1e-8)),
                defender_support=int(np.sum(q > 1e-8))), ar, dr


def solve_full(a, d, weights, failure, ba, bd, tol, max_iterations):
    """Double oracle with exact integer best responses and certified bound.
    Cap counts restricted master solves (including the initial solve).
    """
    for iteration in range(1, max_iterations + 1):
        stats, ar, dr = stage_stats(a, d, weights, failure, ba, bd)
        if stats["gap"] <= tol:
            status = "certified"
            break
        if iteration == max_iterations:
            status = "iteration_limit"
            break
        add_a = not np.any(np.all(a == ar, axis=1))
        add_d = not np.any(np.all(d == dr, axis=1))
        if not (add_a or add_d):
            status = "stalled_numerical"
            break
        if add_a:
            a = np.vstack([a, ar])
        if add_d:
            d = np.vstack([d, dr])
    return {**stats, "iterations": iteration, "status": status,
            "a_pool_size": len(a), "d_pool_size": len(d)}


def stage_case(task):
    day, n, ba, bd, failure, full, tol, max_iterations = task
    # Fresh history on each date, full information on both sides, zero costs.
    a, d = [
        np.unique(candidates(make_view(day, History(), role, REGIMES["R0"],
                                       (ba, bd), failure, (0.0, 0.0))), axis=0)
        for role in (0, 1)
    ]
    baseline, _, _ = stage_stats(a, d, day.weights, failure, ba, bd)
    row = dict(date=str(day.date.date()), model=day.model, n_fields=n,
               budget_a=ba, budget_d=bd, failure=failure,
               template_a_count=len(a), template_d_count=len(d),
               **{"template_" + k: v for k, v in baseline.items()})
    if full:
        result = solve_full(a, d, day.weights, failure, ba, bd, tol, max_iterations)
        # Intersect valid brackets; never claim an uncertified value is exact.
        result["lower"] = max(result["lower"], baseline["lower"])
        result["upper"] = min(result["upper"], baseline["upper"])
        if result["lower"] > result["upper"] + 1e-7:
            raise RuntimeError("Inconsistent full-game value bounds")
        result["value_bracket_width"] = max(0.0, result["upper"] - result["lower"])
        row.update({"full_" + k: v for k, v in result.items()})
    return row


def stage(args):
    if min(args.fields) < 2 or min(args.attacker_budget, *args.defender_budgets) < 1:
        raise ValueError("Invalid field counts or budgets")
    if not (0 <= args.failure <= 1 and args.tolerance > 0):
        raise ValueError("Invalid failure or tolerance")
    if min(args.stride, args.workers, args.max_iterations) < 1:
        raise ValueError("Stride/workers/max-iterations must be positive")
    if len(set(args.fields)) != len(args.fields) or len(set(args.defender_budgets)) != len(args.defender_budgets):
        raise ValueError("Duplicate grid values")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".stage.lock"), timeout=0):
        data = read_data(args.data)
        if data.source.astype(str).str.startswith("legacy").any():
            raise ValueError("Use the continuous 2025_2026 dataset, not the legacy input")
        manifest = dict(data_sha256=sha256(args.data), audit_sha256=sha256(Path(__file__)),
                        start=args.start, end=args.end, fields=args.fields,
                        attacker_budget=args.attacker_budget, defender_budgets=args.defender_budgets,
                        failure=args.failure, stride=args.stride, double_oracle=args.double_oracle,
                        tolerance=args.tolerance, max_iterations=args.max_iterations,
                        scope="full information fixed stage; no switching costs or history",
                        analysis="exploratory follow-up after the original test")
        mp = out / "manifest.json"
        if mp.exists() and json.loads(mp.read_text()) != manifest:
            raise ValueError("Output belongs to a different stage audit. Use a new directory.")
        atomic_json(mp, manifest)
        cases = out / "cases"
        cases.mkdir(exist_ok=True)
        tasks = []
        paths = []
        for n in args.fields:
            days, _ = days_from_data(data, n)
            selected = [d for d in days if pd.Timestamp(args.start) <= d.date <= pd.Timestamp(args.end)]
            expected_dates = pd.date_range(args.start, args.end, freq="D")
            if [x.date for x in selected] != list(expected_dates):
                raise ValueError("Requested evaluation interval is incomplete")
            for day, bd in itertools.product(selected[::args.stride], args.defender_budgets):
                task = (day, n, args.attacker_budget, bd, args.failure,
                        args.double_oracle, args.tolerance, args.max_iterations)
                key = f"{day.date.date()}_n{n}_a{args.attacker_budget}_d{bd}.json"
                tasks.append(task)
                paths.append(cases / key)
        pending = [(t, p) for t, p in zip(tasks, paths) if not p.exists()]
        done = len(tasks) - len(pending)
        print(f"{done}/{len(tasks)} stages complete", flush=True)
        if pending:
            # Spawn fresh child processes to avoid forked solver thread state.
            import multiprocessing as mp_ctx
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=mp_ctx.get_context("spawn")) as pool:
                results = pool.map(stage_case, (t for t, _ in pending), chunksize=1)
                for row, (_, path) in zip(results, pending):
                    atomic_json(path, row)
                    done += 1
                    if done % 10 == 0 or done == len(tasks):
                        print(f"[{done}/{len(tasks)}] stages complete", flush=True)
        df = pd.DataFrame([json.loads(p.read_text()) for p in paths]).sort_values(
            ["n_fields", "budget_d", "date"])
        df.to_csv(out / "daily_stage.csv", index=False)
        df["template_exploitable"] = df.template_gap > args.tolerance
        cols = ["template_value", "template_gap", "template_attacker_gap",
                "template_defender_gap", "template_exploitable", "template_restricted_gap"]
        if args.double_oracle:
            df["full_certified"] = df.full_status == "certified"
            cols += ["full_value_bracket_width", "full_gap", "full_lower", "full_upper",
                     "full_certified", "full_iterations"]
        summary = df.groupby(["n_fields", "budget_a", "budget_d"])[cols].mean().reset_index()
        summary["dates"] = df.groupby(["n_fields", "budget_a", "budget_d"]).size().to_numpy()
        summary.to_csv(out / "stage_summary.csv", index=False)
        print(summary.to_string(index=False), flush=True)
        print("Saved", out, flush=True)


def configs(output):
    """Two complementary frozen-policy replays; never overwrite old configs."""
    output.mkdir(parents=True, exist_ok=True)
    common = dict(n_fields=[10, 20], budgets=[[20, 20], [20, 35]],
                  failure=[0.1], switching=[[0, 0], [0, 0.05]],
                  train_interactions=[1], eval_interactions=1,
                  train_end="2025-12-31", validation_end="2026-04-30",
                  seeds=list(range(1, 21)), gamma=0.5,
                  save_models=False, save_field_exposure=False)
    grid = {
        "test_game_cross.json": dict(common, regimes=["R0", "R2", "R3", "R4"],
            matches=["oracle/oracle", "dqn/dqn", "dqn/oracle", "oracle/dqn",
                     "local_lp/local_lp", "bandit/bandit", "mixed/dqn"]),
        "test_game_information.json": dict(common, n_fields=[10], budgets=[[20, 20]],
            switching=[[0, 0.05]], regimes=list(REGIMES),
            matches=["mixed/dqn", "dqn/mixed", "mixed/proportional",
                     "proportional/mixed", "dqn/dqn", "local_lp/local_lp"])
    }
    for name, cfg in grid.items():
        path = output / name
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise ValueError(f"Will not overwrite existing different file: {path}")
        atomic_json(path, cfg)
        cases = int(np.prod([len(cfg[k]) for k in ("n_fields", "budgets", "regimes",
                            "switching", "failure", "train_interactions", "seeds")]))
        print(f"{path}: {cases} cases, {len(cfg['matches'])} matchups")


def information(args):
    """Paired value of each player's own information, fixed other policy.
    Only compare a player's net utility with the opponent's regime held fixed.
    """
    from .analysis import interval
    from .experiment import CASE_COLUMNS
    df = pd.read_csv(args.input, dtype={"date": str})
    keys = CASE_COLUMNS + ["phase", "eval_interactions", "match"]
    rng = np.random.default_rng(2029)
    rows = []
    designs = [
        (0, "R0", "R5", "attacker EPSS | defender EPSS"),
        (0, "R2", "R6", "attacker EPSS | no defender EPSS"),
        (0, "R7", "R0", "attacker history | both EPSS"),
        (1, "R0", "R2", "defender EPSS | attacker EPSS"),
        (1, "R5", "R6", "defender EPSS | no attacker EPSS"),
        (1, "R3", "R4", "defender EPSS | attacker EPSS and defender history"),
        (1, "R3", "R0", "defender history | both EPSS"),
        (1, "R1", "R5", "defender history | no attacker EPSS"),
        (1, "R4", "R2", "defender history | no defender EPSS"),
    ]
    for key, part in df.groupby(keys, sort=True):
        base = dict(zip(keys, key))
        a, d = base["match"].split("/")
        for role, more, less, label in designs:
            if (role == 0 and d != "mixed") or (role == 1 and a != "mixed"):
                continue
            metric = ["attacker_net", "defender_net"][role]
            left = part[part.regime == more][["date", "seed", metric]]
            right = part[part.regime == less][["date", "seed", metric]]
            if left.empty or right.empty:
                continue
            z = left.merge(right, on=["date", "seed"], suffixes=("_more", "_less"),
                           validate="one_to_one")
            if len(z) != len(left) or len(z) != len(right):
                raise ValueError("Incomplete paired information panel")
            z["delta"] = z[metric+"_more"] - z[metric+"_less"]
            mean, lo, hi, days, seeds = interval(z, "delta", 2000, 14, rng)
            rows.append(dict(**base, role="attacker" if role == 0 else "defender",
                             contrast=label, more=more, less=less, metric=metric,
                             difference=mean, ci_low=lo, ci_high=hi, days=days, seeds=seeds))
    if not rows:
        raise ValueError("No matching unilateral comparisons")
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "unilateral_information.csv", index=False)
    print("Saved", args.output / "unilateral_information.csv")


def self_test():
    from math import comb
    # Enumerate tiny games only; production algorithm uses dynamic programming.
    def allocations(n, budget):
        if n == 1:
            yield (budget,)
        else:
            for x in range(budget + 1):
                for tail in allocations(n - 1, budget - x):
                    yield (x, *tail)
    ba, bd = 3, 4
    a = np.array(list(allocations(3, ba)))
    d = np.array(list(allocations(3, bd)))
    assert len(a) == comb(ba + 2, 2) and len(d) == comb(bd + 2, 2)
    w = np.array([0.55, 0.30, 0.15])
    m = matrix(a, d, w, 0.1)
    rng = np.random.default_rng(17)
    for _ in range(20):
        p = rng.dirichlet(np.ones(len(a)))
        q = rng.dirichlet(np.ones(len(d)))
        ar, upper = best_response(d, q, ba, w, 0.1, 0)
        dr, lower = best_response(a, p, bd, w, 0.1, 1)
        assert ar.sum() == ba and dr.sum() == bd
        assert np.isclose(upper, np.max(m @ q))
        assert np.isclose(lower, np.min(p @ m))
    p, q = solve(m)
    exact = float(p @ m @ q)
    result = solve_full(a[[0, -1]], d[[0, -1]], w, 0.1, ba, bd, 1e-7, 100)
    assert result["status"] == "certified"
    assert result["lower"] - 1e-7 <= exact <= result["upper"] + 1e-7
    print("PASS: integer best responses match brute force; double oracle matches full LP.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("self-test")
    p = cmd.add_parser("configs")
    p.add_argument("--output", type=Path, default=Path("configs"))
    p = cmd.add_parser("stage")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", default="2026-05-01")
    p.add_argument("--end", default="2026-12-26")
    p.add_argument("--fields", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--attacker-budget", type=int, default=20)
    p.add_argument("--defender-budgets", type=int, nargs="+", default=[20, 35])
    p.add_argument("--failure", type=float, default=0.1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--double-oracle", action="store_true")
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.add_argument("--max-iterations", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p = cmd.add_parser("information")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "self-test":
        self_test()
    elif a.command == "configs":
        configs(a.output)
    elif a.command == "stage":
        stage(a)
    elif a.command == "information":
        information(a)


if __name__ == "__main__":
    main()
