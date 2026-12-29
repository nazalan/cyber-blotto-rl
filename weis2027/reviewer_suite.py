"""Final reviewer follow-ups (exploratory; original protocol unchanged).

Run from weis2027, after game_cross is COMPLETE:
    python reviewer_suite.py self-test
    python reviewer_suite.py plan
    python -u reviewer_suite.py run --workers 4

Select individual groups with --only. The optional conservative group is
not included by default: it may lack a complete calendar/roster.
No changes to weis_blotto implementation or its old output directories.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from filelock import FileLock

from weis_blotto.data import read_data, sha256
from weis_blotto.game import (ACTIONS, History, REGIMES, candidates, days_from_data,
                              make_view, payoff_matrices, turnover)
from weis_blotto.experiment import CASE_COLUMNS, draw, seed_for
from weis_blotto.game_theory_audit import allocate_dp, atomic_json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/2025_2026.csv"
GROUPS = ("replay", "hyperparameters", "aggregation", "criticality", "fixed-budget",
          "field-count", "conservative")
DEFAULT_GROUPS = GROUPS[:-1]
KEYS = CASE_COLUMNS + ["regime", "match", "seed", "phase", "eval_interactions"]
MATCHES = ["oracle/oracle", "dqn/dqn", "dqn/oracle", "oracle/dqn", "mixed/dqn"]


def configurations():
    core = json.loads((ROOT / "configs/test_core.json").read_text())
    core["save_field_exposure"] = False
    core["save_models"] = False
    # Matched defender policies, kept on the original final settings.
    compact = dict(core, matches=["mixed/dqn", "mixed/bandit", "mixed/proportional",
                                  "mixed/local_lp"])
    hyper = dict(core, n_fields=[10], budgets=[[20, 20]], seeds=list(range(1, 11)),
                 matches=["mixed/dqn", "dqn/mixed", "mixed/bandit", "bandit/mixed",
                          "dqn/dqn", "bandit/bandit"])
    variants = {
        "reference": dict(lr=.001, alpha=.1, epsilon_start=.5, epsilon_end=.05),
        "lr_low": dict(lr=.0003), "lr_high": dict(lr=.003),
        "alpha_low": dict(alpha=.05), "alpha_high": dict(alpha=.2),
        "epsilon_low": dict(epsilon_start=.2, epsilon_end=.02),
        "epsilon_high": dict(epsilon_start=.8, epsilon_end=.1),
    }
    jobs = []
    for name, changes in variants.items():
        jobs.append(("hyperparameters", "review_hp_" + name, "validation", DATA,
                     dict(hyper, **{**variants["reference"], **changes})))
    jobs.append(("aggregation", "review_mean", "test", ROOT / "data/review_mean.csv", compact))
    for label in ("moderate", "strong"):
        jobs.append(("criticality", f"review_criticality_{label}", "test",
                     ROOT / f"data/review_criticality_{label}.csv",
                     dict(compact, n_fields=[10], regimes=["R0", "R2"])))
    # Replicate the original total-budget design, adding dense samples near balance.
    budgets = [[a, 60-a] for a in sorted(set(range(10, 51, 5)) | set(range(25, 36)))]
    fixed = dict(core, n_fields=[10], budgets=budgets,
                 regimes=["R0", "R1", "R2", "R3"], switching=[[0, 0]],
                 matches=["oracle/oracle", "dqn/dqn", "bandit/bandit",
                          "mixed/dqn", "mixed/proportional"])
    jobs.append(("fixed-budget", "review_fixed_budget", "test", DATA, fixed))
    # Original 3/7/15-field counts missing from the completed 5/10/20 grid.
    jobs.append(("field-count", "review_original_fields", "test", DATA,
                 dict(fixed, n_fields=[3, 5, 7, 15, 20],
                      budgets=[[20, 40], [30, 30], [40, 20]],
                      regimes=["R0", "R2"])))
    jobs.append(("conservative", "review_conservative", "test",
                 ROOT / "data/review_conservative.csv",
                 dict(compact, n_fields=[10], regimes=["R0","R2"])))
    return jobs


def count_cases(cfg):
    return int(np.prod([len(cfg[k]) for k in ("n_fields", "budgets", "regimes", "failure",
                        "switching", "train_interactions", "seeds")]))


def plan():
    rows = []
    for group, name, phase, data, cfg in configurations():
        rows.append(dict(group=group, job=name, phase=phase, cases=count_cases(cfg),
                         matchups=len(cfg["matches"])))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("Default total:", df[df.group.isin(DEFAULT_GROUPS)].cases.sum(),
          "seed/configuration cases (not independent replications)")
    print("Replay: no training, every seventh test date after replaying daily history.")


def write_config(name, cfg):
    f = ROOT / "configs" / (name + ".json")
    if f.exists() and json.loads(f.read_text()) != cfg:
        raise ValueError(f"Different configuration already exists: {f}")
    if not f.exists():
        atomic_json(f, cfg)
    return f


def command(label, args):
    log = ROOT / "logs" / (label + ".log")
    log.parent.mkdir(exist_ok=True)
    print("Running:", " ".join(map(str, args)), flush=True)
    with log.open("a", encoding="utf-8") as f:
        f.write("\n--- " + " ".join(map(str, args)) + " ---\n")
        with subprocess.Popen([str(x) for x in args], cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            code = proc.wait()
        if code:
            raise RuntimeError(f"{label} exited with code {code}; see {log}")


def weighted_data(path, label):
    # Fixed pseudonymous asset profiles, NOT real organizational criticalities.
    # Account for the corpus's lack of observed asset weights honestly.
    scale = {"moderate": 2.0, "strong": 4.0}[label]
    original = read_data(DATA)
    ids = sorted(original.field.unique())
    # Same fixed ranking, independent of any payoff/results, across two strengths.
    levels = {x: [-1, 0, 1][int(hashlib.sha256(
        ("weis-review-profile-2026:" + x).encode()).hexdigest()[:12], 16) % 3] for x in ids}
    weights = {x: scale ** levels[x] for x in ids}
    original["severity"] *= original.field.map(weights)
    original["risk"] *= original.field.map(weights)
    meta = dict(source="hypothetical fixed public pseudonym weight profile",
                base_sha256=sha256(DATA), label=label, weights=weights,
                warning="Sensitivity only; not observed asset importance.")
    mp = path.with_suffix(".manifest.json")
    if path.exists() or mp.exists():
        if not (path.exists() and mp.exists()):
            raise ValueError(f"Incomplete weighted dataset {path}; inspect before rerun")
        existing = json.loads(mp.read_text())
        if existing != {**meta, "sha256": sha256(path)}:
            raise ValueError(f"Unexpected weighted data or manifest: {path}")
        return
    original.to_csv(path, index=False, date_format="%Y-%m-%d")
    atomic_json(mp, {**meta, "sha256": sha256(path)})


def prepare_data(group, path):
    if group == "criticality":
        weighted_data(path, path.stem.rsplit("_", 1)[-1])
    elif group in ("aggregation", "conservative"):
        orig = json.loads(DATA.with_suffix(".manifest.json").read_text())
        if not path.exists():
            cmd = [sys.executable, "-u", "-m", "weis_blotto", "prepare",
                   "--start", "2025-01-01", "--end", "2026-12-26",
                   "--window", "30", "--top", "30", "--cache", str(ROOT / "cache"),
                   "--output", str(path)]
            if group == "aggregation":
                cmd += ["--aggregation", "mean"]
            else:
                cmd += ["--conservative"]
            command("prepare_" + path.stem, cmd)
        meta = json.loads(path.with_suffix(".manifest.json").read_text())
        if meta["sha256"] != sha256(path):
            raise ValueError("Derived dataset hash mismatch")
        if (meta["start"], meta["end"], meta["window"], meta["max_fields"]) != (
                "2025-01-01", "2026-12-26", 30, 30):
            raise ValueError("Unexpected derived dataset design")
        if meta["aggregation"] != ("mean" if group == "aggregation" else "sum"):
            raise ValueError("Unexpected derived aggregation")
        if meta["conservative_subset"] != (group == "conservative"):
            raise ValueError("Unexpected conservative filter")
        # No silently updated NVD/EPSS snapshots between the baseline and sensitivity.
        if meta["nvd_cache_files"] != orig["nvd_cache_files"]:
            raise ValueError("NVD snapshots differ from original; inspect cache")
        a = {x["date"]: x["epss_sha256"] for x in orig["daily"]}
        b = {x["date"]: x["epss_sha256"] for x in meta["daily"]}
        if a != b:
            raise ValueError("EPSS snapshots differ from original")
        if group == "aggregation":
            base, new = read_data(DATA), read_data(path)
            cols = ["date", "field", "count", "model"]
            if not base[cols].reset_index(drop=True).equals(new[cols].reset_index(drop=True)):
                raise ValueError("Mean aggregation changed the public roster")


def full_best_response(opponent, probs, view, weights, failure, role):
    """Exact BR for the single stage, including the player's separable movement cost.
    The fixed freed-capacity and opponent cost terms do not change the argmax.
    """
    budget = view.budget
    x = np.arange(budget + 1)
    if role == 0:
        won = x[None, None, :] > opponent[:, :, None]
    else:
        won = opponent[:, :, None] > x[None, None, :]
    scores = (1-failure) * weights[:, None] * np.einsum("s,six->ix", probs, won)
    if view.has_previous:
        c = view.switching * abs(x[None, :] - view.own_prev[:, None]) / (2 * budget)
        scores = scores - c if role == 0 else scores + c
    allocation, _ = allocate_dp(scores, budget, maximize=role == 0)
    return allocation[None, :]


def replay_task(task):
    key, records, days, decay, stride = task
    base = dict(zip(KEYS, key))
    n = base["n_fields"]
    budget = (base["budget_a"], base["budget_d"])
    fail = base["failure"]
    switching = (base["switch_a"], base["switch_d"])
    regime = REGIMES[base["regime"]]
    seed = int(base["seed"])
    records = records.sort_values("date")
    expected = [str(d.date.date()) for d in days]
    if records.date.tolist() != expected or len(records) != len(expected):
        raise ValueError(f"Missing/duplicate/unexpected replay dates: {key}")
    rngs = [np.random.default_rng(seed_for(seed, r, 11)) for r in (0, 1)]
    history = History()
    result = []
    for i, (day, row) in enumerate(zip(days, records.itertuples(index=False))):
        views = [make_view(day, history, r, regime, budget, fail, switching) for r in (0, 1)]
        a, d = [candidates(v) for v in views]
        ca, cd = [turnover(pool, view) * cost for pool, view, cost in
                  zip((a, d), views, switching)]
        p = np.array([getattr(row, "a_" + name) for name in ACTIONS])
        q = np.array([getattr(row, "d_" + name) for name in ACTIONS])
        if min(p.min(), q.min()) < -1e-10 or abs(p.sum()-1)>1e-9 or abs(q.sum()-1)>1e-9:
            raise ValueError("Invalid recorded policy distribution")
        gross, _, _, m, _ = payoff_matrices(a, d, day.weights, fail, ca, cd)
        value = float(p @ m @ q)
        restr_a = float(np.max(m @ q) - value)
        restr_d = float(value - np.min(p @ m))
        # Verify trajectories against the original stored expected values before using them.
        err = max(abs(float(p @ gross @ q) - row.gross_loss),
                  abs(float(p @ gross @ q + q @ cd) - row.defender_cost),
                  abs(float(p @ gross @ q - p @ ca) - row.attacker_net),
                  abs(restr_a - row.attacker_stage_gap),
                  abs(restr_d - row.defender_stage_gap))
        if err > 1e-7:
            raise ValueError(f"Replay mismatch {err:g} on {row.date} {key}")
        if i % stride == 0:
            ar = full_best_response(d, q, views[0], day.weights, fail, 0)
            dr = full_best_response(a, p, views[1], day.weights, fail, 1)
            arc = turnover(ar, views[0])*switching[0]
            drc = turnover(dr, views[1])*switching[1]
            upper = float(payoff_matrices(ar, d, day.weights, fail, arc, cd)[3][0] @ q)
            lower = float(p @ payoff_matrices(a, dr, day.weights, fail, ca, drc)[3][:,0])
            if upper < value + restr_a - 1e-7 or lower > value-restr_d+1e-7:
                raise RuntimeError("Full best response weaker than restricted best response")
            result.append(dict(**base, date=row.date, model=row.model, stage_value=value,
                  restricted_attacker_gap=max(0., restr_a), restricted_defender_gap=max(0., restr_d),
                  restricted_gap=max(0., restr_a+restr_d), full_attacker_gap=max(0., upper-value),
                  full_defender_gap=max(0., value-lower), full_gap=max(0., upper-lower),
                  additional_gap=max(0., upper-lower-restr_a-restr_d), replay_residual=err))
        # Reconstruct the DAILY trajectory, including dates not sampled for full BR.
        ai, di = draw(p,rngs[0]), draw(q,rngs[1])
        history.update(day.fields, a[ai], d[di], decay)
    return result


def replay(workers):
    from weis_blotto.analysis import interval
    inp = ROOT / "results/game_cross"
    md = json.loads((inp / "manifest.json").read_text())
    if md["data_sha256"] != sha256(DATA) or md["phase"] != "test":
        raise ValueError("Unexpected game_cross data/phase")
    if md["config"]["eval_interactions"] != 1:
        raise ValueError("Replay requires one decision per day")
    out = ROOT / "results/review_full_policy_gap"
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".replay.lock"), timeout=0):
        cols = KEYS+["date","model","gross_loss","defender_cost","attacker_net",
                     "attacker_stage_gap","defender_stage_gap"] + [
                     r+"_"+name for r in ("a","d") for name in ACTIONS]
        df = pd.read_csv(inp / "daily.csv", usecols=cols, dtype={"date":str})
        df = df[(df.n_fields == 10)&(df.budget_a == 20)&df.budget_d.isin([20,35])&
                (df.switch_a == 0)&(df.switch_d == .05)&(df.failure == .1)&
                (df.train_interactions == 1)&df.regime.isin(["R0","R2","R3","R4"])&
                df.match.isin(MATCHES)]
        expected_groups = set(itertools.product([20,35], ["R0","R2","R3","R4"],
                                                  MATCHES, range(1,21)))
        actual_groups = set(df[["budget_d","regime","match","seed"]].itertuples(index=False, name=None))
        if actual_groups != expected_groups:
            raise ValueError("Expected replay configurations incomplete")
        days, _ = days_from_data(read_data(DATA), 10)
        days = [d for d in days if pd.Timestamp("2026-05-01") <= d.date <= pd.Timestamp("2026-12-26")]
        assert len(days) == 240
        manifest = dict(source_manifest_sha256=sha256(inp/"manifest.json"),
                        input_sha256=sha256(inp/"daily.csv"), data_sha256=sha256(DATA),
                        code_sha256=sha256(Path(__file__)), stride=7,
                        interpretation="privileged conditional one-stage full-integer deviations; not dynamic equilibrium")
        mp = out / "manifest.json"
        if mp.exists() and json.loads(mp.read_text()) != manifest:
            raise ValueError("Output comes from different replay")
        atomic_json(mp, manifest)
        cases = out / "cases"
        cases.mkdir(exist_ok=True)
        pending=[]
        paths=[]
        for key, records in df.groupby(KEYS, sort=True):
            token=hashlib.sha256(repr(key).encode()).hexdigest()[:20]
            path=cases/(token+".csv")
            paths.append(path)
            if not path.exists():
                pending.append(((key,records,days,md["config"]["history_decay"],7),path))
        done=len(paths)-len(pending)
        print(f"Replay groups {done}/{len(paths)}",flush=True)
        if pending:
            import multiprocessing as mp_ctx
            with ProcessPoolExecutor(max_workers=workers,
                                      mp_context=mp_ctx.get_context("spawn")) as pool:
                for rows, (_,path) in zip(pool.map(replay_task,(t for t,_ in pending)),pending):
                    tmp=path.with_suffix(".csv.tmp")
                    pd.DataFrame(rows).to_csv(tmp,index=False)
                    tmp.replace(path)
                    done+=1
                    if done%10==0 or done==len(paths):
                        print(f"Replay {done}/{len(paths)}",flush=True)
        d=pd.concat([pd.read_csv(x,dtype={"date":str}) for x in paths],ignore_index=True)
        d.to_csv(out/"daily_gap.csv",index=False)
        rng=np.random.default_rng(2029)
        rows=[]
        for key, part in d.groupby([k for k in KEYS if k!="seed"],sort=True):
            base=dict(zip([k for k in KEYS if k!="seed"],key))
            for metric in ("restricted_gap","full_gap","additional_gap","full_attacker_gap","full_defender_gap"):
                # 2 consecutive weekly samples correspond to 14 calendar days.
                mean,lo,hi,nd,ns=interval(part,metric,2000,2,rng)
                rows.append(dict(**base,metric=metric,mean=mean,ci_low=lo,ci_high=hi,days=nd,seeds=ns))
        pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
        print("Saved full-policy gaps:",out,flush=True)


def self_test():
    from weis_blotto.game_theory_audit import self_test as prior_self_test
    from weis_blotto.game import Day
    prior_self_test()
    day=Day(pd.Timestamp("2026-01-01"),("a","b","c"),np.array([.5,.4,.1]),
            np.array([.6,.3,.1]),np.ones(3),"synthetic","synthetic")
    hist=History()
    hist.update(day.fields,np.array([2,0,1]),np.array([0,2,2]),.8)
    va,vd=[make_view(day,hist,r,REGIMES["R0"],(3,4),.1,(.07,.15)) for r in (0,1)]
    def all_alloc(b):
        return np.array([(i,j,b-i-j) for i in range(b+1) for j in range(b-i+1)])
    a,d=all_alloc(3),all_alloc(4)
    ca,cd=turnover(a,va)*va.switching,turnover(d,vd)*vd.switching
    m=payoff_matrices(a,d,day.weights,.1,ca,cd)[3]
    rng=np.random.default_rng(112)
    for _ in range(10):
        p,q=rng.dirichlet(np.ones(len(a))),rng.dirichlet(np.ones(len(d)))
        ar=full_best_response(d,q,va,day.weights,.1,0)
        dr=full_best_response(a,p,vd,day.weights,.1,1)
        ai=np.where(np.all(a==ar,axis=1))[0][0]
        di=np.where(np.all(d==dr,axis=1))[0][0]
        assert np.isclose((m@q)[ai],np.max(m@q))
        assert np.isclose((p@m)[di],np.min(p@m))
    print("PASS: exact full-action best responses including switching cost.")


def run(groups, workers):
    if "replay" in groups:
        replay(workers)
    for group,name,phase,data,cfg in configurations():
        if group not in groups:
            continue
        prepare_data(group,data)
        config=write_config(name,cfg)
        out=ROOT/"results"/name
        command(name,[sys.executable,"-u","-m","weis_blotto","run","--data",data,
                      "--config",config,"--phase",phase,"--output",out,
                      "--workers",str(workers)])
        command(name+"_analysis",[sys.executable,"-u","-m","weis_blotto","analyze",
                      "--input",out/"daily.csv","--output",out/"analysis",
                      "--samples","2000","--block","14"])
    print("REVIEWER SUITE COMPLETE:",", ".join(groups),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    cmd.add_parser("self-test")
    cmd.add_parser("plan")
    p=cmd.add_parser("run")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--only",nargs="+",choices=GROUPS,default=list(DEFAULT_GROUPS))
    args=parser.parse_args()
    if args.command=="self-test":
        self_test()
    elif args.command=="plan":
        plan()
    else:
        if args.workers<1:
            raise ValueError("Workers must be positive")
        run(args.only,args.workers)


if __name__=="__main__":
    main()
