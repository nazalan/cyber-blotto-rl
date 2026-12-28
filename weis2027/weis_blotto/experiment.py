"""Chronological training, frozen matched-policy evaluation and reproducibility logs."""
from __future__ import annotations

import hashlib
import itertools
import multiprocessing as mp
import os
import json
import time
import platform
import scipy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from filelock import FileLock, Timeout

from . import __version__
from .data import read_data, sha256
from .game import (REGIMES, ACTIONS, K, History, days_from_data, make_view,
                   candidates, turnover, payoff_matrices, solve, local_lp)
from .agents import create, LEARNERS, training_probs

DEFAULT = dict(n_fields=[10], budgets=[[20,20]], regimes=["R0","R2","R3","R4"],
               failure=[.1], switching=[[0.,0.05]], train_interactions=[10],
               eval_interactions=1, seeds=list(range(10)), history_decay=.8,
               train_fraction=.6, validation_fraction=.2, train_end=None, validation_end=None,
               train_reward="realized", width=64, lr=.001, alpha=.1, gamma=.9,
               epsilon_start=.5, epsilon_end=.05, replay=10000, batch=64,
               target_sync=100, learn_every=4, device="cpu", save_models=True, save_field_exposure=False,
               matches=["oracle/oracle","dqn/dqn","dqn/oracle","oracle/dqn",
                        "local_lp/local_lp","bandit/bandit","mixed/dqn","mixed/neural",
                        "mixed/linear","mixed/bandit","mixed/proportional","mixed/uniform",
                        "mixed/local_lp","ref_dqn/dqn"])
FIXED = ("uniform","proportional","mixed","oracle","local_lp")
CASE_COLUMNS = ["n_fields","budget_a","budget_d","failure","switch_a","switch_d","train_interactions"]


def load_config(path):
    user = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(user)-set(DEFAULT)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    cfg = {**DEFAULT, **user}
    if not cfg["seeds"] or len(set(cfg["seeds"]))!=len(cfg["seeds"]):
        raise ValueError("Nonempty unique seeds required")
    if any(n<2 for n in cfg["n_fields"]) or any(min(b)<=0 or len(b)!=2 for b in cfg["budgets"]):
        raise ValueError("Invalid field count/budgets")
    if any(not 0<=f<=1 for f in cfg["failure"]) or any(min(s)<0 or len(s)!=2 for s in cfg["switching"]):
        raise ValueError("Invalid failure or switching costs")
    if not (0<=cfg["history_decay"]<1 and 0<=cfg["gamma"]<1 and
            0<=cfg["epsilon_end"]<=cfg["epsilon_start"]<=1 and 0<cfg["alpha"]<=1):
        raise ValueError("Invalid learning settings")
    if cfg["eval_interactions"]<1 or min(cfg["train_interactions"])<1 or cfg["batch"]<1 or cfg["replay"]<cfg["batch"] or min(cfg["learn_every"],cfg["target_sync"])<1:
        raise ValueError("Invalid training/evaluation/replay sizes")
    if cfg["train_reward"] not in ("expected","realized"):
        raise ValueError("train_reward must be expected or realized")
    if any(r not in REGIMES for r in cfg["regimes"]):
        raise ValueError("Unknown regime")
    # Unique grid entries prevent two workers from writing the same case.
    for key in ("n_fields","budgets","regimes","failure","switching","train_interactions","seeds","matches"):
        values=cfg[key]
        if not values or len({json.dumps(x,sort_keys=True) for x in values})!=len(values):
            raise ValueError(f"{key} must contain nonempty unique values")
    for match in cfg["matches"]:
        a,d=match.split("/")
        if a not in LEARNERS+FIXED+("ref_dqn",) or d not in LEARNERS+FIXED:
            raise ValueError(f"Unknown match: {match}")
    return cfg


def split_days(days, cfg):
    if cfg["train_end"] is not None or cfg["validation_end"] is not None:
        if cfg["train_end"] is None or cfg["validation_end"] is None:
            raise ValueError("Set both date cutoffs or neither")
        first, second = pd.Timestamp(cfg["train_end"]), pd.Timestamp(cfg["validation_end"])
        train = [d for d in days if d.date<=first]
        val = [d for d in days if first<d.date<=second]
        test = [d for d in days if d.date>second]
    else:
        first = int(len(days)*cfg["train_fraction"])
        second = first+int(len(days)*cfg["validation_fraction"])
        train,val,test=days[:first],days[first:second],days[second:]
    if not train or not val or not test:
        raise ValueError("Empty chronological train/validation/test split")
    return train,val,test


def seed_for(seed, role, stream):
    return int(np.random.SeedSequence([int(seed),role,stream]).generate_state(1)[0])


def fixed_probs(kind, view, pool, role):
    if kind=="mixed":
        return np.full(K,1/K)
    if kind=="local_lp":
        return local_lp(view,pool,role)
    if kind in ACTIONS:
        return np.eye(K)[ACTIONS.index(kind)]
    raise ValueError(kind)


def draw(p,rng):
    # A single common uniform draw per decision, independent of policy.
    return min(len(p)-1,int(np.searchsorted(np.cumsum(p),rng.random(),side="right")))


def train_agent(kind, role, days, regime, budgets, failure, switching, repeats, seed, cfg):
    """Independent training against a fixed distribution over heuristic actions.

    This avoids confounding each learner's training with a simultaneously
    changing learned opponent. The fixed opponent is stateful through the
    declared heuristic mappings (not through learned parameters).
    """
    hist=History()
    rng=np.random.default_rng(seed_for(seed,role,1))
    opp_rng=np.random.default_rng(seed_for(seed,role,2))
    outcome_rng=np.random.default_rng(seed_for(seed,role,3))
    first=make_view(days[0],hist,role,regime,budgets,failure,switching).features()
    # Gamma in config is the daily discount. Preserve the physical time horizon
    # when the number of training decisions per day changes.
    agent_cfg={**cfg,"gamma":cfg["gamma"]**(1/repeats)}
    agent=create(kind,len(first),seed_for(seed,role,4),agent_cfg)
    total=len(days)*repeats
    for step in range(total):
        day=days[step//repeats]
        views=[make_view(day,hist,r,regime,budgets,failure,switching) for r in (0,1)]
        pools=[candidates(v) for v in views]
        state=views[role].features()
        action=draw(training_probs(agent,state,kind,step,total,cfg),rng)
        opp_action=int(opp_rng.integers(K))
        chosen=[0,0]
        chosen[role],chosen[1-role]=action,opp_action
        alloc=[pools[r][chosen[r]] for r in (0,1)]
        won=alloc[0]>alloc[1]
        if cfg["train_reward"]=="realized":
            gross=float(day.weights@(won & (outcome_rng.random(len(won))>=failure)))
        else:
            gross=float((1-failure)*(day.weights@won))
        cost=switching[role]*turnover(pools[role],views[role])[action]
        reward=(gross if role==0 else 1-gross)-cost
        hist.update(day.fields,*alloc,cfg["history_decay"])
        terminal=step==total-1
        nxt=state if terminal else make_view(days[(step+1)//repeats],hist,role,regime,
                                            budgets,failure,switching).features()
        agent.learn(state,action,reward,nxt,terminal)
    return agent


def evaluate(match, agents, days, regime, budgets, failure, switching, repeats, seed, cfg):
    kinds=match.split("/")
    hist=History()
    rngs=[np.random.default_rng(seed_for(seed,r,11)) for r in (0,1)]
    outcome_rng=np.random.default_rng(seed_for(seed,0,12))
    records=[]
    for day in days:
        daily=[]
        exposures=[]
        for _ in range(repeats):
            views=[make_view(day,hist,r,regime,budgets,failure,switching) for r in (0,1)]
            pools=[candidates(v) for v in views]
            moves=[turnover(pool,v) for pool,v in zip(pools,views)]
            costs=[m*c for m,c in zip(moves,switching)]
            gross,potential,real,M,won=payoff_matrices(*pools,day.weights,failure,*costs)
            t0=time.perf_counter()
            oracle=solve(M) if "oracle" in kinds else None
            probs=[]
            for role,kind in enumerate(kinds):
                if kind=="oracle":
                    p=oracle[role]
                elif kind in LEARNERS or kind=="ref_dqn":
                    p=agents[(role,kind)].probs(views[role].features())
                else:
                    p=fixed_probs(kind,views[role],pools[role],role)
                probs.append(p)
            policy_ms=(time.perf_counter()-t0)*1000
            p,q=probs
            pair=p[:,None]*q[None,:]
            if cfg.get("save_field_exposure", False):
                exposures.append((1-failure)*np.einsum("ij,ijk->k",pair,won))
            loss=float(np.sum(pair*gross))
            ca,cd=float(p@costs[0]),float(q@costs[1])
            gap_a=float(np.max(M@q)-p@M@q)
            gap_d=float(p@M@q-np.min(p@M))
            idx=[draw(probs[r],rngs[r]) for r in (0,1)]
            a,d=pools[0][idx[0]],pools[1][idx[1]]
            successes=won[idx[0],idx[1]] & (outcome_rng.random(len(day.fields))>=failure)
            hist.update(day.fields,a,d,cfg["history_decay"])
            row=dict(gross_loss=loss, defender_retained=1-loss, attacker_net=loss-ca,
                     defender_net=1-loss-cd, defender_cost=loss+cd, attacker_switch_cost=ca,
                     defender_switch_cost=cd, attacker_turnover=float(p@moves[0]),
                     defender_turnover=float(q@moves[1]), raw_risk_index=float(day.raw.sum()),
                     raw_risk_loss=loss*float(day.raw.sum()),
                     potential_breakthrough=float(np.sum(pair*potential)),
                     real_breakthrough=float(np.sum(pair*real)),
                     realized_loss=float(day.weights@successes),
                     realized_breakthrough=float(successes.any()),
                     attacker_hhi=float(p@np.sum((pools[0]/budgets[0])**2,axis=1)),
                     defender_hhi=float(q@np.sum((pools[1]/budgets[1])**2,axis=1)),
                     attacker_stage_gap=max(0.,gap_a), defender_stage_gap=max(0.,gap_d),
                     stage_exploitability=max(0.,gap_a+gap_d), policy_ms=policy_ms)
            for role,dist in enumerate(probs):
                prefix="a" if role==0 else "d"
                for name,prob in zip(ACTIONS,dist):
                    row[f"{prefix}_{name}"]=float(prob)
            daily.append(row)
        means=pd.DataFrame(daily).mean().to_dict()
        if exposures:
            # Keep only pseudonymous field IDs and model-conditional expected loss.
            # No external labels are read here or during training.
            means["field_exposure"]=json.dumps(dict(zip(day.fields, np.mean(exposures,axis=0).tolist())),separators=(",",":"))
        records.append({"date":str(day.date.date()),"model":day.model,"source":day.source,**means})
    return records


def case_key(case,regime,seed):
    raw=json.dumps([case,regime,seed],sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:20]


# Initialized once per subprocess. Only immutable experiment input is shared;
# each worker constructs its own agents and history, using explicit RNG seeds.
_WORKER_CONTEXT=None


def _configure_worker(cfg):
    torch.set_num_threads(1)
    if cfg["device"]=="cpu":
        torch.use_deterministic_algorithms(True)


def _init_worker(context):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT=context
    _configure_worker(context["cfg"])


def _atomic_json(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(path)


def _run_group(task, context):
    """One budget/parameter/seed group, keeping all regimes together.

    Grouping ensures the R0 reference attacker is trained only once and
    shared across the appropriate matched information regimes.
    """
    cfg=context["cfg"]
    phase=context["phase"]
    output=context["output"]
    n,budgets,failure,switching,repeats,seed=task
    train,eval_days=context["splits"][n]
    case=dict(zip(CASE_COLUMNS,[n,*budgets,failure,*switching,repeats]))
    reference=None
    completed=0
    for regime_name in cfg["regimes"]:
        regime=REGIMES[regime_name]
        key=case_key(case,regime_name,seed)
        path=output/"cases"/f"{key}.csv"
        if path.exists():
            continue
        t_case=time.perf_counter()
        matches=[m for m in cfg["matches"] if not m.startswith("ref_dqn/") or
                 (regime[0]==1 and regime[2]==0)]
        if not matches:
            raise ValueError(f"No valid policy matches in {regime_name}")
        required={(r,k) for m in matches for r,k in enumerate(m.split("/")) if k in LEARNERS}
        agents={}
        times={}
        for role,kind in sorted(required):
            t0=time.perf_counter()
            agents[(role,kind)]=train_agent(kind,role,train,regime,budgets,failure,switching,repeats,seed,cfg)
            times[f"{role}_{kind}"]=time.perf_counter()-t0
        if any(m.startswith("ref_dqn/") for m in matches):
            if reference is None:
                t0=time.perf_counter()
                reference=train_agent("dqn",0,train,REGIMES["R0"],budgets,failure,switching,repeats,seed,cfg)
                times["0_ref_dqn"]=time.perf_counter()-t0
            agents[(0,"ref_dqn")]=reference
        if cfg["save_models"]:
            model_dir=output/"models"
            model_dir.mkdir(exist_ok=True)
            model_path=model_dir/f"{key}.pt"
            model_tmp=model_path.with_suffix(".pt.tmp")
            torch.save({f"{r}_{k}":a.checkpoint() for (r,k),a in agents.items()},model_tmp)
            model_tmp.replace(model_path)
        rows=[]
        for match in matches:
            evaluated=evaluate(match,agents,eval_days,regime,budgets,failure,switching,
                               cfg["eval_interactions"],seed,cfg)
            for row in evaluated:
                rows.append({**case,"regime":regime_name,"seed":seed,"match":match,
                             "phase":phase,"eval_interactions":cfg["eval_interactions"],**row})
        # The CSV is the completion marker. Publish checkpoint and timing first.
        tmp=path.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(tmp,index=False)
        times["case_wall_seconds"]=time.perf_counter()-t_case
        _atomic_json(output/"cases"/f"{key}.timing.json",times)
        tmp.replace(path)
        completed+=1
        print(f"[PID {os.getpid()}] {regime_name}, seed={seed}, {case}; "
              f"{times['case_wall_seconds']:.1f}s",flush=True)
    return completed


def _worker_task(task):
    return _run_group(task,_WORKER_CONTEXT)


def _task_keys(task,cfg):
    n,budgets,failure,switching,repeats,seed=task
    case=dict(zip(CASE_COLUMNS,[n,*budgets,failure,*switching,repeats]))
    return [case_key(case,regime,seed) for regime in cfg["regimes"]]


def run(data, config, output, phase, allow_gaps=False, allow_legacy=False, workers=1):
    if workers<1:
        raise ValueError("--workers must be at least one")
    cfg=load_config(config)
    if workers>1 and cfg["device"]!="cpu":
        raise ValueError("Multiple workers currently require CPU. Use --workers 1 for GPU.")
    # Bound native math thread pools before spawning fresh interpreters.
    # This prevents 4 Python workers each consuming all BLAS threads.
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name]="1"
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    lock=FileLock(str(output/".run.lock"),timeout=0)
    try:
        with lock:
            _run_locked(data,cfg,output,phase,allow_gaps,allow_legacy,workers)
    except Timeout as exc:
        raise RuntimeError(f"Another run is using {output}; choose another output directory you own.") from exc


def _run_locked(data,cfg,output,phase,allow_gaps,allow_legacy,workers):
    _configure_worker(cfg)
    data_df=read_data(data)
    if data_df.source.astype(str).str.startswith("legacy").any() and not allow_legacy:
        raise ValueError("Legacy roster may reveal hidden information. Use --allow-legacy for diagnostics only.")
    manifest={"version":__version__,"data_sha256":sha256(data),"config":cfg,"phase":phase,
              "allow_gaps":allow_gaps,"allow_legacy":allow_legacy,
              "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                          "scipy":scipy.__version__,"torch":str(torch.__version__)},
              "code_sha256":{p.name:sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
              "data_manifest_sha256":sha256(Path(data).with_suffix(".manifest.json"))
                  if Path(data).with_suffix(".manifest.json").exists() else None}
    manifest_path=output/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError("Output directory belongs to a different configuration/dataset/phase")
    _atomic_json(manifest_path,manifest)
    (output/"cases").mkdir(exist_ok=True)
    splits={}
    for n in cfg["n_fields"]:
        days,skipped=days_from_data(data_df,n,allow_gaps)
        train,val,test=split_days(days,cfg)
        splits[n]=(train,val if phase=="validation" else test)
        _atomic_json(output/f"split_n{n}.json",{
            "train":[str(d.date.date()) for d in train],"validation":[str(d.date.date()) for d in val],
            "test":[str(d.date.date()) for d in test],"skipped":skipped})
    tasks=list(itertools.product(cfg["n_fields"],cfg["budgets"],cfg["failure"],
                                 cfg["switching"],cfg["train_interactions"],cfg["seeds"]))
    expected=[key for task in tasks for key in _task_keys(task,cfg)]
    if len(set(expected))!=len(expected):
        raise ValueError("Duplicate case keys")
    missing=[task for task in tasks if any(not (output/"cases"/f"{k}.csv").exists()
                                         for k in _task_keys(task,cfg))]
    total=len(expected)
    initial=sum((output/"cases"/f"{k}.csv").exists() for k in expected)
    effective=min(workers,max(1,len(missing)))
    t_start=time.perf_counter()
    # Worker count is an execution choice, not a scientific treatment:
    # allow changes on resume, but preserve an append-only execution log.
    with (output/"execution.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"started_utc":pd.Timestamp.now(tz="UTC").isoformat(),
                            "requested_workers":workers,"effective_workers":effective,
                            "platform":platform.platform(),"initial_cases":initial,
                            "total_cases":total})+"\n")
    print(f"{initial}/{total} cases completed; {len(missing)} groups pending; "
          f"{effective} worker(s)",flush=True)
    context={"cfg":cfg,"phase":phase,"output":output,"splits":splits}
    done=initial

    def progress(count):
        nonlocal done
        done+=count
        elapsed=time.perf_counter()-t_start
        # A rough ETA based on this invocation's completed cases, not cached cases.
        rate=(done-initial)/max(elapsed,1e-6)
        eta=(total-done)/rate/60 if rate>0 else float("inf")
        print(f"[{done}/{total}] elapsed {elapsed/60:.1f} min; "
              f"estimated remaining {eta:.1f} min",flush=True)

    try:
        if effective==1:
            for task in missing:
                progress(_run_group(task,context))
        else:
            # Spawn avoids inheriting initialized PyTorch thread pools from
            # the parent and is portable across Linux and Windows.
            with mp.get_context("spawn").Pool(effective,initializer=_init_worker,
                                              initargs=(context,)) as pool:
                for count in pool.imap_unordered(_worker_task,missing,chunksize=1):
                    progress(count)
    except KeyboardInterrupt:
        print("Interrupted. Completed case files are safe; rerun the same command to resume.",flush=True)
        raise
    files=[output/"cases"/f"{key}.csv" for key in sorted(expected)]
    if not files or not all(p.exists() for p in files):
        raise RuntimeError("Experiment is incomplete; rerun to resume")
    daily_tmp=output/"daily.csv.tmp"
    pd.concat((pd.read_csv(p) for p in files),ignore_index=True).to_csv(daily_tmp,index=False)
    daily_tmp.replace(output/"daily.csv")
    print(f"Results: {output/'daily.csv'}; total elapsed {(time.perf_counter()-t_start)/60:.1f} min",flush=True)
