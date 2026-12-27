"""Paired chronological inference; no episode-level pseudo-replication."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .experiment import CASE_COLUMNS

METRICS = ["gross_loss","defender_cost","attacker_net","defender_net","raw_risk_loss",
           "potential_breakthrough","real_breakthrough","realized_breakthrough",
           "attacker_turnover","defender_turnover","attacker_hhi","defender_hhi",
           "attacker_stage_gap","defender_stage_gap","stage_exploitability","policy_ms"]
KEYS=CASE_COLUMNS+["phase","eval_interactions"]


def interval(df, metric, samples, block, rng):
    """Two-way paired bootstrap: whole seed trajectories + calendar-day blocks.

    Each seed is resampled once per replicate, across all sampled dates.
    Dates are a moving-block resample shared across seeds.
    Inference is conditional on a specific experiment configuration.
    """
    mat=df.pivot(index="date", columns="seed", values=metric).sort_index().to_numpy(float)
    if not np.isfinite(mat).all():
        raise ValueError(f"Incomplete paired panel for {metric}")
    n,m=mat.shape
    if n==0 or m==0:
        raise ValueError("Empty panel")
    block=min(block,n)
    out=np.empty(samples)
    for i in range(0,samples,100):
        batch=min(100,samples-i)
        starts=rng.integers(0,n-block+1,size=(batch,int(np.ceil(n/block))))
        dates=(starts[:,:,None]+np.arange(block)).reshape(batch,-1)[:,:n]
        seeds=rng.integers(0,m,size=(batch,m))
        out[i:i+batch]=mat[dates[:,:,None],seeds[:,None,:]].mean(axis=(1,2))
    return float(mat.mean()),float(np.quantile(out,.025)),float(np.quantile(out,.975)),n,m


def model_versions(series):
    """Extract the EPSS model identifier; archive headers also contain score dates."""
    text=series.astype(str)
    return text.str.extract(r"model_version:\s*([^,\s]+)",expand=False).fillna(text)


def write_version_summary(df,output):
    # Model ID is distinct from the daily archive timestamp.
    temp=df.assign(model=model_versions(df.model))
    strata=KEYS+["regime","match","model"]
    agg={metric:(metric,"mean") for metric in METRICS}
    agg.update(days=("date","nunique"),seeds=("seed","nunique"))
    temp.groupby(strata).agg(**agg).reset_index().to_csv(output/"epss_versions.csv",index=False)


def information_capacity(df,output,samples,block):
    """Paired value of EPSS relative to additional capacity.

    Compare higher budget WITHOUT EPSS to lower budget WITH EPSS, at the
    same history condition and against the fixed mixed attacker. Positive
    differences mean the informed lower-budget policy has lower cost.
    """
    rng=np.random.default_rng(2028)
    rows=[]
    nonbudget=[c for c in KEYS if c!="budget_d"]
    for group,part in df[df.match.str.startswith("mixed/")].groupby(nonbudget+["match"],sort=True):
        base=dict(zip(nonbudget+["match"],group))
        for hidden,visible,history in [("R2","R0",False),("R4","R3",True)]:
            levels=sorted(part.budget_d.unique())
            for j,low in enumerate(levels):
                for high in levels[j+1:]:
                    left=part[(part.budget_d==high)&(part.regime==hidden)]
                    right=part[(part.budget_d==low)&(part.regime==visible)]
                    if left.empty or right.empty:
                        continue
                    a=left[["date","seed","defender_cost"]]
                    b=right[["date","seed","defender_cost"]]
                    joined=a.merge(b,on=["date","seed"],suffixes=("_no_epss","_epss"),validate="one_to_one")
                    if len(joined)!=len(a) or len(joined)!=len(b):
                        raise ValueError("Unmatched information/capacity observations")
                    joined["delta"]=joined.defender_cost_no_epss-joined.defender_cost_epss
                    mean,lo,hi,n,m=interval(joined,"delta",samples,block,rng)
                    rows.append({**base,"history":history,"budget_informed":low,"budget_uninformed":high,
                                 "informed_regime":visible,"uninformed_regime":hidden,
                                 "informed_cost":float(joined.defender_cost_epss.mean()),
                                 "uninformed_cost":float(joined.defender_cost_no_epss.mean()),
                                 "difference":mean,"ci_low":lo,"ci_high":hi,"days":n,"seeds":m,
                                 "bootstrap_block_days":block})
    pd.DataFrame(rows).to_csv(output/"information_capacity.csv",index=False)


def summarize_additions(src,output,samples=1000,block=14):
    """Regenerate corrected version table and new paired capacity contrasts only."""
    if samples<100 or block<1:
        raise ValueError("Use >=100 bootstrap samples and positive block length")
    df=pd.read_csv(src,dtype={"date":str})
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if df.duplicated(KEYS+["regime","match","date","seed"]).any():
        raise ValueError("Duplicate daily observations")
    write_version_summary(df,output)
    information_capacity(df,output,samples,block)
    print(f"Additional analysis saved in {output}",flush=True)


def summarize(src, output, samples=1000, block=14):
    if samples<100 or block<1:
        raise ValueError("Use >=100 bootstrap samples and positive block length")
    df=pd.read_csv(src,dtype={"date":str})
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2027)
    if df.duplicated(KEYS+["regime","match","date","seed"]).any():
        raise ValueError("Duplicate daily observations")
    summary=[]
    grouped=df.groupby(KEYS+["regime","match"],sort=True)
    total=grouped.ngroups
    for index,(group,part) in enumerate(grouped,1):
        base=dict(zip(KEYS+["regime","match"],group))
        for metric in METRICS:
            mean,lo,hi,n,m=interval(part,metric,samples,block,rng)
            summary.append({**base,"metric":metric,"mean":mean,"ci_low":lo,"ci_high":hi,
                            "days":n,"seeds":m,"bootstrap_block_days":block})
        if index%24==0 or index==total:
            print(f"Bootstrap summaries: {index}/{total} policy configurations",flush=True)
    summary=pd.DataFrame(summary)
    summary.to_csv(output/"summary.csv",index=False)

    # Model-version and month summaries are descriptive, with seed-first daily means.
    temp=df.assign(month=df.date.str[:7])
    strata=KEYS+["regime","match"]
    temp.groupby(strata+["month"])[METRICS].mean().reset_index().to_csv(output/"monthly.csv",index=False)
    write_version_summary(df,output)
    actions=[c for c in df.columns if c.startswith(("a_","d_"))]
    df.groupby(strata)[actions].mean().reset_index().to_csv(output/"action_frequencies.csv",index=False)

    contrasts=[]
    info=[]
    budget=[]
    def pair(left,right,metric,base,where,label,scale=1):
        if left.empty or right.empty:
            return
        a=left[["date","seed",metric]]
        b=right[["date","seed",metric]]
        joined=a.merge(b,on=["date","seed"],suffixes=("_left","_right"),validate="one_to_one")
        if len(joined)!=len(a) or len(joined)!=len(b):
            raise ValueError(f"Unmatched pairs: {label}")
        joined["delta"]=(joined[metric+"_left"]-joined[metric+"_right"])/scale
        mean,lo,hi,n,m=interval(joined,"delta",samples,block,rng)
        where.append({**base,"contrast":label,"metric":metric,"difference":mean,
                      "ci_low":lo,"ci_high":hi,"days":n,"seeds":m})

    # Cross-policy controls, not just joint RL against joint equilibrium.
    for group,part in df.groupby(KEYS+["regime"],sort=True):
        base=dict(zip(KEYS+["regime"],group))
        by=lambda match: part[part.match==match]
        for left,right in [
            ("dqn/dqn","oracle/oracle"),("dqn/oracle","oracle/oracle"),
            ("oracle/dqn","oracle/oracle"),("local_lp/local_lp","oracle/oracle"),
            ("mixed/dqn","mixed/neural"),("mixed/dqn","mixed/linear"),
            ("mixed/dqn","mixed/bandit"),("mixed/dqn","mixed/proportional"),
            ("mixed/dqn","mixed/local_lp"),
            ("ref_dqn/dqn","ref_dqn/neural"),("ref_dqn/dqn","ref_dqn/linear"),
            ("ref_dqn/dqn","ref_dqn/bandit"),("ref_dqn/dqn","ref_dqn/proportional"),
            ("ref_dqn/dqn","ref_dqn/local_lp")]:
            for metric in ("gross_loss","defender_cost","attacker_net","defender_net","stage_exploitability"):
                pair(by(left),by(right),metric,base,contrasts,f"{left} minus {right}")

    # Fixed opponent, paired runs: positive = defender cost avoided by information.
    # R0/R2: EPSS, no observed history; R3/R4: EPSS, observed history.
    for group,part in df.groupby(KEYS+["match"],sort=True):
        base=dict(zip(KEYS+["match"],group))
        attacker,defender=base["match"].split("/")
        if attacker not in ("mixed","ref_dqn") or defender not in (
                "dqn","neural","local_lp","bandit","proportional","linear"):
            continue
        by=lambda regime: part[part.regime==regime]
        for less,more,label in [
            ("R2","R0","EPSS | no history"),("R4","R3","EPSS | history"),
            ("R0","R3","history | EPSS"),("R2","R4","history | no EPSS"),
            ("R2","R3","EPSS + history")]:
            for metric in ("defender_cost","gross_loss","defender_switch_cost"):
                pair(by(less),by(more),metric,base,info,label)
        # Difference-in-differences: do intelligence sources complement each other?
        a=by("R2"); b=by("R0"); c=by("R4"); d=by("R3")
        if all(not x.empty for x in (a,b,c,d)):
            def delta(x,y):
                z=x[["date","seed","defender_cost"]].merge(
                    y[["date","seed","defender_cost"]],on=["date","seed"],suffixes=("_x","_y"),validate="one_to_one")
                if len(z)!=len(x) or len(z)!=len(y): raise ValueError("Unmatched factorial pairs")
                z["delta"]=z.defender_cost_x-z.defender_cost_y
                return z[["date","seed","delta"]]
            pair(delta(c,d),delta(a,b),"delta",base,info,"EPSS x history complementarity")

    nonbudget=[c for c in KEYS if c!="budget_d"]
    for group,part in df[df.match.str.startswith("mixed/")].groupby(nonbudget+["regime","match"],sort=True):
        base=dict(zip(nonbudget+["regime","match"],group))
        levels=sorted(part.budget_d.unique())
        for low,high in zip(levels,levels[1:]):
            pair(part[part.budget_d==low],part[part.budget_d==high],"defender_cost",
                 {**base,"budget_low":low,"budget_high":high},budget,
                 "cost avoided per additional budget unit",scale=high-low)
    pd.DataFrame(contrasts).to_csv(output/"cross_policy.csv",index=False)
    pd.DataFrame(info).to_csv(output/"information_value.csv",index=False)
    pd.DataFrame(budget).to_csv(output/"budget_value.csv",index=False)
    information_capacity(df,output,samples,block)
    plot(summary,df,output)
    print(f"Analysis saved in {output}",flush=True)


def plot(summary,df,output):
    # Plot one explicit configuration (first sorted) rather than silently pool heterogeneous designs.
    config=summary[KEYS].drop_duplicates().sort_values(KEYS).iloc[0].to_dict()
    sub=summary.copy()
    daily=df.copy()
    for k,v in config.items():
        sub=sub[sub[k]==v]
        daily=daily[daily[k]==v]
    regime="R0" if "R0" in sub.regime.values else sorted(sub.regime.unique())[0]
    sub=sub[(sub.metric=="defender_cost")&(sub.regime==regime)].sort_values("mean")
    fig,ax=plt.subplots(figsize=(10,max(4,len(sub)*.38)))
    ax.barh(sub.match,sub["mean"],color="#427AA1",
            xerr=np.maximum(0,np.array([sub["mean"]-sub.ci_low,sub.ci_high-sub["mean"]])),capsize=3)
    ax.set_xlabel("Defender cost (normalized daily risk + switching cost; lower is better)")
    ax.set_title(f"Frozen-policy comparison | {regime} | {config['n_fields']} fields, budgets {config['budget_a']}/{config['budget_d']}")
    fig.tight_layout(); fig.savefig(output/"policy_comparison.png",dpi=180); plt.close(fig)
    sub=daily[(daily.regime==regime)&daily.match.isin(["mixed/dqn","mixed/bandit","mixed/neural","mixed/local_lp"])]
    if not sub.empty:
        fig,ax=plt.subplots(figsize=(10,4))
        for match,x in sub.groupby("match"):
            series=x.groupby("date").defender_cost.mean()
            ax.plot(pd.to_datetime(series.index),series.rolling(7,min_periods=1).mean(),label=match)
        ax.set_ylabel("Defender cost (7-day trailing mean)")
        ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(output/"temporal_cost.png",dpi=180); plt.close(fig)
    (output/"plot_configuration.txt").write_text(str({**config,"regime":regime}))
