"""Offline evaluation of frozen resource-allocation decisions.

KEV additions are an external, retrospective *proxy*, not exploit dates or
observed losses. Neither KEV nor future outcomes enter training or policies.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import flatten_records, read_data, sha256
from .experiment import load_config, CASE_COLUMNS
from .game import days_from_data, share

KEYS = CASE_COLUMNS + ["phase", "eval_interactions", "match"]


def read_catalog(path, start, end):
    catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    released = pd.to_datetime(catalog["dateReleased"], utc=True).tz_localize(None).normalize()
    if released < end:
        raise ValueError("KEV snapshot is older than the outcome cutoff")
    entries = catalog["vulnerabilities"]
    frame = pd.DataFrame(entries)[["cveID", "dateAdded"]].rename(
        columns={"cveID": "cve", "dateAdded": "added"})
    if frame.cve.duplicated().any() or frame.cve.isna().any():
        raise ValueError("Invalid/duplicate KEV CVE IDs")
    if len(frame) != catalog["count"]:
        raise ValueError("Incomplete KEV catalog")
    frame["added"] = pd.to_datetime(frame.added).dt.normalize()
    if frame.added.isna().any() or (frame.added > released).any():
        raise ValueError("Invalid KEV dateAdded")
    return catalog, frame.loc[frame.added.between(start, end)].copy()


def future_window(rows, day, publication_window, horizon):
    """Only public recent CVEs, whose catalog additions are still future."""
    return rows.loc[
        (rows.published >= day - pd.Timedelta(days=publication_window))
        & (rows.published < day)
        & (rows.added >= day)
        & (rows.added < day + pd.Timedelta(days=horizon))
    ]


def prepare(data_path, cache, catalog_path, config_path, phase, output, horizon=30, outcome_cutoff=None):
    if horizon < 1:
        raise ValueError("Positive outcome horizon required")
    data_path, output = Path(data_path), Path(output)
    cfg = load_config(config_path)
    if not cfg["train_end"] or not cfg["validation_end"]:
        raise ValueError("Use explicit chronological cutoffs")
    data = read_data(data_path)
    data_manifest = data_path.with_suffix(".manifest.json")
    metadata = json.loads(data_manifest.read_text(encoding="utf-8"))
    if metadata["sha256"] != sha256(data_path):
        raise ValueError("Dataset hash differs from preparation manifest")
    if metadata.get("conservative_subset") or not data.source.eq("nvd_retrospective").all():
        raise ValueError("This audit expects the original retrospective NVD dataset")
    start = pd.Timestamp(cfg["train_end"] if phase == "validation" else cfg["validation_end"]) + pd.Timedelta(days=1)
    phase_end = pd.Timestamp(cfg["validation_end"]) if phase == "validation" else data.date.max()
    end = pd.Timestamp(outcome_cutoff).normalize() if outcome_cutoff else phase_end
    if end > phase_end or end < start:
        raise ValueError("Outcome cutoff must be within the selected phase")
    last = end - pd.Timedelta(days=horizon - 1)
    if start > last or data.date.min() > start or data.date.max() < end:
        raise ValueError("Insufficient full-horizon dates")
    catalog, events = read_catalog(catalog_path, start, end)
    ids = set(events.cve)
    # Reuse and verify the exact cached NVD pages used for original field values.
    # No new NVD requests and no changes to the original dataset.
    found = {}
    files = metadata["nvd_cache_files"]
    if not files:
        raise ValueError("No recorded NVD cache files")
    for name, digest in sorted(files.items()):
        if Path(name).name != name:
            raise ValueError("Invalid cache file name")
        file = Path(cache) / "nvd" / name
        if sha256(file) != digest:
            raise ValueError(f"NVD cache differs from data manifest: {name}")
        for item in json.loads(file.read_text(encoding="utf-8"))["vulnerabilities"]:
            cve = item["cve"]
            if cve["id"] in ids:
                previous = found.setdefault(cve["id"], cve)
                if previous != cve:
                    raise ValueError("Conflicting cached KEV CVE metadata")
    if found:
        try:
            rows, dropped = flatten_records(found.values(), {})
        except ValueError as exc:
            if str(exc) != "No eligible NVD records":
                raise
            rows = pd.DataFrame(columns=["cve", "vendor", "published", "share"])
            dropped = {"all_matched_records_ineligible": True}
    else:
        rows = pd.DataFrame(columns=["cve", "vendor", "published", "share"])
        dropped = {}
    rows = rows.merge(events, on="cve", how="inner", validate="many_to_one")
    rows["published"] = pd.to_datetime(rows.published)
    rows["field"] = rows.vendor.map(lambda v: hashlib.sha256(v.encode()).hexdigest()[:20])
    publication_window = int(metadata["window"])
    audit = {}
    labels = []
    for n in cfg["n_fields"]:
        days, _ = days_from_data(data, n)
        included = [d for d in days if start <= d.date <= last]
        if len(included) != (last-start).days+1:
            raise ValueError("Incomplete eligible outcome calendar")
        matched_ids = set()
        positive_days = 0
        total_mass = 0.
        for day in included:
            active = future_window(rows, day.date, publication_window, horizon)
            active = active[active.field.isin(day.fields)]
            matched_ids.update(active.cve)
            mass = active.groupby("field").share.sum().to_dict()
            values = np.array([mass.get(f, 0.) for f in day.fields])
            total_mass += float(values.sum())
            positive_days += int(values.sum() > 0)
            for field, event_mass, severity in zip(day.fields, values, share(day.severity)):
                labels.append((n, str(day.date.date()), field, event_mass, severity))
        audit[str(n)] = dict(days=len(included), positive_days=positive_days,
                             distinct_kev_cves=len(matched_ids),
                             fractional_event_day_mass=total_mass)
    output.mkdir(parents=True, exist_ok=True)
    label_file = output / "labels.csv"
    pd.DataFrame(labels,columns=["n_fields","date","field","kev_mass","cvss_weight"]).to_csv(label_file,index=False)
    report = dict(phase=phase, start=str(start.date()), last_scored_day=str(last.date()),
                  phase_end=str(phase_end.date()), outcome_cutoff=str(end.date()), horizon_days=horizon,
                  publication_window=publication_window, train_end=cfg["train_end"],
                  validation_end=cfg["validation_end"], n_fields=cfg["n_fields"],
                  data_sha256=sha256(data_path), data_manifest_sha256=sha256(data_manifest),
                  catalog_sha256=sha256(catalog_path), catalog_version=catalog["catalogVersion"],
                  catalog_released=catalog["dateReleased"], labels_sha256=sha256(label_file),
                  catalog_additions_in_period=len(events), additions_matched_to_cache=len(found),
                  eligible_distinct_cves=int(rows.cve.nunique()), dropped=dropped, coverage=audit,
                  endpoint="Future KEV listing, not exploitation time or observed loss")
    (output/"coverage.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


def ratio_interval(frame, numerator, denominator, samples, block, rng):
    """Matched calendar-block and seed bootstrap of a ratio of sums.

    Zero-event days remain in the calendar. Undefined bootstrap ratios are
    counted rather than silently treating zero observed events as zero loss.
    """
    num = frame.pivot(index="date", columns="seed", values=numerator).sort_index()
    den = frame.pivot(index="date", columns="seed", values=denominator).sort_index()
    if not num.index.equals(den.index) or not num.columns.equals(den.columns):
        raise ValueError("Unaligned outcome panel")
    a,b = num.to_numpy(float),den.to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (b < 0).any():
        raise ValueError("Incomplete/invalid outcome panel")
    n,m = a.shape
    if n==0 or m==0:
        raise ValueError("Empty outcome panel")
    positive = int((b.sum(axis=1)>0).sum())
    mass = float(b.sum()/m)
    result = dict(mean=float(a.sum()/b.sum()) if b.sum()>0 else np.nan,
                  ci_low=np.nan, ci_high=np.nan, days=n, seeds=m,
                  positive_days=positive, denominator_mass=mass, valid_bootstrap=0)
    if mass==0:
        return result
    block = min(block,n)
    out = []
    for i in range(0,samples,100):
        batch = min(100,samples-i)
        starts = rng.integers(0,n-block+1,size=(batch,int(np.ceil(n/block))))
        dates = (starts[:,:,None]+np.arange(block)).reshape(batch,-1)[:,:n]
        seeds = rng.integers(0,m,size=(batch,m))
        x = a[dates[:,:,None],seeds[:,None,:]].sum(axis=(1,2))
        z = b[dates[:,:,None],seeds[:,None,:]].sum(axis=(1,2))
        out.extend((x[z>0]/z[z>0]).tolist())
    result["valid_bootstrap"] = len(out)
    # No interval if too many resamples have no events. Even a reported interval
    # is conditional on the observed calendar and does not create new CVE events.
    if len(out) >= .9*samples:
        result["ci_low"],result["ci_high"] = map(float,np.quantile(out,[.025,.975]))
    return result


def score(run_dir, labels_dir, output, samples=2000, block=30):
    if samples<100 or block<1:
        raise ValueError("Use >=100 bootstrap samples and positive block")
    run_dir,labels_dir,output = map(Path,(run_dir,labels_dir,output))
    manifest = json.loads((run_dir/"manifest.json").read_text())
    coverage = json.loads((labels_dir/"coverage.json").read_text())
    cfg = manifest["config"]
    for key in ("phase","data_sha256","data_manifest_sha256"):
        if manifest[key]!=coverage[key]:
            raise ValueError(f"Mismatched run/labels: {key}")
    for key in ("train_end","validation_end","n_fields"):
        if cfg[key]!=coverage[key]:
            raise ValueError(f"Mismatched run/labels: {key}")
    if not cfg.get("save_field_exposure") or any(not m.startswith("mixed/") for m in cfg["matches"]):
        raise ValueError("External score requires field exposure and fixed mixed attacker")
    label_file = labels_dir/"labels.csv"
    if sha256(label_file)!=coverage["labels_sha256"]:
        raise ValueError("Labels hash mismatch")
    labels = pd.read_csv(label_file,dtype={"date":str,"field":str})
    if labels.duplicated(["n_fields","date","field"]).any():
        raise ValueError("Duplicate label records")
    maps = {}
    for (n,date),part in labels.groupby(["n_fields","date"]):
        maps[(n,date)] = (dict(zip(part.field,part.kev_mass)),
                          dict(zip(part.field,part.cvss_weight)))
    use = KEYS+["regime","date","seed","field_exposure"]
    data = pd.read_csv(run_dir/"daily.csv",usecols=use,dtype={"date":str})
    start,last = coverage["start"],coverage["last_scored_day"]
    data = data.loc[data.date.between(start,last)].copy()
    if data.empty or data.duplicated(KEYS+["regime","date","seed"]).any():
        raise ValueError("Empty or duplicate scored run panel")
    results = []
    for row in data.itertuples(index=False):
        kev,cvss = maps[(row.n_fields,row.date)]
        exposure = json.loads(row.field_exposure)
        if exposure.keys()!=kev.keys() or exposure.keys()!=cvss.keys():
            raise ValueError("Scored field roster differs from labels")
        if not all(np.isfinite(v) and -1e-10<=v<=1+1e-10 for v in exposure.values()):
            raise ValueError("Invalid field exposure")
        mass = sum(kev.values())
        numerator = sum(kev[f]*v for f,v in exposure.items())
        severity_loss = sum(cvss[f]*v for f,v in exposure.items())
        results.append((numerator,mass,severity_loss,1.))
    data[["kev_loss_mass","kev_mass","cvss_loss","cvss_mass"]] = pd.DataFrame(results,index=data.index)
    data = data.drop(columns=["field_exposure"])
    # Fail on missing complete policy groups or incomplete date/seed panels.
    expected = len(list(itertools.product(cfg["n_fields"],cfg["budgets"],cfg["failure"],
                      cfg["switching"],cfg["train_interactions"],cfg["regimes"],cfg["matches"])))
    grouped = data.groupby(KEYS+["regime"],sort=True)
    if grouped.ngroups != expected:
        raise ValueError("Missing complete experiment groups")
    summaries, contrasts = [], []
    rng = np.random.default_rng(2029)
    metrics = [("kev","kev_loss_mass","kev_mass"),("cvss","cvss_loss","cvss_mass")]
    for key,part in grouped:
        base = dict(zip(KEYS+["regime"],key))
        n = base["n_fields"]
        dates = {date for k,date in maps if k==n}
        if set(part.date)!=dates or set(part.seed)!=set(cfg["seeds"]) or len(part)!=len(dates)*len(cfg["seeds"]):
            raise ValueError("Incomplete scored group panel")
        for metric,num,den in metrics:
            summaries.append({**base,"metric":metric,**ratio_interval(part,num,den,samples,block,rng)})
    nonbudget = [k for k in KEYS if k!="budget_d"]
    for keys,part in data.groupby(nonbudget,sort=True):
        base = dict(zip(nonbudget,keys))
        levels = sorted(part.budget_d.unique())
        # Positive difference favors the informed defender.
        for hidden,visible,history in [("R2","R0",False),("R4","R3",True)]:
            for low in levels:
                for high in [b for b in levels if b>=low]:
                    left = part[(part.budget_d==high)&(part.regime==hidden)]
                    right = part[(part.budget_d==low)&(part.regime==visible)]
                    joined=left.merge(right,on=["date","seed"],suffixes=("_hidden","_visible"),validate="one_to_one")
                    if len(joined)!=len(left) or len(joined)!=len(right) or joined.empty:
                        raise ValueError("Unmatched external score comparison")
                    for metric,num,den in metrics:
                        if not np.allclose(joined[den+"_hidden"],joined[den+"_visible"]):
                            raise ValueError("Comparison denominators differ")
                        joined["delta"]=joined[num+"_hidden"]-joined[num+"_visible"]
                        joined["mass"]=joined[den+"_hidden"]
                        effect=ratio_interval(joined,"delta","mass",samples,block,rng)
                        denom=joined.mass.sum()
                        contrasts.append({**base,"history":history,"metric":metric,
                             "budget_informed":low,"budget_uninformed":high,
                             "informed_cost":joined[num+"_visible"].sum()/denom if denom>0 else np.nan,
                             "uninformed_cost":joined[num+"_hidden"].sum()/denom if denom>0 else np.nan,
                             **{("difference" if k=="mean" else k):v for k,v in effect.items()}})
    output.mkdir(parents=True,exist_ok=True)
    data.to_csv(output/"external_daily.csv",index=False)
    pd.DataFrame(summaries).to_csv(output/"external_summary.csv",index=False)
    pd.DataFrame(contrasts).to_csv(output/"external_contrasts.csv",index=False)
    (output/"external_manifest.json").write_text(json.dumps(dict(
        run_manifest_sha256=sha256(run_dir/"manifest.json"),
        run_daily_sha256=sha256(run_dir/"daily.csv"),
        coverage_sha256=sha256(labels_dir/"coverage.json"),
        samples=samples, block=block, coverage=coverage),indent=2))
    print(f"External analysis saved in {output}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("prepare")
    for arg in ("data","cache","catalog","config","output"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--phase",choices=["validation","test"],required=True)
    p.add_argument("--horizon",type=int,default=30)
    p.add_argument("--outcome-cutoff",help="Earlier last observable KEV date within the phase (YYYY-MM-DD)")
    p = sub.add_parser("score")
    for arg in ("run","labels","output"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--samples",type=int,default=2000)
    p.add_argument("--block",type=int,default=30)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.data,args.cache,args.catalog,args.config,args.phase,args.output,args.horizon,args.outcome_cutoff)
    else:
        score(args.run,args.labels,args.output,args.samples,args.block)


if __name__=="__main__":
    main()
