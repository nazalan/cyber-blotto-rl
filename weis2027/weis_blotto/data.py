"""Public data preparation. No live system interaction or exploit execution."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
EPSS_URL = "https://raw.githubusercontent.com/empiricalsec/epss_scores/main/{year}/epss_scores-{day}.csv.gz"
COLUMNS = ["date", "field", "count", "severity", "risk", "coverage", "model", "source"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_data(rows, output, metadata):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(output, index=False)
    metadata = {**metadata, "sha256": sha256(output)}
    output.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def session():
    s = requests.Session()
    s.headers["User-Agent"] = "Blotto-research-data/1.0"
    retry = Retry(total=6, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                  respect_retry_after_header=True, allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def save_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def nvd_records(s, cache, start, end):
    """Page by 90-day publication windows; cached responses are immutable."""
    key = os.environ.get("NVD_API_KEY")
    headers = {"apiKey": key} if key else {}
    first = start
    seen = set()
    while first <= end:
        last = min(first + pd.Timedelta(days=89), end)
        index = 0
        while True:
            path = cache / "nvd" / f"{first.date()}_{last.date()}_{index}.json"
            if not path.exists():
                response = s.get(NVD_URL, headers=headers, params={
                    "pubStartDate": first.strftime("%Y-%m-%dT00:00:00.000"),
                    "pubEndDate": last.strftime("%Y-%m-%dT23:59:59.999"),
                    "startIndex": index, "resultsPerPage": 2000,
                }, timeout=180)
                response.raise_for_status()
                payload = response.json()
                if "vulnerabilities" not in payload or "totalResults" not in payload:
                    raise ValueError(f"Unexpected NVD response for {path.name}")
                save_bytes(path, response.content)
                time.sleep(0.7 if key else 6.1)
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload["vulnerabilities"]
            for item in records:
                cve = item["cve"]
                if cve["id"] not in seen:
                    seen.add(cve["id"])
                    yield cve
            index += len(records)
            if index >= payload["totalResults"]:
                break
            if not records:
                raise RuntimeError(f"Incomplete NVD pagination at {path}")
        first = last + pd.Timedelta(days=1)


def cvss_score(cve):
    """Prefer v3.1 then v3.0 then v4.0 then v2.0; Primary over Secondary."""
    for version in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40", "cvssMetricV2"):
        metrics = cve.get("metrics", {}).get(version, [])
        for metric in sorted(metrics, key=lambda x: x.get("type") != "Primary"):
            score = metric.get("cvssData", {}).get("baseScore")
            if score is not None and 0 <= float(score) <= 10:
                return float(score)
    return None


def vulnerable_vendors(cve):
    """Count explicitly vulnerable application, OS and hardware CPE vendors."""
    vendors = set()

    def visit(node):
        for entry in node.get("cpeMatch", []):
            if entry.get("vulnerable") is True:
                # A colon preceded by a backslash is escaped in a formatted CPE.
                parts = re.split(r"(?<!\\):", entry.get("criteria", ""))
                if len(parts) >= 5 and parts[:2] == ["cpe", "2.3"] and parts[2] in ("a", "o", "h"):
                    vendor = parts[3].lower()
                    if vendor not in ("*", "-", "", "unknown"):
                        vendors.add(vendor)
        for child in node.get("children", []) + node.get("nodes", []):
            visit(child)

    for config in cve.get("configurations", []):
        visit(config)
    return sorted(vendors)


def load_epss(s, cache, day, ids):
    stamp = str(day.date())
    path = cache / "epss" / f"epss_scores-{stamp}.csv.gz"
    if not path.exists():
        response = s.get(EPSS_URL.format(year=day.year, day=stamp), timeout=180)
        response.raise_for_status()
        if response.content[:2] != b"\x1f\x8b":
            raise ValueError(f"Invalid gzip from EPSS archive: {stamp}")
        save_bytes(path, response.content)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.readline().strip()
    model = first if first.startswith("#") else "EPSS version unspecified"
    scores = pd.read_csv(path, compression="gzip", comment="#", usecols=["cve", "epss"])
    scores = scores[scores["cve"].isin(ids)]
    if scores["cve"].duplicated().any() or not scores["epss"].between(0, 1).all():
        raise ValueError(f"Bad EPSS values on {stamp}")
    return scores.set_index("cve")["epss"], model, sha256(path)


def flatten_records(records, weights):
    rows = []
    dropped = {"rejected": 0, "missing_cvss": 0, "missing_vendor": 0}
    seen = set()
    for cve in records:
        if cve["id"] in seen:
            continue
        seen.add(cve["id"])
        if cve.get("vulnStatus", "").lower() == "rejected":
            dropped["rejected"] += 1
            continue
        cvss = cvss_score(cve)
        if cvss is None:
            dropped["missing_cvss"] += 1
            continue
        vendors = vulnerable_vendors(cve)
        if not vendors:
            dropped["missing_vendor"] += 1
            continue
        published = pd.to_datetime(cve["published"], utc=True).tz_localize(None)
        modified = pd.to_datetime(cve["lastModified"], utc=True).tz_localize(None)
        for vendor in vendors:
            rows.append((cve["id"], vendor, published, modified, cvss / 10,
                         1 / len(vendors), weights.get(vendor, 1.0)))
    if not rows:
        raise ValueError("No eligible NVD records")
    return pd.DataFrame(rows, columns=["cve", "vendor", "published", "modified", "cvss", "share", "criticality"]), dropped


def snapshot_records(directory, day):
    """Read an independently preserved prior-day NVD API-shaped snapshot.

    The caller must establish archival provenance; a filename alone cannot
    prove that the contents were collected at the stated historical date.
    """
    path = Path(directory) / f"nvd-{day.date()}.json.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing archived NVD snapshot: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    if "totalResults" in payload and payload["totalResults"] != len(payload["vulnerabilities"]):
        raise ValueError(f"Incomplete archived NVD snapshot: {path}")
    return [item["cve"] for item in payload["vulnerabilities"]], sha256(path)


def prepare(start, end, output, cache, *, window=30, top=30, aggregation="sum",
            conservative=False, criticality=None, snapshots=None):
    """Public-count roster and prior-day EPSS. NVD snapshots optional."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end or window < 1 or top < 2:
        raise ValueError("Invalid date range/window/top")
    cache = Path(cache)
    weights = {}
    if criticality:
        profile = pd.read_csv(criticality)
        if profile["vendor"].duplicated().any() or not np.isfinite(profile["weight"]).all() or (profile["weight"] <= 0).any():
            raise ValueError("Criticality weights must be unique, finite and positive")
        weights = dict(zip(profile["vendor"], profile["weight"]))
    s = session()
    if snapshots:
        source = "nvd_archived_snapshot"
        df, dropped = None, {}
    else:
        source = "nvd_conservative_subset" if conservative else "nvd_retrospective"
        df, dropped = flatten_records(
            nvd_records(s, cache, start - pd.Timedelta(days=window), end - pd.Timedelta(days=1)),
            weights)
    rows, audit = [], []
    for day in pd.date_range(start, end):
        snapshot_hash = None
        if snapshots:
            archived, snapshot_hash = snapshot_records(snapshots, day - pd.Timedelta(days=1))
            df, snapshot_dropped = flatten_records(archived, weights)
            if (df.modified >= day).any() or (df.published >= day).any():
                raise ValueError(f"Future records in archived snapshot for {day.date()}")
            dropped[str(day.date())] = snapshot_dropped
        active = df.loc[(df.published >= day - pd.Timedelta(days=window)) & (df.published < day)].copy()
        if conservative:
            active = active[active.modified < day].copy()
        if active.empty:
            raise ValueError(f"No eligible records as of {day.date()}")
        scores, model, digest = load_epss(s, cache, day - pd.Timedelta(days=1), set(active.cve))
        active["epss"] = active["cve"].map(scores)
        coverage = float(active["epss"].notna().mean())
        if not active["epss"].notna().any():
            raise ValueError(f"No matched historical EPSS scores on {day.date()}")
        # Missingness is explicit; impute using only the same day's observed CVEs.
        fallback = float(scores.median())
        active["observed"] = active["epss"].notna().astype(float)
        active["severity"] = active.cvss * active.share * active.criticality
        active["risk"] = active.severity * active.epss.fillna(fallback)
        grouped = active.groupby("vendor", sort=True).agg(
            count=("cve", "nunique"), mass=("share", "sum"),
            severity=("severity", "sum"), risk=("risk", "sum"), coverage=("observed", "mean"))
        if aggregation == "mean":
            grouped[["risk", "severity"]] = grouped[["risk", "severity"]].div(grouped.mass, axis=0)
        elif aggregation != "sum":
            raise ValueError("Unknown aggregation")
        # Shared public selection NEVER uses risk or EPSS.
        grouped = grouped.reset_index().sort_values(["count", "vendor"], ascending=[False, True]).head(top)
        for item in grouped.itertuples(index=False):
            # Stable pseudonyms to preserve identity across changing field rosters.
            field = hashlib.sha256(item.vendor.encode()).hexdigest()[:20]
            rows.append((str(day.date()), field, item.count, item.severity, item.risk,
                         item.coverage, model, source))
        audit.append({"date": str(day.date()), "unique_cves": int(active.cve.nunique()),
                      "vendor_records": len(active), "coverage": coverage, "epss_imputation": fallback,
                      "epss_sha256": digest, "nvd_snapshot_sha256": snapshot_hash,
                      "model": model, "fields": len(grouped)})
        if day.day == 1 or day == end:
            print(f"Prepared {day.date()} ({len(grouped)} fields)", flush=True)
    write_data(rows, output, {"start": str(start.date()), "end": str(end.date()), "window": window,
               "max_fields": top, "aggregation": aggregation, "source": "NVD + FIRST/EPSS archive",
               "metadata_as_of": ("user-supplied archived prior-day NVD snapshots; verify provenance independently"
                                  if snapshots else "current cached NVD, NOT historical NVD snapshots"),
               "conservative_subset": conservative, "criticality_sha256": sha256(criticality) if criticality else None,
               "fetch_time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
               "nvd_cache_files": {p.name: sha256(p) for p in sorted((cache / "nvd").glob("*.json"))},
               "dropped": dropped, "daily": audit})


def legacy(root, output):
    """Compatibility only: original vendor selection may depend on hidden EPSS."""
    paths = sorted(Path(root).rglob("top10_vendors_until_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No legacy CSVs under {root}")
    rows = []
    for path in paths:
        df = pd.read_csv(path)
        fields = {"date", "vendor", "n_cves", "cvss_sum", "battlefield_value"}
        if not fields.issubset(df.columns):
            raise ValueError(f"Unexpected legacy schema in {path}")
        df = df.dropna(subset=list(fields))
        for r in df.itertuples(index=False):
            field = hashlib.sha256(str(r.vendor).encode()).hexdigest()[:20]
            rows.append((str(pd.Timestamp(r.date).date()), field, int(r.n_cves), float(r.cvss_sum)/10,
                         float(r.battlefield_value)/10, np.nan, "legacy_unknown", "legacy_preselected"))
    write_data(rows, output, {"source": "original repository", "warning": "Preselected roster and score history not independently verified",
                              "files": {p.name: sha256(p) for p in paths}})


def synthetic(output, days=100, seed=7):
    """Diagnostic fixture only; not research evidence."""
    rng = np.random.default_rng(seed)
    rows = []
    n = 30
    latent = rng.normal(-3, 0.8, n)
    for day in pd.date_range("2025-01-01", periods=days):
        latent = 0.94 * latent + 0.06 * rng.normal(-3, 0.8, n) + rng.normal(0, 0.25, n)
        count = rng.poisson(12, n) + 1
        severity = count * rng.uniform(.3, .95, n)
        risk = severity / (1 + np.exp(-latent))
        for i in range(n):
            rows.append((str(day.date()), f"field_{i:02}", int(count[i]), severity[i], risk[i], 1,
                         "synthetic", "synthetic"))
    write_data(rows, output, {"source": "synthetic", "seed": seed, "days": days})


def read_data(path):
    df = pd.read_csv(path, dtype={"field": str})
    if not set(COLUMNS).issubset(df.columns):
        raise ValueError(f"Required columns: {COLUMNS}")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if df[["date","field","model","source"]].isna().any().any():
        raise ValueError("Missing date/field/model/source")
    if df.duplicated(["date", "field"]).any():
        raise ValueError("Duplicate date/field")
    vals = df[["count", "severity", "risk"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any():
        raise ValueError("Missing or negative risk/severity/count values")
    if df.empty:
        raise ValueError("Empty dataset")
    return df.sort_values(["date", "count", "field"], ascending=[True, False, True])
