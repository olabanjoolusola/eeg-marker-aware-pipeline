#!/usr/bin/env python3
"""Verify a completed run's immutable hashes, code lineage and deterministic numeric tables."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import pandas as pd

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--compare",type=Path,help="Optional earlier complete run with identical analytical settings")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();repo=Path(__file__).resolve().parents[1];r=a.run
    status=json.loads((r/"run_status.json").read_text())
    if status["status"]!="COMPLETE" or status["all_participants"]!=15:
        raise ValueError("No complete 15-participant evidence")
    m=json.loads((r/"run_manifest.json").read_text())
    for rel,meta in m["outputs"].items():
        f=r/rel
        assert f.stat().st_size==meta["bytes"] and digest(f)==meta["sha256"],rel
    for rel,expected in m["code_sha256"].items():
        assert digest(repo/rel)==expected,rel
    assert digest(repo/"config/pipeline.json")==m["config_sha256"]
    assert digest(repo/"config/ds008496_v1.0.3_manifest.json")==m["input_manifest_sha256"]
    checks=pd.read_csv(r/"input_verification.csv")
    assert len(checks)==78 and checks.match.all()
    markers=pd.read_csv(r/"marker_audit.csv")
    assert len(markers)==15 and markers.pulse_count.sum()==167 and markers.independent_stream_match.all()
    ref=pd.read_csv(r/"estimator_crosscheck.csv")
    assert len(ref)==61 and ref.max_abs_discrepancy.max()<=1e-10
    hc=pd.read_csv(r/"legacy_reference_checks.csv")
    selection=json.loads((r/"selection_verification.json").read_text())
    result=dict(status="PASS",all_participants=15,output_hashes_checked=len(m["outputs"]),
                source_files_checked=len(checks),code_hashes_checked=len(m["code_sha256"]),
                legacy_reference_manifest_sha256=digest(repo/"config/legacy_reference.json"),
                raw_marker_pulses=int(markers.pulse_count.sum()),all_marker_checks=True,
                primary_estimator_max_abs_difference=float(ref.max_abs_discrepancy.max()),
                historical_benchmarks=int(len(hc)),historical_matches=int(hc.within_reported_rounding.sum()),
                selection_verification=selection,repeat_numeric_csvs_checked=0)
    if a.compare:
        prev=a.compare
        assert json.loads((prev/"run_status.json").read_text())["status"]=="COMPLETE"
        numbers=sorted(x.name for x in r.glob("*.csv"))
        changes=[]
        for n in numbers:
            if not (prev/n).is_file():changes.append(n+" (missing)")
            elif digest(r/n)!=digest(prev/n): changes.append(n)
        result["repeat_numeric_csvs_checked"]=len(numbers)
        result["repeat_numeric_csvs_identical"]=len(numbers)-len(changes)
        result["different_numeric_csvs"]=changes
        if changes:raise AssertionError(f"Different numerical tables: {changes}")
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
