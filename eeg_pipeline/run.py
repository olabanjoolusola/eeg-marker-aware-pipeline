"""One data-to-results entry point. No derivative discovery or frozen effect values."""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from dataclasses import asdict
from itertools import product
import json
import logging
from pathlib import Path
import platform
import sys
import datetime as dt
import importlib.metadata as metadata
import hashlib
import os
import traceback
import time

import numpy as np
import pandas as pd
import scipy.stats as ss
import mne
from threadpoolctl import threadpool_limits

from .io import (verify_release, load_recording, extract_markers, independently_check_pulses,
                 reconstruct_phases, first_complete_cycle, compare_event_sources, phase_dict, digest)
from .core import (filter_primary, filter_notch, proxy_thresholds, artifact_metrics, epoch_block,
                   ica_sensitivity, line_noise_ratio, spectral_features, connectivity,
                   independent_wpli, network_summary, welch_epochs, legacy_integral)
from .stats import (infer_between, attach_bh, bh, paired, infer_within_spectral,
                    infer_endpoints, infer_theta_connectivity)

LOG=logging.getLogger(__name__)
ROOT=Path(__file__).resolve().parents[1]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def frame(rows,name,out):
    if not rows:
        raise RuntimeError(f"No rows for required output {name}")
    df=pd.DataFrame(rows)
    df.to_csv(out/f"{name}.csv",index=False,float_format="%.12g")
    return df


def write_df(df,name,out):
    df.to_csv(out/f"{name}.csv",index=False,float_format="%.12g")
    return df


def save_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def environment():
    names=("numpy","scipy","pandas","mne","mne-connectivity","matplotlib","scikit-learn",
           "threadpoolctl","decorator","jinja2","lazy-loader","packaging","pooch","tqdm",
           "netCDF4","cftime","xarray","joblib","platformdirs","requests","urllib3","charset-normalizer",
           "idna","certifi","MarkupSafe","contourpy","cycler","fonttools","kiwisolver","pillow",
           "pyparsing","python-dateutil","pytz","tzdata","six")
    versions={}
    for n in names:
        try: versions[n]=metadata.version(n)
        except metadata.PackageNotFoundError:
            if n!="six": raise
    return dict(python=platform.python_version(),platform=platform.platform(),packages=versions)


def run(root,out,config,manifest):
    hz=config["sampling_hz"]; channels=config["channels"]; bands=config["bands"]
    band_names=list(bands); roi={r:[channels.index(ch) for ch in names] for r,names in config["rois"].items()}
    if sorted(sum(roi.values(),[]))!=list(range(len(channels))):raise ValueError("ROIs must partition channels")
    ac=config["artifact"]; sc=config["spectral"]; cc=config["connectivity"]; bc=config["bootstrap"]
    codes=config["within_active"]["phase_codes"]
    needed=config["within_active"]["n_epochs"]
    cap=sc["cap_seconds"]
    policies=["primary"]+[f"strict{x}" for x in ac["strict_abs_uv"]]+["proxy","ica","notch50"]
    grid=list(product(cc["seconds_grid"],cc["n_grid"],cc["bandwidth_grid"]))
    main=(cc["primary_seconds"],cc["primary_n"],cc["primary_bandwidth"])
    assert main in grid
    config_id=lambda sec,n,bw: f"{sec}s_{n}ep_{bw:g}Hz"
    primary_config=config_id(*main)
    checks=verify_release(root,manifest)
    tables=defaultdict(list)
    tables["input_verification"].extend(checks)
    LOG.info("Verified %d recording and %d metadata files",sum(x["kind"]=="recording" for x in checks),
             sum(x["kind"]=="metadata" for x in checks))
    sets=sorted(root/x["path"] for x in manifest["recordings"] if x["path"].endswith(".set"))
    if len(sets)!=sum(config["n_expected"].values()):raise ValueError("Manifest participant coverage mismatch")
    filt=mne.filter.create_filter(None,sfreq=hz,verbose="WARNING",
                                **{k:v for k,v in config["filter"].items() if k!="pad"})
    LOG.info("FIR coefficients: %d taps (%.6f seconds)",len(filt),len(filt)/hz)
    counts=Counter()
    for set_path in sets:
        rec=load_recording(set_path,channels,hz); s=rec.subject; group=rec.group
        counts[group]+=1
        LOG.info("BEGIN %s %s: %d samples, %d raw channels",s,group,rec.samples,len(rec.labels))
        mp=extract_markers(rec.marker_stream)
        independent=independently_check_pulses(rec.marker_stream,mp)
        sparse, comparisons=compare_event_sources(rec,mp,config["marker_matching_tolerance_samples"])
        base,tasks=reconstruct_phases(mp,rec.samples,group)
        cycle=first_complete_cycle(tasks,codes) if group=="Active" else []
        possible_cycles=sum([x.code for x in tasks[i:i+len(codes)]]==codes and
                            all(x.closing_position is not None for x in tasks[i:i+len(codes)])
                            for i in range(len(tasks)-len(codes)+1)) if group=="Active" else 0
        subj=dict(subject=s,group=group,samples=rec.samples,sampling_hz=hz,recording_seconds=rec.samples/hz,
                  raw_channels=len(rec.labels),eeg_channels=len(channels))
        tables["marker_audit"].append(dict(**subj,**independent,**sparse,n_signed_baselines=len(base),
            task_markers=len(tasks),complete_active_cycles=possible_cycles,
            first_cycle_position=cycle[0].marker_position if cycle else None,
            repeated_task_codes=sum(a.code==b.code for a,b in zip(tasks,tasks[1:])),
            baseline_A_seconds=(base[0].stop-base[0].start)/hz,
            baseline_B_seconds=(base[1].stop-base[1].start)/hz,
            first_task_seconds=(tasks[0].stop-tasks[0].start)/hz,
            phase_order_verified=True))
        tables["source_event_comparison"].extend(comparisons)
        for m in mp:
            tables["markers"].append(dict(subject=s,group=group,**asdict(m),code=m.code,onset_seconds=m.sample/hz))
        for phase in base+tasks:
            tables["intervals"].append(phase_dict(phase,s,group,hz))
        for phase in cycle:
            tables["first_cycle"].append(phase_dict(phase,s,group,hz))
        # Direct raw windows around one baseline opening/closing and first/terminal task.
        for m in [mp[0],mp[1],mp[4],mp[-1]]:
            for j in range(max(0,m.sample-1),min(rec.samples,m.sample+2)):
                i,t,v=rec.marker_stream[:,j]
                tables["raw_marker_spotcheck"].append(dict(subject=s,group=group,marker_position=m.position,
                    sample=j,relative_to_onset=j-m.sample,index=int(i),marker_type=int(t),value=int(v)))
        x=filter_primary(rec.eeg_uv,hz,config["filter"])
        if not np.isfinite(x).all():raise ValueError("Nonfinite processed EEG")
        if np.max(abs(x.mean(axis=0)))>1e-8:raise AssertionError("Average reference failure")
        notched,notch_ratio=filter_notch(rec.eeg_uv,hz,config["filter"],ac)
        limit,full=proxy_thresholds(x,hz,channels,ac["proxy_robust_z"])
        a=np.max(abs(full),axis=(1,2)); p=np.max(np.ptp(full,axis=-1),axis=1)
        raw_metrics=artifact_metrics(full,hz,channels)
        primary_full=(a<=ac["primary_abs_uv"])&(p<=ac["primary_ptp_uv"])
        interp=rec.interpolation
        interp_nonzero=int(np.count_nonzero(interp)) if interp is not None else None
        tables["recording_qc"].append(dict(**subj,complete_2s_windows=len(full),
            primary_clean=int(primary_full.sum()),primary_retention=float(primary_full.mean()),
            strict150_clean=int(((a<=150)&(p<=300)).sum()),
            strict100_clean=int(((a<=100)&(p<=200)).sum()),
            proxy_clean=int((primary_full&np.all(raw_metrics<=limit[None,:],axis=1)).sum()),
            frontal_slow_log_limit=float(limit[0]),high_freq_log_limit=float(limit[1]),transient_log_limit=float(limit[2]),
            line_50hz_to_neighbor_ratio=line_noise_ratio(rec.eeg_uv-rec.eeg_uv.mean(axis=0),hz),
            after_50hz_notch_to_neighbor_ratio=notch_ratio,interpolation_nonzero_samples=interp_nonzero))
        for ch,raw_ch,filtered_ch in zip(channels,rec.eeg_uv,x):
            tables["channel_qc"].append(dict(subject=s,group=group,channel=ch,
                raw_std_uv=float(raw_ch.std()),filtered_std_uv=float(filtered_ch.std()),
                finite=True,flat_filtered=bool(filtered_ch.std()<1e-8)))
        # ICA fit is independent of experimental phase/outcomes.
        ica,ica_qc,components=ica_sensitivity(x,hz,channels,full,ac)
        tables["ica_audit"].append(dict(subject=s,group=group,**ica_qc))
        tables["ica_components"].extend(dict(subject=s,group=group,**row) for row in components)
        LOG.info("%s marker pulses=%d, EEGLAB=%d, BIDS=%d; primary retention %.3f; ICA %s",
                 s,len(mp),sparse["embedded_event_entries"],sparse["bids_event_rows"],
                 primary_full.mean(),ica_qc["status"])
        del full,raw_metrics,a,p,rec.eeg_uv
        phases=base+[tasks[0]]
        # Local helpers write explicit selection linkage instead of guessing a CSV by shape.
        def record_selected(block,n,policy,design,scenario,state):
            epochs,starts=block.select(n)
            for k,start in enumerate(starts):
                tables["epoch_selection"].append(dict(subject=s,group=group,policy=policy,design=design,
                    scenario=scenario,state=state,code=block.phase.code,marker_position=block.phase.marker_position,
                    selection_rank=k+1,start_sample=int(start),stop_sample=int(start+round(block.seconds*hz)),
                    phase_start=block.phase.start,phase_stop=block.phase.stop,seconds=block.seconds))
            return epochs
        def availability(policy,design,scenario,state,block,required=None):
            row=dict(subject=s,group=group,policy=policy,design=design,scenario=scenario,state=state,
                marker_position=block.phase.marker_position,code=block.phase.code,seconds=block.seconds,
                candidates=len(block.epochs),eligible=block.available,required=required,
                feasible=block.available>=required if required is not None else block.available>0)
            tables["epoch_availability"].append(row)
        def write_candidates(b,policy,state,design):
            for k,(start,a,p,eligible) in enumerate(zip(b.starts,b.max_abs,b.max_ptp,b.clean)):
                row=dict(subject=s,group=group,policy=policy,design=design,state=state,code=b.phase.code,
                         marker_position=b.phase.marker_position,start_sample=int(start),
                         stop_sample=int(start+round(b.seconds*hz)),max_abs_uv=float(a),
                         max_ptp_uv=float(p),eligible=bool(eligible))
                if policy=="proxy":
                    row.update(frontal_slow_log=float(b.proxy_metrics[k,0]),high_freq_log=float(b.proxy_metrics[k,1]),
                               transient_log=float(b.proxy_metrics[k,2]))
                tables["epoch_candidates"].append(row)

        for policy in policies:
            y=ica if policy=="ica" else notched if policy=="notch50" else x
            if y is None:
                tables["policy_coverage"].append(dict(subject=s,group=group,policy=policy,status=ica_qc["status"]))
                # Explicit missing status rather than silently falling back to primary.
                continue
            tables["policy_coverage"].append(dict(subject=s,group=group,policy=policy,status="processed"))
            blocks={p.name:epoch_block(y,p,hz,2,cap,channels,policy,ac,limit) for p in phases}
            for name,b in blocks.items():
                write_candidates(b,policy,name,"between")
            common=min(sc["max_epochs"],*(b.available for b in blocks.values()))
            pair_n={name:min(sc["max_epochs"],blocks[name].available,blocks["task"].available) for name in ("A","B")}
            # Independent physiology check: same number of baseline windows, no task data involved.
            b_n=min(blocks["A"].available,blocks["B"].available,sc["max_epochs"])
            tables["matched_counts"].append(dict(subject=s,group=group,policy=policy,
                available_A=blocks["A"].available,available_B=blocks["B"].available,
                available_task=blocks["task"].available,pair_A_task=pair_n["A"],pair_B_task=pair_n["B"],
                common_three_state=common,baseline_only_match=b_n))
            if policy=="primary" and min(b_n,common)<2:
                raise ValueError(f"{s}: primary spectral matching failed")
            if b_n>=2:
                fbase={}
                for name in ("A","B"):
                    be=record_selected(blocks[name],b_n,policy,"baseline_validation","baseline_match",name)
                    fbase[name]=spectral_features(be,hz,bands,roi)
                pidx=band_names.index("Alpha")
                for metric in ("alpha_1_45","alpha_4_30"):
                    va=fbase["A"]["alpha_1_45"] if metric=="alpha_1_45" else fbase["A"]["relative"][:,pidx]
                    vb=fbase["B"]["alpha_1_45"] if metric=="alpha_1_45" else fbase["B"]["relative"][:,pidx]
                    tables["baseline_posterior"].append(dict(subject=s,group=group,policy=policy,metric=metric,
                        n_epochs=b_n,n_A=b_n,n_B=b_n,A=float(va[roi["P"]].mean()),B=float(vb[roi["P"]].mean())))
                    if policy=="primary":
                        for j,ch in enumerate(channels):
                            tables["baseline_channels"].append(dict(subject=s,group=group,metric=metric,channel=ch,A=float(va[j]),B=float(vb[j])))
            def add_spectral(states,design,n,baselines=("A","B")):
                for base_name in baselines:
                    for r in roi:
                        task=states["task"]["rois"][r]; ref=states[base_name]["rois"][r]
                        for j,b in enumerate(band_names):
                            values={
                                "relative":task["relative"][j]-ref["relative"][j],
                                "absolute_uv2":task["absolute"][j]-ref["absolute"][j],
                                "absolute_log_ratio":np.log(task["absolute"][j]/ref["absolute"][j]),
                                "aperiodic_residual_db":task["aperiodic_residual_db"][j]-ref["aperiodic_residual_db"][j],
                                "legacy_abs_log":np.log(task["legacy_absolute_median"][j]/ref["legacy_absolute_median"][j])
                            }
                            for metric,value in values.items():
                                tables["spectral_changes"].append(dict(subject=s,group=group,policy=policy,design=design,
                                    baseline=base_name,n_epochs=n,metric=metric,band=b,roi=r,value=float(value)))
            if common>=2:
                states={}
                for name,b in blocks.items():
                    availability(policy,"spectral","common",name,b,common)
                    ep=record_selected(b,common,policy,"spectral","common",name)
                    f=spectral_features(ep,hz,bands,roi,sc["window"]);states[name]=f
                    for j,ch in enumerate(channels):
                        tables["aperiodic_fit"].append(dict(subject=s,group=group,policy=policy,state=name,channel=ch,
                            n_epochs=common,exponent=float(f["aperiodic_exponent"][j]),r2_inlier=float(f["fit_r2"][j]),
                            retained_bins=int(f["fit_bins"][j])))
                        for k,band in enumerate(band_names):
                            tables["spectral_channel_states"].append(dict(subject=s,group=group,policy=policy,state=name,
                                channel=ch,band=band,n_epochs=common,relative=float(f["relative"][j,k]),
                                absolute_uv2=float(f["absolute"][j,k]),aperiodic_residual_db=float(f["aperiodic"][j,k])))
                add_spectral(states,"common",common)
            if policy=="primary":
                # Historical baseline validation: median of half-open per-epoch alpha/1--45,
                # all eligible windows per baseline independently, with no task outcome.
                old_alpha={}
                for name in ("A","B"):
                    ep,_=blocks[name].select()
                    ff,pp=welch_epochs(ep,hz,"hann")
                    old=(legacy_integral(ff,pp,8,13)/legacy_integral(ff,pp,1,45,True))
                    old_alpha[name]=np.median(old,axis=0)
                tables["baseline_posterior"].append(dict(subject=s,group=group,policy="primary",metric="legacy_alpha_1_45",n_epochs=b_n,n_A=blocks["A"].available,n_B=blocks["B"].available,
                    A=float(old_alpha["A"][roi["P"]].mean()),B=float(old_alpha["B"][roi["P"]].mean())))
                # Historical estimand, estimated explicitly rather than copied from the old consolidation.
                for ref,n in pair_n.items():
                    if n<2: raise ValueError(f"{s}: legacy paired exposure failed")
                    pair={}
                    for name in (ref,"task"):
                        ep=record_selected(blocks[name],n,policy,"spectral",f"legacy_pair_{ref}",name)
                        pair[name]=spectral_features(ep,hz,bands,roi,sc["window"])
                    add_spectral(pair,"separate_pair",n,(ref,))

            # Complete connectivity grid: show unavailable settings, and use common A/B/task cohorts.
            settings_grid=grid if policy=="primary" else [main]
            caches={2:blocks}
            for sec,n,bw in settings_grid:
                cid=config_id(sec,n,bw)
                if sec*n>cap:
                    tables["connectivity_coverage"].append(dict(subject=s,group=group,policy=policy,scenario=cid,
                        seconds=sec,n_epochs=n,bandwidth=bw,feasible=False,reason="requested exposure exceeds 30s cap"))
                    continue
                if sec not in caches:
                    caches[sec]={p.name:epoch_block(y,p,hz,sec,cap,channels,policy,ac,limit) for p in phases}
                bb=caches[sec]
                enough=all(b.available>=n for b in bb.values())
                for name,b in bb.items():availability(policy,"connectivity",cid,name,b,n)
                tables["connectivity_coverage"].append(dict(subject=s,group=group,policy=policy,scenario=cid,
                    seconds=sec,n_epochs=n,bandwidth=bw,available_A=bb["A"].available,
                    available_B=bb["B"].available,available_task=bb["task"].available,feasible=enough,
                    reason="complete" if enough else "insufficient eligible windows"))
                if not enough:
                    if policy=="primary" and (sec,n,bw)==main:
                        raise ValueError(f"{s}: primary fixed-nine connectivity is not feasible")
                    continue
                net={}
                for name,b in bb.items():
                    ep=record_selected(b,n,policy,"connectivity",cid,name)
                    mat,edge=connectivity(ep,hz,bands,bw,cc)
                    if policy=="primary" and (sec,n,bw)==main:
                        check=independent_wpli(ep,hz,bands,bw)
                        err=float(np.max(abs(check-edge)))
                        if err>1e-10:raise AssertionError(f"{s} independent connectivity math discrepancy {err}")
                        tables["estimator_crosscheck"].append(dict(subject=s,group=group,state=name,n_epochs=n,
                            n_edges=len(edge),n_bands=len(bands),max_abs_discrepancy=err))
                        upper=np.triu_indices(len(channels),1)
                        for j,(a,b) in enumerate(zip(*upper)):
                            for k,band in enumerate(band_names):
                                tables["primary_edges"].append(dict(subject=s,group=group,state=name,band=band,
                                    channel_i=channels[a],channel_j=channels[b],value=float(edge[j,k])))
                    for k,b in enumerate(band_names):
                        net[(name,b)]=network_summary(mat[k],channels,roi)
                for ref in ("A","B"):
                    for b in band_names:
                        for (typ,feature),v in net[("task",b)].items():
                            tables["connectivity_changes"].append(dict(subject=s,group=group,policy=policy,scenario=cid,
                                seconds=sec,n_epochs=n,bandwidth=bw,baseline=ref,band=b,
                                feature_type=typ,feature=feature,value=v-net[(ref,b)][(typ,feature)]))

            # Within-Active first *structural* complete cycle: first nine eligible epochs per phase.
            if cycle:
                within={p.code:epoch_block(y,p,hz,2,None,channels,policy,ac,limit) for p in cycle}
                for name,b in within.items():
                    availability(policy,"within","fixed9",name,b,needed)
                    # Candidate list may be long; record all candidates and reasons, not only selected.
                    write_candidates(b,policy,name,"within")
                complete=all(b.available>=needed for b in within.values())
                tables["within_coverage"].append(dict(subject=s,group=group,policy=policy,feasible=complete,
                    **{f"available_{k}":v.available for k,v in within.items()}))
                if not complete:
                    if policy=="primary": raise ValueError(f"{s}: primary first-cycle fixed9 not feasible")
                    continue
                for phase,b in within.items():
                    ep=record_selected(b,needed,policy,"within","fixed9",phase)
                    f=spectral_features(ep,hz,bands,roi,sc["window"])
                    for r in roi:
                        for j,band in enumerate(band_names):
                            v=f["rois"][r]
                            metrics={"relative":v["relative"][j],"absolute_uv2":v["absolute"][j],
                                "log_absolute":np.log(v["absolute"][j]),"aperiodic_residual_db":v["aperiodic_residual_db"][j]}
                            for metric,value in metrics.items():
                                tables["within_spectral"].append(dict(subject=s,group=group,policy=policy,phase=phase,
                                    metric=metric,band=band,roi=r,value=float(value),n_epochs=needed))
                    if policy=="primary":
                        # Historical Hamming/half-open within-phase metric, separate sensitivity.
                        ff,pp=welch_epochs(ep,hz,"hamming")
                        total=legacy_integral(ff,pp,4,30,True)
                        for j,(band,(lo,hi)) in enumerate(bands.items()):
                            lr=(legacy_integral(ff,pp,lo,hi,band=="Beta")/total).mean(axis=0)
                            for r,ids in roi.items():
                                tables["within_spectral"].append(dict(subject=s,group=group,policy=policy,phase=phase,
                                    metric="legacy_relative",band=band,roi=r,value=float(lr[ids].mean()),n_epochs=needed))
                        for j,ch in enumerate(channels):
                            for k,band in enumerate(band_names):
                                tables["within_channels"].append(dict(subject=s,phase=phase,channel=ch,band=band,
                                    relative=float(f["relative"][j,k]),absolute_uv2=float(f["absolute"][j,k]),
                                    aperiodic_residual_db=float(f["aperiodic"][j,k])))
                        for r,ids in roi.items():
                            for q,freq in enumerate(f["f"]):
                                if 1<=freq<=45:
                                    tables["within_psd"].append(dict(subject=s,phase=phase,roi=r,freq_hz=float(freq),
                                        psd_uv2_per_hz=float(f["mean_psd"][ids,q].mean())))
                    if phase in (codes[0],codes[-1]):
                        mat,edge=connectivity(ep,hz,{"Theta":bands["Theta"]},cc["primary_bandwidth"],cc)
                        if policy=="primary":
                            err=float(np.max(abs(independent_wpli(ep,hz,{"Theta":bands["Theta"]},cc["primary_bandwidth"])-edge)))
                            if err>1e-10:raise AssertionError("Within estimator discrepancy")
                            tables["estimator_crosscheck"].append(dict(subject=s,group=group,state=phase,n_epochs=needed,
                                n_edges=len(edge),n_bands=1,max_abs_discrepancy=err))
                        for (typ,feature),value in network_summary(mat[0],channels,roi).items():
                            tables["within_connectivity"].append(dict(subject=s,group=group,policy=policy,phase=phase,
                                band="Theta",feature_type=typ,feature=feature,value=value))
        LOG.info("END %s; primary matched A/B/task=%s",s,
                 [r for r in tables["matched_counts"] if r["subject"]==s and r["policy"]=="primary"][0])
        del x,ica,notched
    if dict(counts)!=config["n_expected"]:raise ValueError(f"Cohort mismatch: {counts}")
    LOG.info("All %d participants completed; generating explicit output tables",sum(counts.values()))
    # Write every participant-level table, then derive all statistics from those exact table objects.
    dfs={name:frame(rows,name,out) for name,rows in tables.items() if rows}
    # Baseline-only physiology.
    b_results=[]
    for (policy,metric),df in dfs["baseline_posterior"].groupby(["policy","metric"]):
        if len(df)<2: continue
        d=df.B.to_numpy()-df.A.to_numpy()
        row=dict(policy=policy,metric=metric,mean_A=float(df.A.mean()),mean_B=float(df.B.mean()),
                 positive_B_minus_A=int((d>0).sum()))
        row.update(paired(d,bc,("baseline",policy,metric)))
        row["wilcoxon_p"]=float(ss.wilcoxon(d,alternative="two-sided",method="exact").pvalue)
        b_results.append(row)
    write_df(pd.DataFrame(b_results),"baseline_inference",out)
    spec=dfs["spectral_changes"]
    spec_ref=spec[(spec.policy=="primary")&(spec.design=="common")]
    sp_stats=infer_between(spec,["policy","design","metric","baseline","band","roi"],bc,
                          ["policy","design","metric","baseline"],reference=spec_ref)
    sp_stats=attach_bh(sp_stats,["policy","design","metric"],"q_across_baselines")
    write_df(sp_stats,"spectral_inference",out)
    con=dfs["connectivity_changes"]
    ref=con[(con.policy=="primary")&(con.scenario==primary_config)]
    con_stats=infer_between(con,["policy","scenario","seconds","n_epochs","bandwidth","baseline","band","feature_type","feature"],
                            bc,["policy","scenario","baseline","feature_type"],reference=ref)
    con_stats=attach_bh(con_stats,["policy","scenario","feature_type"],"q_across_baselines")
    write_df(con_stats,"connectivity_inference",out)
    # Grid completeness includes structurally impossible and ICA-failed settings.
    cov=dfs["connectivity_coverage"]
    coverage=[]
    for policy in policies:
        for sec,n,bw in grid if policy=="primary" else [main]:
            cid=config_id(sec,n,bw)
            z=cov[(cov.policy==policy)&(cov.scenario==cid)]
            feasible=z[z.feasible]
            eligible_a=int((feasible.group=="Active").sum());eligible_b=int((feasible.group=="Passive").sum())
            coverage.append(dict(policy=policy,scenario=cid,seconds=sec,n_epochs=n,bandwidth=bw,
                exposure_sec=sec*n,n_active=eligible_a,n_passive=eligible_b,
                all15=(eligible_a,eligible_b)==(8,7),
                status="structurally_infeasible" if sec*n>cap else ("complete" if (eligible_a,eligible_b)==(8,7) else "subset_or_unavailable")))
    write_df(pd.DataFrame(coverage),"connectivity_grid_coverage",out)
    # Primary-only and all-scenario scope checks.
    within=dfs["within_spectral"]
    omni,pairs=infer_within_spectral(within,bc,codes)
    write_df(omni,"within_omnibus",out);write_df(pairs,"within_pairwise",out)
    old=within[within.metric=="legacy_relative"].copy()
    old["metric"]="relative"
    legacy_omni,legacy_pairs=infer_within_spectral(old,bc,codes)
    write_df(legacy_omni,"legacy_within_omnibus",out)
    write_df(legacy_pairs,"legacy_within_pairwise",out)
    ep=infer_endpoints(within,bc,codes);write_df(ep,"within_endpoint_sensitivity",out)
    theta=infer_theta_connectivity(dfs["within_connectivity"],bc,codes)
    write_df(theta,"within_theta_connectivity",out)
    # Cross-baseline agreement of participant-level global changes.
    cross=[]
    for band in band_names:
        z=ref[(ref.band==band)&(ref.feature_type=="global")].pivot(index="subject",columns="baseline",values="value")
        cross.append(dict(band=band,n=len(z),pearson_r=float(ss.pearsonr(z.A,z.B).statistic),
            spearman_r=float(ss.spearmanr(z.A,z.B).statistic),sign_agree=int((np.sign(z.A)==np.sign(z.B)).sum())))
    write_df(pd.DataFrame(cross),"connectivity_baseline_agreement",out)
    # Assert final primary sample sizes and exact permutation enumerations before any report.
    sp=sp_stats[(sp_stats.policy=="primary")&(sp_stats.design=="common")&(sp_stats.metric=="relative")]
    cg=con_stats[(con_stats.policy=="primary")&(con_stats.scenario==primary_config)]
    assert len(sp)==18 and (sp.coverage=="all15").all() and (sp.permutation_count==6435).all()
    assert len(cg)==78 and (cg.coverage=="all15").all() and (cg.permutation_count==6435).all()
    assert len(omni)==9 and len(pairs)==54 and (pairs.permutation_count==256).all()
    sel=dfs["epoch_selection"]
    assert (sel.start_sample>=sel.phase_start).all() and (sel.stop_sample<=sel.phase_stop).all()
    pri=sel[(sel.policy=="primary")&(sel.design=="connectivity")&(sel.scenario==primary_config)]
    assert len(pri)==15*3*main[1] and (pri.groupby(["subject","state"]).size()==main[1]).all()
    wc=sel[(sel.policy=="primary")&(sel.design=="within")]
    assert len(wc)==8*4*needed and (wc.groupby(["subject","state"]).size()==needed).all()
    candidates=dfs["epoch_candidates"]
    primary_candidates=candidates[candidates.policy=="primary"]
    for (subject,design,scenario,state),block in sel[sel.policy=="primary"].groupby(["subject","design","scenario","state"]):
        # All primary 2-s selections are recomputed from the explicit eligibility table.
        if block.seconds.iloc[0]!=2: continue
        design_cand="within" if design=="within" else "between"
        eligible=primary_candidates[(primary_candidates.subject==subject)&(primary_candidates.design==design_cand)&
                                    (primary_candidates.state==state)&primary_candidates.eligible].sort_values("start_sample")
        expected=eligible.start_sample.to_numpy()[:len(block)]
        observed=block.sort_values("selection_rank").start_sample.to_numpy()
        if not np.array_equal(expected,observed):
            raise AssertionError(f"Non-earliest primary selection {subject}/{design}/{scenario}/{state}")
    selection_audit=dict(all_selected_epochs_phase_contained=True,earliest_primary_two_second_checks=True,
                         common_task_used_for_both_baselines=True,total_selection_rows=len(sel),
                         primary_fixed9_rows=len(pri),within_first_cycle_rows=len(wc))
    save_json(out/"selection_verification.json",selection_audit)
    summary=dict(status="ANALYSIS_COMPLETE",participants=dict(counts),recording_files_verified=sum(x['kind']=='recording' for x in checks),metadata_files_verified=sum(x['kind']=='metadata' for x in checks),
        reconstructed_pulses=int(dfs["marker_audit"].pulse_count.sum()),embedded_event_rows=int(dfs["marker_audit"].embedded_event_entries.sum()),
        bids_event_rows=int(dfs["marker_audit"].bids_event_rows.sum()),marker_crosschecks_passed=int(dfs["marker_audit"].independent_stream_match.sum()),
        filter_taps=len(filt),filter_seconds=len(filt)/hz,epoch_length_seconds=2,
        primary_connectivity_scenario=primary_config,primary_connectivity_epochs=int(len(pri)),within_active_epochs=int(len(wc)),
        estimator_crosschecks=len(dfs["estimator_crosscheck"]),estimator_max_abs_discrepancy=float(dfs["estimator_crosscheck"].max_abs_discrepancy.max()),
        primary_spectral_tests=int(len(sp)),primary_connectivity_tests=int(len(cg)),within_omnibus_tests=int(len(omni)),
        within_pairwise_tests=int(len(pairs)),boot_replicates=bc["replicates"],
        generated_csvs=sorted(p.name for p in out.glob("*.csv")))
    save_json(out/"summary.json",summary)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=os.environ.get("EEG_DATA_ROOT"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=ROOT/"config/pipeline.json")
    p.add_argument("--manifest",type=Path,default=ROOT/"config/ds008496_v1.0.3_manifest.json")
    args=p.parse_args(argv)
    if args.data_root is None:p.error("Specify --data-root or EEG_DATA_ROOT")
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()):p.error("Output directory must be new/empty (prevents stale result reuse)")
    out.mkdir(parents=True,exist_ok=True)
    logging.Formatter.converter=time.gmtime
    logging.basicConfig(level=logging.INFO,format="%(asctime)sZ %(levelname)s %(message)s",
        handlers=[logging.FileHandler(out/"execution.log",encoding="utf-8"),logging.StreamHandler(sys.stdout)],force=True)
    logging.captureWarnings(True)
    started=utc()
    save_json(out/"run_status.json",{"status":"RUNNING","started_utc":started})
    try:
        c=json.loads(args.config.read_text()); m=json.loads(args.manifest.read_text())
        save_json(out/"configuration.json",c);save_json(out/"environment.json",environment())
        LOG.info("Start UTC %s; source release %s; Python %s",started,m["openneuro_version"],platform.python_version())
        with threadpool_limits(limits=1):
            result=run(Path(args.data_root).resolve(),out,c,m)
            from .report import make_report
            make_report(out,c,result)
        LOG.info("All analytical and report gates passed; %d participants, %d markers",sum(result["participants"].values()),result["reconstructed_pulses"])
        hashes={str(f.relative_to(out)):dict(bytes=f.stat().st_size,sha256=digest(f)) for f in sorted(out.rglob("*"))
                if f.is_file() and f.name not in {"run_status.json","run_manifest.json","execution.log"}}
        code_files=sorted((ROOT/"eeg_pipeline").glob("*.py"))
        save_json(out/"run_manifest.json",dict(started_utc=started,finished_utc=utc(),
            config_sha256=digest(args.config),input_manifest_sha256=digest(args.manifest),
            code_sha256={str(f.relative_to(ROOT)):digest(f) for f in code_files},outputs=hashes))
        save_json(out/"run_status.json",{"status":"COMPLETE","started_utc":started,"finished_utc":utc(),
            "all_participants":sum(result["participants"].values()),"manifest":"run_manifest.json"})
    except Exception as exc:
        LOG.exception("FAILED: %s",exc)
        save_json(out/"run_status.json",{"status":"FAILED","started_utc":started,"finished_utc":utc(),"error":str(exc)})
        raise

if __name__=="__main__":
    main()
