"""Strict input lineage, EEGLAB loading, and marker reconstruction."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.io import loadmat


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify_release(root: Path, manifest: dict) -> list[dict]:
    """Verify bytes against the original public release, not just a file count."""
    checks = []
    for item in manifest["recordings"]:
        path = root / item["path"]
        size = path.stat().st_size if path.is_file() else -1
        observed = digest(path) if size == item["size_bytes"] else None
        checks.append(dict(path=item["path"], kind="recording", expected=item["sha256"],
                           observed=observed, size_bytes=size,
                           match=size == item["size_bytes"] and observed == item["sha256"]))
    for item in manifest["metadata"]:
        path = root / item["path"]
        if path.is_file():
            b = path.read_bytes()
            observed = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
        else:
            observed = None
        checks.append(dict(path=item["path"], kind="metadata", expected=item["git_blob_sha1"],
                           observed=observed, size_bytes=path.stat().st_size if path.is_file() else -1,
                           match=observed == item["git_blob_sha1"]))
    failed = [r["path"] for r in checks if not r["match"]]
    if failed:
        raise ValueError("Public-release manifest mismatch: " + ", ".join(failed))
    return checks


def _text(v) -> str:
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, str):
        return v
    a = np.asarray(v)
    if a.size == 1:
        return str(a.item())
    return "".join(a.ravel().astype(str))


@dataclass
class Recording:
    subject: str
    group: str
    hz: float
    samples: int
    labels: list[str]
    eeg_uv: np.ndarray
    marker_stream: np.ndarray
    embedded: list[dict]
    bids: pd.DataFrame
    channel_units: dict
    interpolation: np.ndarray | None


def load_recording(set_path: Path, channels: list[str], expected_hz: float) -> Recording:
    """Read continuous MATLAB v5 .set and little-endian float32 .fdt, using named channels."""
    name = set_path.name
    subject = set_path.parent.parent.name
    if name == f"{subject}_task-activeai_eeg.set":
        group = "Active"
    elif name == f"{subject}_task-passiveai_eeg.set":
        group = "Passive"
    else:
        raise ValueError(f"Unexpected recording naming: {name}")
    mat = loadmat(set_path, squeeze_me=True, struct_as_record=False,
                  variable_names=["EEG","nbchan","pnts","trials","srate","chanlocs","data","event"])
    if "EEG" in mat:
        obj = mat["EEG"]
        mat = {k:getattr(obj,k) for k in ("nbchan","pnts","trials","srate","chanlocs","data","event")
               if hasattr(obj,k)}
    c, n, hz = int(mat["nbchan"]), int(mat["pnts"]), float(mat["srate"])
    if int(mat["trials"]) != 1 or hz != expected_hz:
        raise ValueError(f"{subject}: expected continuous EEG at {expected_hz:g} Hz")
    labels = [_text(x.labels).strip() for x in np.atleast_1d(mat["chanlocs"]).ravel()]
    if len(labels) != c or len(set(labels)) != c:
        raise ValueError(f"{subject}: channel count or uniqueness mismatch")
    fdt = set_path.with_suffix(".fdt")
    if _text(mat["data"]).strip() != fdt.name or fdt.stat().st_size != 4*c*n:
        raise ValueError(f"{subject}: unexpected FDT reference or file length")
    stem = str(set_path).removesuffix("_eeg.set")
    tsv = pd.read_csv(stem+"_channels.tsv", sep="\t", keep_default_na=False)
    if list(tsv["name"]) != labels:
        raise ValueError(f"{subject}: EEGLAB and BIDS channel ordering differs")
    eeg_names = list(tsv.loc[tsv.type=="EEG","name"])
    if set(eeg_names) != set(channels):
        raise ValueError(f"{subject}: expected the same 14 named EEG channels")
    units = dict(zip(tsv.name,tsv.units))
    if any(units[ch].lower().replace("µ","u").replace("μ","u") != "uv" for ch in channels):
        raise ValueError(f"{subject}: expected EEG source units of microvolts")
    full = np.memmap(fdt, dtype="<f4", mode="r", shape=(c,n), order="F")
    x = np.array(full[[labels.index(ch) for ch in channels]], dtype=np.float64)
    marker_names = ["MarkerIndex","MarkerType","MarkerValueInt"]
    marker = np.array(full[[labels.index(ch) for ch in marker_names]], dtype=np.float64)
    interp = np.array(full[labels.index("INTERPOLATED")]) if "INTERPOLATED" in labels else None
    del full
    if not np.isfinite(x).all() or not np.isfinite(marker).all():
        raise ValueError(f"{subject}: non-finite EEG/marker values")
    embedded=[]
    for e in np.atleast_1d(mat.get("event",[])).ravel():
        if not hasattr(e,"latency"):
            raise ValueError(f"{subject}: malformed EEGLAB event entry")
        embedded.append({"latency_1based":float(e.latency),
                         "type": _text(getattr(e,"type",""))})
    bids=pd.read_csv(stem+"_events.tsv",sep="\t")
    return Recording(subject,group,hz,n,labels,x,marker,embedded,bids,units,interp)


@dataclass(frozen=True)
class Marker:
    sample: int
    end_sample_exclusive: int
    index: int
    marker_type: int
    value: int
    position: int

    @property
    def code(self):
        return f"T{self.marker_type}_V{self.value}"


def extract_markers(stream: np.ndarray) -> list[Marker]:
    """One pulse per contiguous run of an identical nonzero signed tuple.
    Adjacent distinct tuples are separate events; duplicate code/index at
    different times is not silently merged. Indices must be integer-valued.
    """
    stream = np.asarray(stream)
    if stream.ndim!=2 or stream.shape[0]!=3 or not np.isfinite(stream).all():
        raise ValueError("Invalid MarkerIndex/MarkerType/MarkerValueInt shape or values")
    nonzero = np.flatnonzero(stream[0]!=0)
    if not nonzero.size:
        raise ValueError("No nonzero MarkerIndex pulses")
    tuples=stream[:,nonzero].T
    if not np.equal(tuples,np.rint(tuples)).all():
        raise ValueError("Noninteger pulse code")
    split=np.r_[True, (np.diff(nonzero)!=1) | np.any(np.diff(tuples,axis=0)!=0,axis=1)]
    starts=np.flatnonzero(split)
    ends=np.r_[starts[1:],len(nonzero)]-1
    return [Marker(int(nonzero[a]),int(nonzero[b])+1,*map(int,tuples[a]),k+1)
            for k,(a,b) in enumerate(zip(starts,ends))]


def independently_check_pulses(stream: np.ndarray, markers: list[Marker]) -> dict:
    """Different reconstruction: detect run starts by comparing adjacent raw samples."""
    present=stream[0]!=0
    transition=np.r_[True, np.any(stream[:,1:]!=stream[:,:-1],axis=0)]
    observed=np.flatnonzero(present & transition)
    assert np.array_equal(observed,[m.sample for m in markers]), "Marker onset disagreement"
    # Check the entire stream, not just onset rows; no omitted active samples.
    covered=np.zeros(stream.shape[1],dtype=bool)
    for m in markers:
        code=np.array([m.index,m.marker_type,m.value])[:,None]
        assert (stream[:,m.sample:m.end_sample_exclusive]==code).all()
        assert not covered[m.sample:m.end_sample_exclusive].any()
        covered[m.sample:m.end_sample_exclusive]=True
    assert np.array_equal(covered,present)
    return dict(raw_nonzero_samples=int(present.sum()),pulse_count=len(markers),
                multi_sample_runs=sum(m.end_sample_exclusive-m.sample>1 for m in markers),
                orphan_type_value_samples=int(np.sum(~present & np.any(stream[1:]!=0,axis=0))),
                independent_stream_match=True)


@dataclass(frozen=True)
class Phase:
    name: str
    code: str
    start: int
    stop: int
    marker_position: int
    closing_position: int | None
    end_source: str


def reconstruct_phases(markers: list[Marker], n_samples: int, group: str) -> tuple[list[Phase],list[Phase]]:
    """Strict signed T2 pairing; consecutive T1 timing; no inferred behavioral semantics."""
    if any(m.sample<0 or m.end_sample_exclusive>n_samples for m in markers):
        raise ValueError("Marker outside recording")
    if any(a.sample>=b.sample for a,b in zip(markers,markers[1:])):
        raise ValueError("Unordered, coincident, or overlapping markers")
    if len({m.index for m in markers})!=len(markers):
        raise ValueError("Repeated signed index: ambiguous pairing; inspect manually")
    baselines=[]; t1=[]; opened=None; seen_tasks=False
    for m in markers:
        if m.marker_type==2:
            if seen_tasks:
                raise ValueError("Unexpected T2 after T1 onset")
            if m.index>0:
                if opened is not None:
                    raise ValueError("Overlapping/unclosed baseline starts")
                opened=m
            elif m.index<0:
                if opened is None or opened.index!=-m.index or opened.code!=m.code:
                    raise ValueError("Missing or mismatched signed baseline boundary")
                phase_name={"T2_V1":"A","T2_V3":"B"}.get(m.code)
                if phase_name is None:
                    raise ValueError("Unknown baseline code")
                baselines.append(Phase(phase_name,m.code,opened.sample,m.sample,
                                       opened.position,m.position,"matching_negative_index"))
                opened=None
        elif m.marker_type==1:
            if opened is not None or m.index<=0:
                raise ValueError("T1 before baseline closure or nonpositive T1 index")
            if m.value not in [1,2,3,4]:
                raise ValueError("Unexpected T1 code")
            seen_tasks=True; t1.append(m)
        else:
            raise ValueError("Unknown marker type")
    if opened is not None or [p.name for p in baselines]!=["A","B"] or not t1:
        raise ValueError("Expected exactly the ordered A and B signed intervals and task markers")
    if (group=="Passive" and any(m.code!="T1_V4" for m in t1)) or (group=="Active" and t1[0].code!="T1_V1"):
        raise ValueError("Task-marker/group mismatch")
    tasks=[]
    for i,m in enumerate(t1):
        boundary=t1[i+1] if i+1<len(t1) else None
        stop=boundary.sample if boundary else n_samples
        if stop<=m.sample:
            raise ValueError("Nonpositive task interval")
        tasks.append(Phase("task" if i==0 else f"task_{i+1}",m.code,m.sample,stop,m.position,
                           boundary.position if boundary else None,
                           "next_T1_marker" if boundary else "recording_end_censored"))
    phases=baselines+tasks
    for p in phases:
        if not 0<=p.start<p.stop<=n_samples:
            raise ValueError("Invalid phase boundaries")
    if any(a.stop>b.start for a,b in zip(phases,phases[1:])):
        raise ValueError("Overlapping reconstructed intervals")
    return baselines,tasks


def first_complete_cycle(tasks: list[Phase], codes: list[str]) -> list[Phase]:
    """First consecutive complete sequence with observed ending boundary for all phases."""
    for s in range(len(tasks)-len(codes)+1):
        seq=tasks[s:s+len(codes)]
        if [x.code for x in seq]==codes and all(x.closing_position is not None for x in seq):
            return [Phase(x.code,x.code,x.start,x.stop,x.marker_position,x.closing_position,x.end_source) for x in seq]
    raise ValueError("No complete closed first cycle; do not choose on signal outcomes")


def compare_event_sources(record: Recording, markers: list[Marker], tolerance: float):
    """Compare sample positions only: the sparse sidecars cannot validate absent codes."""
    raw=np.array([x.sample for x in markers],dtype=float)
    e=np.array([i["latency_1based"]-1 for i in record.embedded])
    b=record.bids["sample"].to_numpy(float)
    onset=record.bids["onset"].to_numpy(float)
    onset_sample_difference=float(np.max(abs(onset*record.hz-b))) if len(b) else 0.0
    if not np.isfinite(e).all() or not np.isfinite(b).all() or not np.isfinite(onset).all():
        raise ValueError("Invalid event-source sample position")
    matches=[]; sets={}
    # Source rows matched to nearest pulse, with ambiguity and distance retained.
    for source,arr in [("EEGLAB_event",e),("BIDS_events_tsv",b)]:
        matched=set()
        for row,x in enumerate(arr):
            i=int(np.argmin(np.abs(raw-x))); distance=float(raw[i]-x)
            ok=abs(distance)<=tolerance
            if ok: matched.add(i)
            matches.append(dict(subject=record.subject,source=source,row=row+1,source_sample_0based=x,
                                nearest_raw_sample=int(raw[i]),signed_difference_samples=distance,
                                within_tolerance=ok,nearest_raw_code=markers[i].code,
                                source_type=record.embedded[row]["type"] if source=="EEGLAB_event" else
                                    str(record.bids.iloc[row].get("type",""))))
        sets[source]=matched
    # Exact paired sample order in the two sparse sources (allow TSV rounding).
    metadata_agree=len(e)==len(b) and np.allclose(np.sort(e),np.sort(b),rtol=0,atol=1e-3)
    return dict(embedded_event_entries=len(e),bids_event_rows=len(b),
                embedded_raw_matches=len(sets["EEGLAB_event"]),bids_raw_matches=len(sets["BIDS_events_tsv"]),
                embedded_bids_sample_agreement=bool(metadata_agree),
                bids_onset_sample_max_diff=onset_sample_difference,
                raw_without_bids_match=len(markers)-len(sets["BIDS_events_tsv"])),matches


def phase_dict(p:Phase, subject:str, group:str, hz:float):
    return dict(subject=subject,group=group,**asdict(p),duration_sec=(p.stop-p.start)/hz)
