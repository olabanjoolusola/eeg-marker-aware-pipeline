"""Participant-level inference with explicit, complete multiplicity families."""
from __future__ import annotations
import hashlib
from functools import lru_cache
from itertools import combinations, product
import math
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def rng_for(seed, key):
    key = hashlib.sha256(str(key).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([seed,int.from_bytes(key[:4],"little")]))


def bh(p):
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("BH family contains invalid p values")
    n=len(p)
    if not n: return p
    order=np.argsort(p,kind="stable")
    adj=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1]
    q=np.empty(n); q[order]=np.minimum(adj,1)
    return q


def hedges_g(a,b):
    a=np.asarray(a);b=np.asarray(b)
    df=len(a)+len(b)-2
    if df<2: return np.nan
    pooled=np.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(b)-1)*np.var(b,ddof=1))/df)
    return (1-3/(4*df-1))*(a.mean()-b.mean())/pooled if pooled>0 else np.nan


@lru_cache(maxsize=32)
def allocations(n,k):
    return np.array(list(combinations(range(n),k)),dtype=int)


def exact_permutation(a,b):
    """Two-sided exact test of difference in means, including observed allocation."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    merged=np.r_[a,b]; ix=allocations(len(merged),len(a))
    sums=merged[ix].sum(axis=1)
    diffs=sums/len(a)-(merged.sum()-sums)/len(b)
    d=a.mean()-b.mean()
    tol=1e-12*max(np.max(np.abs(diffs)),abs(d),1e-15)
    return float(np.mean(np.abs(diffs)>=abs(d)-tol)),len(ix)


@lru_cache(maxsize=16)
def sign_assignments(n):
    return np.asarray(list(product((-1,1),repeat=n)),dtype=float)


def exact_signflip(d):
    d=np.asarray(d,dtype=float)
    values=(sign_assignments(len(d))@d)/len(d)
    obs=d.mean(); tol=1e-12*max(np.max(np.abs(values)),abs(obs),1e-15)
    return float(np.mean(np.abs(values)>=abs(obs)-tol)),len(values)


def paired_dz(d):
    d=np.asarray(d,dtype=float)
    s=np.std(d,ddof=1)
    return float(d.mean()/s) if s>0 else np.nan


def between(a,b,cfg,key):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if len(a)<2 or len(b)<2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Between-group inference needs at least two finite participants per group")
    p,n=exact_permutation(a,b)
    g=hedges_g(a,b)
    rng=rng_for(cfg["seed"],key)
    n_boot=cfg["replicates"]; df=len(a)+len(b)-2
    aa=a[rng.integers(0,len(a),(n_boot,len(a)))];bb=b[rng.integers(0,len(b),(n_boot,len(b)))]
    diffs=aa.mean(axis=1)-bb.mean(axis=1)
    sd=np.sqrt(((len(a)-1)*aa.var(axis=1,ddof=1)+(len(b)-1)*bb.var(axis=1,ddof=1))/df)
    g_boot=np.divide((1-3/(4*df-1))*diffs,sd,out=np.full_like(diffs,np.nan),where=sd>0)
    q=(1-cfg["confidence"])/2
    lo,hi=np.quantile(diffs,[q,1-q])
    gs=g_boot[np.isfinite(g_boot)]
    g_lo,g_hi=np.quantile(gs,[q,1-q]) if len(gs) else (np.nan,np.nan)
    loo=[np.delete(a,i).mean()-b.mean() for i in range(len(a))]+[a.mean()-np.delete(b,i).mean() for i in range(len(b))]
    difference=float(a.mean()-b.mean())
    return dict(n_active=len(a),n_passive=len(b),active_mean=float(a.mean()),passive_mean=float(b.mean()),
                difference=difference,ci_low=float(lo),ci_high=float(hi),hedges_g=float(g),
                g_ci_low=float(g_lo),g_ci_high=float(g_hi),g_bootstrap_valid=int(len(gs)),
                p_exact=p,permutation_count=n,loo_same_direction=int(np.sum(np.sign(loo)==np.sign(difference))),
                loo_total=len(loo),bootstrap_replicates=n_boot)


def paired(d,cfg,key):
    d=np.asarray(d,dtype=float)
    if len(d)<2 or not np.isfinite(d).all(): raise ValueError("Paired inference needs finite paired observations")
    p,n=exact_signflip(d)
    rng=rng_for(cfg["seed"],key)
    boot=d[rng.integers(0,len(d),(cfg["replicates"],len(d)))]
    q=(1-cfg["confidence"])/2; ci=np.quantile(boot.mean(axis=1),[q,1-q])
    mean=d.mean()
    loo=(d.sum()-d)/(len(d)-1)
    return dict(n=len(d),difference=float(mean),ci_low=float(ci[0]),ci_high=float(ci[1]),
                dz=paired_dz(d),p_exact=p,permutation_count=n,sign_concordant=int((np.sign(d)==np.sign(mean)).sum()),
                loo_same_direction=int((np.sign(loo)==np.sign(mean)).sum()),loo_total=len(d),
                bootstrap_replicates=cfg["replicates"])


def attach_bh(df, grouping, column, p_column="p_exact"):
    df=df.copy()
    df[column]=np.nan
    for _,sub in df.groupby(grouping,sort=False,dropna=False):
        mask=sub[p_column].notna()
        if mask.any():
            ids=sub.index[mask]
            df.loc[ids,column]=bh(df.loc[ids,p_column].to_numpy())
    return df


def infer_between(table,keys,cfg, family_columns, reference=None):
    """Infer across participants, not epochs; record sample sizes/allocations for every result."""
    rows=[]
    for key,z in table.groupby(keys,sort=True,dropna=False):
        key = key if isinstance(key,tuple) else (key,)
        out=dict(zip(keys,key))
        if z.subject.duplicated().any(): raise ValueError(f"Duplicate subject in inference: {out}")
        a=z.loc[z.group=="Active","value"].to_numpy(float)
        b=z.loc[z.group=="Passive","value"].to_numpy(float)
        out["n_active"]=len(a);out["n_passive"]=len(b)
        out["coverage"]="all15" if (len(a),len(b))==(8,7) else "subset"
        if min(len(a),len(b))>=2:
            out.update(between(a,b,cfg,tuple(zip(keys,key))))
        if reference is not None:
            # Grid comparisons use the identical eligible subset from the primary configuration.
            comparable=reference
            join_keys=[k for k in ["baseline","band","feature_type","feature","metric","roi"]
                       if k in out and k in reference.columns]
            for k in join_keys:
                comparable=comparable[comparable[k]==out[k]]
            matched=z[["subject","group"]].merge(comparable[["subject","group","value"]],
                                    how="left",on=["subject","group"],validate="one_to_one")
            if matched.value.notna().all() and min(len(a),len(b))>=2:
                ra=matched.loc[matched.group=="Active","value"].to_numpy()
                rb=matched.loc[matched.group=="Passive","value"].to_numpy()
                ref_g=hedges_g(ra,rb)
                out["primary_g_same_subset"]=ref_g
                out["same_direction_as_primary"]=bool(np.sign(ref_g)==np.sign(out["hedges_g"]))
        rows.append(out)
    ans=pd.DataFrame(rows)
    if "p_exact" not in ans: ans["p_exact"]=np.nan
    return attach_bh(ans,family_columns,"q_family")


def infer_within_spectral(values,cfg, phases):
    """All nine tests, all 54 post hoc pairwise contrasts and both BH definitions."""
    primary=values[(values.policy=="primary")&(values.metric=="relative")]
    omnibus=[];pairs=[]
    for (band,roi),z in primary.groupby(["band","roi"],sort=True):
        wide=z.pivot(index="subject",columns="phase",values="value").reindex(columns=phases)
        if wide.shape!=(8,4) or wide.isna().any().any():
            raise ValueError("Primary four-phase cohort incomplete")
        res=friedmanchisquare(*[wide[c].to_numpy() for c in phases])
        omnibus.append(dict(band=band,roi=roi,n=len(wide),friedman_chi2=float(res.statistic),
                            kendall_w=float(res.statistic)/(len(wide)*(len(phases)-1)),p_raw=float(res.pvalue)))
        for a,b in combinations(phases,2):
            d=(wide[a]-wide[b]).to_numpy()
            row=dict(band=band,roi=roi,phase_a=a,phase_b=b,mean_a=float(wide[a].mean()),mean_b=float(wide[b].mean()))
            row.update(paired(d,cfg,(band,roi,a,b)))
            pairs.append(row)
    omni=pd.DataFrame(omnibus);omni["q_9"]=bh(omni.p_raw)
    pair=pd.DataFrame(pairs)
    pair=attach_bh(pair,["band","roi"],"q_6_within_feature")
    pair["q_54_all_pairwise"]=bh(pair.p_exact)
    return omni,pair


def infer_endpoints(values,cfg,phases):
    out=[]
    for (policy,metric,band,roi),z in values.groupby(["policy","metric","band","roi"]):
        wide=z.pivot(index="subject",columns="phase",values="value").reindex(columns=phases).dropna()
        if len(wide)<2:continue
        a,b=phases[0],phases[-1]
        d=(wide[a]-wide[b]).to_numpy()
        result=dict(policy=policy,metric=metric,band=band,roi=roi,phase_a=a,phase_b=b,
                    mean_a=float(wide[a].mean()),mean_b=float(wide[b].mean()),coverage="all8" if len(wide)==8 else "subset")
        result.update(paired(d,cfg,(policy,metric,band,roi,"endpoint")))
        out.append(result)
    ans=pd.DataFrame(out)
    return attach_bh(ans,["policy","metric"],"q_9_endpoints")


def infer_theta_connectivity(values,cfg,phases):
    out=[]
    chosen=values[(values.band=="Theta")&(values.feature.isin(["Global","F-F","F-P","P-P"]))]
    for (policy,typ,feature),z in chosen.groupby(["policy","feature_type","feature"]):
        wide=z.pivot(index="subject",columns="phase",values="value").reindex(columns=[phases[0],phases[-1]]).dropna()
        if len(wide)<2:continue
        d=(wide[phases[-1]]-wide[phases[0]]).to_numpy()
        row=dict(policy=policy,feature_type=typ,feature=feature,mean_v1=float(wide[phases[0]].mean()),
                 mean_v4=float(wide[phases[-1]].mean()),coverage="all8" if len(wide)==8 else "subset")
        row.update(paired(d,cfg,(policy,typ,feature,"theta_followup")))
        out.append(row)
    return attach_bh(pd.DataFrame(out),["policy"],"q_4")
