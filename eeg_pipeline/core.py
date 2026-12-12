"""Preprocessing, epoch eligibility, spectral estimands and connectivity."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import mne
from mne_connectivity import spectral_connectivity_epochs
import numpy as np
from scipy import signal
from scipy.signal.windows import dpss
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from .io import Phase


@dataclass
class EpochBlock:
    phase: Phase
    seconds: int
    starts: np.ndarray
    epochs: np.ndarray
    max_abs: np.ndarray
    max_ptp: np.ndarray
    proxy_metrics: np.ndarray
    clean: np.ndarray

    def select(self, n=None):
        ii = np.flatnonzero(self.clean)
        if n is not None:
            if len(ii)<n:
                raise ValueError(f"Only {len(ii)} eligible windows for requested {n}")
            ii=ii[:n]
        return self.epochs[ii], self.starts[ii]

    @property
    def available(self):
        return int(self.clean.sum())


def filter_primary(eeg_uv, hz, settings):
    # MNE's default FIR is explicit in the configuration. Convert uV -> V and back.
    y=mne.filter.filter_data(eeg_uv*1e-6, sfreq=hz, copy=True, verbose="WARNING", **settings)
    y-=np.mean(y,axis=0,keepdims=True)
    return y*1e6


def filter_notch(eeg_uv,hz,settings,artifact):
    y=mne.filter.notch_filter(eeg_uv*1e-6,Fs=hz,freqs=[artifact["notch_frequency_hz"]],
        notch_widths=artifact["notch_width_hz"],trans_bandwidth=artifact["notch_transition_hz"],
        method="fir",phase="zero",fir_window="hamming",fir_design="firwin",
        pad="reflect_limited",filter_length="auto",copy=True,verbose="WARNING")*1e6
    return filter_primary(y,hz,settings),line_noise_ratio(y-y.mean(axis=0),hz)


def tile(x, start, stop, samples, max_samples=None):
    if not (0<=start<stop<=x.shape[1]) or samples<=0:
        raise ValueError("Invalid half-open epoch bounds")
    end = min(stop,start+max_samples) if max_samples is not None else stop
    starts=np.arange(start,end-samples+1,samples,dtype=np.int64)
    # Each sample belongs to at most one epoch in this grid.
    if starts.size==0:
        return np.empty((0,x.shape[0],samples)),starts
    arr = np.stack([x[:,s:s+samples] for s in starts])
    assert starts[0]>=start and starts[-1]+samples<=end
    return arr, starts


def welch_epochs(epochs,hz,window="hann"):
    """Single full-duration, mean-detrended Hann Welch segment per epoch."""
    return signal.welch(epochs, fs=hz, window=window, nperseg=epochs.shape[-1],
                        noverlap=0, detrend="constant", scaling="density",axis=-1)


def band_integral(f,p,lo,hi):
    """Integrate the exact continuous interval; shared endpoint bins are zero-area boundaries.
    Interpolate a frequency endpoint only when it is not a Fourier grid point.
    """
    if not f[0]<=lo<hi<=f[-1]:
        raise ValueError("Band outside PSD support")
    inner=(f>lo)&(f<hi)
    def endpoint(value):
        k=np.searchsorted(f,value)
        if k<len(f) and np.isclose(f[k],value,rtol=0,atol=1e-10):
            return p[...,k]
        if k==0 or k>=len(f):
            raise ValueError("Outside PSD")
        a=(value-f[k-1])/(f[k]-f[k-1])
        return (1-a)*p[...,k-1]+a*p[...,k]
    ff=np.r_[lo,f[inner],hi]
    pp=np.concatenate([endpoint(lo)[...,None],p[...,inner],endpoint(hi)[...,None]],axis=-1)
    return np.trapezoid(pp,ff,axis=-1)


def legacy_integral(f,p,lo,hi,include_hi=False):
    # For the explicit historical sensitivity only: does not tile the continuous spectrum.
    keep=(f>=lo)&((f<=hi) if include_hi else (f<hi))
    return np.trapezoid(p[...,keep],f[keep],axis=-1)


def artifact_metrics(epochs,hz,channels):
    """Sensor-only proxies, not verified ocular/EMG/movement labels.
    Log frontal slow power; log maximum channel 30--45-Hz power;
    log maximum channel first-difference RMS (broadband transient).
    """
    if not len(epochs):
        return np.empty((0,3))
    afr=[channels.index("AF3"),channels.index("AF4")]
    f,p=welch_epochs(epochs,hz)
    slow=band_integral(f,p,1,4)[:,afr].max(axis=1)
    high=band_integral(f,p,30,45).max(axis=1)
    trans=np.sqrt(np.mean(np.diff(epochs,axis=-1)**2,axis=-1)).max(axis=1)
    return np.log(np.maximum(np.column_stack([slow,high,trans]),np.finfo(float).tiny))


def proxy_thresholds(x,hz,channels,k):
    full,starts=tile(x,0,x.shape[1],int(2*hz))
    metrics=artifact_metrics(full,hz,channels)
    med=np.median(metrics,axis=0)
    mad=1.4826*np.median(np.abs(metrics-med),axis=0)
    # If a proxy is essentially constant, do not create an artificial zero threshold.
    scale=np.where(mad>1e-12,mad,np.inf)
    return med+k*scale,full


def epoch_block(x,phase,hz,seconds,cap_seconds,channels,policy,artifact_cfg,proxy_limit=None):
    ep,starts=tile(x,phase.start,phase.stop,round(seconds*hz),
                   round(cap_seconds*hz) if cap_seconds is not None else None)
    if len(ep):
        a=np.max(np.abs(ep),axis=(1,2))
        ptp=np.max(np.ptp(ep,axis=-1),axis=1)
    else:
        a=ptp=np.array([],dtype=float)
    metrics=artifact_metrics(ep,hz,channels) if policy=="proxy" else np.empty((len(ep),0))
    max_a=float(artifact_cfg["primary_abs_uv"])
    max_p=float(artifact_cfg["primary_ptp_uv"])
    if policy.startswith("strict"):
        max_a=float(policy.removeprefix("strict"))
        max_p=2*max_a
    clean=(a<=max_a)&(ptp<=max_p)
    if policy=="proxy":
        if proxy_limit is None: raise ValueError("Missing state-blind proxy calibration")
        clean &= np.all(metrics<=proxy_limit[None,:],axis=1)
    return EpochBlock(phase,seconds,starts,ep,a,ptp,metrics,clean)


def ica_sensitivity(x,hz,channels,full_grid,artifact_cfg):
    """Deterministic, state-blind ICA proxy sensitivity; no clinical component classification.
    Fit rank-13 ICA on evenly spaced primary-clean 2-s recording windows.
    Candidate removal requires joint spatial and spectral evidence.
    """
    max_abs=np.max(np.abs(full_grid),axis=(1,2))
    max_ptp=np.max(np.ptp(full_grid,axis=-1),axis=1)
    ii=np.flatnonzero((max_abs<=artifact_cfg["primary_abs_uv"])&
                     (max_ptp<=artifact_cfg["primary_ptp_uv"]))
    if len(ii)<5:
        return None,dict(status="insufficient_training_epochs",training_epochs=int(len(ii)),removed_components=0),[]
    k=min(len(ii),artifact_cfg["ica_max_training_epochs"])
    ii=ii[np.linspace(0,len(ii)-1,k,dtype=int)]
    train=full_grid[ii].transpose(0,2,1).reshape(-1,x.shape[0])
    model=FastICA(n_components=x.shape[0]-1,whiten="unit-variance",
                  random_state=artifact_cfg["ica_seed"],max_iter=artifact_cfg["ica_max_iter"],
                  tol=1e-4,algorithm="parallel")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        sources=model.fit_transform(train)
    for w in caught:
        # Retain the warning in the run log.
        warnings.warn(str(w.message),w.category)
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        return None,dict(status="nonconverged",training_epochs=k,iterations=int(model.n_iter_),removed_components=0),[]
    f,p=signal.welch(sources.T,fs=hz,window="hann",nperseg=round(2*hz),noverlap=round(hz),axis=-1)
    denom=band_integral(f,p,1,45)
    slow=band_integral(f,p,1,4)/np.maximum(denom,np.finfo(float).tiny)
    high=band_integral(f,p,30,45)/np.maximum(denom,np.finfo(float).tiny)
    spatial=model.mixing_**2
    spatial/=spatial.sum(axis=0,keepdims=True)
    front=[channels.index(c) for c in ["AF3","AF4","F7","F8"]]
    lateral=[channels.index(c) for c in ["T7","T8","F7","F8","FC5","FC6"]]
    out=[]; exclude=[]
    for i in range(len(slow)):
        frontal=float(spatial[front,i].sum())
        temporal=float(spatial[lateral,i].sum())
        ocular=frontal>=artifact_cfg['ica_ocular_frontal_fraction'] and slow[i]>=artifact_cfg['ica_ocular_slow_fraction']
        muscle=temporal>=artifact_cfg['ica_muscle_lateral_fraction'] and high[i]>=artifact_cfg['ica_muscle_high_fraction']
        if ocular or muscle: exclude.append(i)
        out.append(dict(component=i,frontal_loading_fraction=frontal,lateral_loading_fraction=temporal,
                        slow_fraction=float(slow[i]),high_fraction=float(high[i]),
                        ocular_proxy=bool(ocular),muscle_proxy=bool(muscle),removed=bool(ocular or muscle)))
    y=x.copy()
    if exclude:
        # Subtract only selected components; do not remove any residual from rank reduction.
        for a in range(0,x.shape[1],100_000):
            b=min(x.shape[1],a+100_000)
            s=model.transform(x[:,a:b].T)[:,exclude]
            y[:,a:b] -= (s @ model.mixing_[:,exclude].T).T
    delta=y-x
    frontal_rms=float(np.sqrt(np.mean(delta[front]**2)))
    before_rms=float(np.sqrt(np.mean(x[front]**2)))
    return y,dict(status="converged",training_epochs=k,iterations=int(model.n_iter_),
                  removed_components=len(exclude),frontal_rms_change_ratio=frontal_rms/max(before_rms,1e-15)),out


def line_noise_ratio(raw_uv,hz):
    # Recording-level diagnostic, not a calibration of a mains source.
    ep,_=tile(raw_uv,0,raw_uv.shape[1],round(2*hz))
    idx=np.linspace(0,len(ep)-1,min(60,len(ep)),dtype=int)
    f,p=welch_epochs(ep[idx],hz)
    m=np.median(p,axis=(0,1))
    near=(f>=47)&(f<=53)&(np.abs(f-50)>=1)
    return float(m[np.argmin(abs(f-50))]/max(np.median(m[near]),np.finfo(float).tiny))


def robust_aperiodic(f,p):
    """Exploratory fixed-slope log-log background, not a peak-model fit.
    Iteratively downweight positive residual peaks; return fit diagnostics and residual dB.
    """
    grid=(f>=3)&(f<=40)
    x=np.log10(f[grid])
    design=np.column_stack([np.ones(len(x)),x])
    y=np.log10(np.maximum(p[...,grid],np.finfo(float).tiny))
    yy=y.reshape(-1,y.shape[-1]); fits=[]; r2=[]; slopes=[]; kept=[]
    for row in yy:
        keep=np.ones(len(x),bool)
        for _ in range(4):
            coef=np.linalg.lstsq(design[keep],row[keep],rcond=None)[0]
            resid=row-design@coef
            m=np.median(resid[keep])
            mad=1.4826*np.median(abs(resid[keep]-m))
            new=(resid<=m+1.5*max(mad,1e-8))
            if new.sum()<12 or np.array_equal(keep,new): break
            keep=new
        coef=np.linalg.lstsq(design[keep],row[keep],rcond=None)[0]
        pred=design@coef
        denom=np.sum((row[keep]-row[keep].mean())**2)
        r2.append(float(1-np.sum((row[keep]-pred[keep])**2)/denom) if denom>0 else 0.0)
        slopes.append(float(-coef[1])); kept.append(int(keep.sum()))
        fit=coef[0]+coef[1]*np.log10(np.maximum(f,1e-12))
        fits.append(fit)
    fit=np.array(fits).reshape(p.shape)
    resid_db=10*(np.log10(np.maximum(p,np.finfo(float).tiny))-fit)
    return resid_db,np.array(r2).reshape(p.shape[:-1]),np.array(slopes).reshape(p.shape[:-1]),np.array(kept).reshape(p.shape[:-1])


def spectral_features(epochs,hz,bands,roi_indices,window="hann"):
    f,p=welch_epochs(epochs,hz,window)
    ab=np.stack([band_integral(f,p,*lim) for lim in bands.values()],axis=-1)  # epochs, channels, bands
    total=band_integral(f,p,4,30)
    if not (total>0).all():
        raise ValueError("Nonpositive total PSD")
    rel=ab/total[...,None]
    if not np.allclose(rel.sum(axis=-1),1,rtol=0,atol=1e-10):
        raise AssertionError("Contiguous band integrals must sum to the 4--30 Hz denominator")
    mean_psd=p.mean(axis=0)
    background,r2,slope,kept=robust_aperiodic(f,mean_psd)
    ap=np.stack([band_integral(f,background,*lim)/(lim[1]-lim[0]) for lim in bands.values()],axis=-1)
    absolute=ab.mean(axis=0); relative=rel.mean(axis=0)
    # Historical absolute-power statistic: median over epochs, upper boundary omitted.
    legacy=np.stack([np.median(legacy_integral(f,p,*lim),axis=0) for lim in bands.values()],axis=-1)
    alpha_1_45=(band_integral(f,p,8,13)/band_integral(f,p,1,45)).mean(axis=0)
    rois={}
    for roi,ids in roi_indices.items():
        rois[roi]={"relative":relative[ids].mean(axis=0),"absolute":absolute[ids].mean(axis=0),
                   "aperiodic_residual_db":ap[ids].mean(axis=0),"legacy_absolute_median":legacy[ids].mean(axis=0),
                   "alpha_1_45":float(alpha_1_45[ids].mean())}
    return dict(rois=rois,relative=relative,absolute=absolute,aperiodic=ap,alpha_1_45=alpha_1_45,
                mean_psd=mean_psd,f=f,fit_r2=r2,aperiodic_exponent=slope,fit_bins=kept)


def connectivity(epochs_uv,hz,bands,bandwidth,settings):
    """Final estimator: MNE-Connectivity multitaper debiased squared wPLI.
    One CSD observation per epoch/frequency after combining tapers.
    """
    n_channels=epochs_uv.shape[1]
    upper=np.triu_indices(n_channels,k=1)
    fmin=tuple(lim[0] for lim in bands.values())
    fmax=tuple(lim[1] for lim in bands.values())
    result=spectral_connectivity_epochs(epochs_uv*1e-6,method="wpli2_debiased",
        indices=upper,sfreq=hz,mode="multitaper",fmin=fmin,fmax=fmax,faverage=True,
        mt_bandwidth=bandwidth,mt_adaptive=settings["mt_adaptive"],mt_low_bias=settings["mt_low_bias"],
        n_jobs=1,verbose="WARNING")
    edges=np.asarray(result.get_data())
    if edges.shape!=(len(upper[0]),len(bands)) or not np.isfinite(edges).all():
        raise ValueError(f"Unexpected estimator result: {edges.shape}")
    matrices=np.zeros((len(bands),n_channels,n_channels))
    matrices[:,upper[0],upper[1]]=edges.T
    matrices[:,upper[1],upper[0]]=edges.T
    return matrices,edges


def independent_wpli(epochs_uv,hz,bands,bandwidth):
    """Independent SciPy/NumPy calculation for checking MNE's nonadaptive estimator."""
    n,channels,samples=epochs_uv.shape
    nw=bandwidth*samples/(2*hz)
    tapers,eig=dpss(samples,nw,Kmax=int(2*nw),sym=False,return_ratios=True)
    keep=eig>0.9
    if not keep.any(): keep[np.argmax(eig)]=True
    tapers,eig=tapers[keep],eig[keep]
    x=epochs_uv-epochs_uv.mean(axis=-1,keepdims=True)
    ft=np.fft.rfft(x[:,:,None,:]*tapers[None,None,:,:],axis=-1)
    upper=np.triu_indices(channels,k=1)
    # Within each epoch and frequency first combine tapered CSDs.
    j=(np.sum((ft[:,upper[0]]*np.conj(ft[:,upper[1]])).imag*eig[None,None,:,None],axis=2)
       /eig.sum())
    # Independent wPLI^2 computation. The frequency-wise multiplicative CSD scale cancels.
    sumj=j.sum(axis=0); sumabs=np.abs(j).sum(axis=0); sq=(j*j).sum(axis=0)
    denom=sumabs**2-sq
    w=np.divide(sumj**2-sq,denom,out=np.zeros_like(denom),where=denom!=0)
    f=np.fft.rfftfreq(samples,1/hz)
    return np.stack([w[:,(f>=lo)&(f<=hi)].mean(axis=-1) for lo,hi in bands.values()],axis=-1)


def network_summary(matrix,channels,roi_ids):
    """Signed net strength, normalized by sum of absolute net strengths.
    The word 'absolute' means unnormalized, NOT absolute-value clipping.
    """
    ii,jj=np.triu_indices(len(channels),1)
    w=matrix[ii,jj]
    ans={("global","Global"):float(w.mean())}
    # One set for each of the 6 nonoverlapping anatomical edge classes.
    channel_roi={i:r for r,ids in roi_ids.items() for i in ids}
    roi_order=list(roi_ids)
    for a_i,a in enumerate(roi_order):
        for b in roi_order[a_i:]:
            mask=np.array([(channel_roi[i]==a and channel_roi[j]==b) or
                           (channel_roi[i]==b and channel_roi[j]==a) for i,j in zip(ii,jj)])
            if not mask.any(): raise ValueError("Empty edge class")
            ans[("edge_class",f"{a}-{b}")]=float(w[mask].mean())
    strength=matrix.sum(axis=1)
    norm=np.abs(strength).sum()
    if norm<=1e-15: raise ValueError("Undefined normalized net strength")
    for r,ids in roi_ids.items():
        ans[("net_strength",r)]=float(strength[ids].mean())
        ans[("relative_net_strength",r)]=float((strength[ids]/norm).mean())
    return ans
