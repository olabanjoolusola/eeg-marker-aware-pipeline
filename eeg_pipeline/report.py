"""Generate every numerical figure/table from explicitly named run outputs."""
from __future__ import annotations
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
import mne

COLOR_A="#176B87"; COLOR_B="#D06F32"; DARK="#24364B"; GRAY="#6B7280"
PHASE_COLORS=["#1B6F91","#3BA282","#D99129","#A6538A"]
BANDS=["Theta","Alpha","Beta"]; ROIS=["F","CT","P"]


def load(out,name):
    f=out/f"{name}.csv"
    if not f.is_file():raise FileNotFoundError(f)
    return pd.read_csv(f)


def esc(x):
    return str(x).replace("_",r"\_").replace("%",r"\%").replace("&",r"\&")


def fmt(x,d=3):
    if pd.isna(x) or not np.isfinite(float(x)):return "--"
    return f"{float(x):.{d}f}"


def pv(x):
    if pd.isna(x):return "--"
    return f"{float(x):.5f}"


def ci(lo,hi,d=3):
    return f"[{fmt(lo,d)}, {fmt(hi,d)}]"


def table(path,headers,rows,align):
    assert all(len(r)==len(headers) for r in rows)
    text=[r"\begin{tabular}{"+align+"}",r"\toprule",
          " & ".join(headers)+r" \\",r"\midrule"]
    text.extend(" & ".join(map(str,row))+r" \\" for row in rows)
    text.extend([r"\bottomrule",r"\end{tabular}"])
    path.write_text("\n".join(text)+"\n",encoding="utf-8")


def save_fig(fig,dir,name):
    fig.savefig(dir/f"{name}.png",dpi=250,bbox_inches="tight",facecolor="white")
    fig.savefig(dir/f"{name}.pdf",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def ordered_features(z):
    return [(b,r) for b in BANDS for r in ROIS]


def effect_plot(z,features,figdir,name,feature_column):
    fig,ax=plt.subplots(figsize=(8, max(3.5,0.42*len(features)+1.65)))
    labels=[f"{b} · {r}" if r!="Global" else b for b,r in features]
    y=np.arange(len(features))
    for b_name,offset,color in [("A",-0.12,COLOR_A),("B",0.12,COLOR_B)]:
        rows=z[z.baseline==b_name].set_index(["band",feature_column]).loc[features]
        g=rows.hedges_g.to_numpy()
        lo=rows.g_ci_low.to_numpy();hi=rows.g_ci_high.to_numpy()
        # Bootstrap percentile limits need not contain the point estimate.
        ax.hlines(y+offset,lo,hi,color=color,linewidth=1.5,alpha=.8)
        ax.scatter(g,y+offset,s=34,color=color,label=f"Baseline {b_name}",zorder=3)
    ax.axvline(0,color=GRAY,lw=1,ls="--")
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel("Hedges' g (Active minus Passive)")
    ax.grid(axis="x",alpha=.18)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.985),ncol=2,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(rect=[0,0,1,.88]);save_fig(fig,figdir,name)


def workflow(figdir,summary,match,artifact,sp,conn,omni,pairs,graphical=False):
    total=sum(summary["participants"].values())
    common=int(match.common_three_state.sum())
    n_q=int((sp.q_across_baselines<.05).sum())
    n_c=int((conn.q_across_baselines<.05).sum())
    n_omni=int((omni.q_9<.05).sum())
    n_pair=int((pairs.q_54_all_pairwise<.05).sum())
    fig,ax=plt.subplots(figsize=(12,5.6 if graphical else 5.1))
    ax.set_xlim(0,12);ax.set_ylim(0,5.4);ax.axis("off")
    # A readable snake layout, with explicit arrows and distinct methods/results.
    nodes=[
        (0.25,3.0,"1  Audit source data",f"{total} recordings · 14 EEG channels\n{summary['reconstructed_pulses']} raw marker pulses\nVerify signed boundaries"),
        (4.25,3.0,"2  Preprocess & screen","1–45 Hz FIR · average reference\nPhase-contained epochs\nAmplitude + proxy sensitivity"),
        (8.25,3.0,"3  Match exposure",f"A / B / first task ≤30 s\n{common} common epochs per state (sum)\nFixed 9 for connectivity"),
        (8.25,.65,"4  Estimate features","Welch band integrals\nMultitaper debiased wPLI²\nAbsolute & aperiodic sensitivity"),
        (4.25,.65,"5  Infer by participant","Exact group & paired tests\n10,000 participant bootstraps\nComplete BH-FDR families"),
        (0.25,.65,"6  Interpret cautiously",f"Group spectral q<.05: {n_q}/18\nGlobal connectivity q<.05: {n_c}/6\nFour-phase q<.05: {n_omni}/9")
    ]
    for x,y,title,body in nodes:
        ax.add_patch(FancyBboxPatch((x,y),3.4,1.55,boxstyle="round,pad=0.12,rounding_size=.12",
                                     ec=COLOR_A,fc="#EAF4F7",lw=1.3))
        ax.text(x+.17,y+1.18,title,color=DARK,fontsize=11.5,fontweight="bold",va="center")
        ax.text(x+.17,y+.68,body,fontsize=9.6,color=DARK,va="center",linespacing=1.45)
    def arr(a,b):ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"-|>","lw":1.9,"color":GRAY,"mutation_scale":13})
    arr((3.69,3.75),(4.20,3.75));arr((7.69,3.75),(8.20,3.75))
    arr((9.95,2.97),(9.95,2.28));arr((8.20,1.4),(7.69,1.4));arr((4.20,1.4),(3.69,1.4))
    ax.text(.3,5.0,"Marker-defined, baseline-sensitive EEG analysis" if graphical else "Verified analysis and sensitivity workflow",
            color=DARK,fontsize=17,fontweight="bold")
    ax.text(.3,.15,"Timing reconstructed from raw marker streams; cognitive-state labels and causal effects are not inferred.",
            fontsize=10,color=GRAY)
    save_fig(fig,figdir,"graphical_abstract" if graphical else "figure_workflow")


def baseline_plot(post,channels,figdir):
    p=post[(post.policy=="primary")&(post.metric=="alpha_1_45")]
    cc=channels[channels.metric=="alpha_1_45"].copy(); cc["delta"]=cc.B-cc.A
    order=["AF3","F7","F3","FC5","T7","P7","O1","O2","P8","T8","FC6","F4","F8","AF4"]
    vals=cc.groupby("channel").delta.mean().reindex(order)
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={"width_ratios":[1,2]})
    for row in p.itertuples():
        axs[0].plot([0,1],[row.A,row.B],color=COLOR_A if row.group=="Active" else COLOR_B,alpha=.6,lw=1)
        axs[0].scatter([0,1],[row.A,row.B],s=14,color=COLOR_A if row.group=="Active" else COLOR_B)
    axs[0].scatter([0,1],[p.A.mean(),p.B.mean()],marker="D",s=65,color=DARK,zorder=5,label="Mean")
    axs[0].legend(frameon=False,loc="upper left");axs[0].set_xticks([0,1],["Baseline A","Baseline B"])
    axs[0].set_ylabel("Posterior alpha / 1–45 Hz power");axs[0].set_title("A  Participant-paired values",loc="left")
    axs[1].bar(np.arange(len(order)),vals.values,color=[COLOR_A if x>=0 else COLOR_B for x in vals.values])
    axs[1].axhline(0,lw=.8,color=GRAY);axs[1].set_xticks(range(len(order)),order,rotation=55,ha="right")
    axs[1].set_ylabel("Mean B − A alpha fraction");axs[1].set_title("B  Channel-wise differences",loc="left")
    for a in axs:a.spines[["top","right"]].set_visible(False)
    fig.tight_layout();save_fig(fig,figdir,"figure_baseline_validation")


def heatmap(ax,array,rows,cols,title,lim=None,annotate=True):
    data=np.asarray(array,dtype=float)
    if lim is None:lim=max(np.nanmax(abs(data)),.1)
    cm=plt.get_cmap("RdBu_r").copy();cm.set_bad("#E5E7EB")
    im=ax.imshow(np.ma.masked_invalid(data),cmap=cm,norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto")
    ax.set_xticks(np.arange(len(cols)),cols,rotation=35,ha="right")
    ax.set_yticks(np.arange(len(rows)),rows)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
    if annotate:
        for i,j in np.ndindex(data.shape):
            if np.isfinite(data[i,j]):
                ax.text(j,i,f"{data[i,j]:.2f}",ha="center",va="center",fontsize=8,
                        color="white" if abs(data[i,j])>.6*lim else DARK)
            else:ax.text(j,i,"—",ha="center",va="center",fontsize=8,color=GRAY)
    return im


def sensitivity_plots(s,conn,cov,figdir,primary_scenario):
    features=ordered_features(s); cols=[f"{b[0]}-{r}" for b,r in features]
    items=[]; labels=[]
    for metric in ["relative","absolute_uv2","absolute_log_ratio","aperiodic_residual_db","legacy_abs_log"]:
        for b in ["A","B"]:
            z=s[(s.policy=="primary")&(s.design=="common")&(s.metric==metric)&(s.baseline==b)]
            z=z.set_index(["band","roi"]).reindex(features)
            items.append(z.hedges_g.to_numpy())
            nice={"relative":"Relative power","absolute_uv2":"Absolute power (µV²)",
                  "absolute_log_ratio":"Absolute power log ratio","aperiodic_residual_db":"Aperiodic residual (dB)",
                  "legacy_abs_log":"Legacy median-power log ratio"}[metric]
            labels.append(f"{nice} · {b}")
    fig,ax=plt.subplots(figsize=(9,5.8))
    im=heatmap(ax,items,labels,cols,"Matched spectral estimands (Hedges' g)")
    fig.colorbar(im,ax=ax,shrink=.75,label="Active − Passive g");fig.tight_layout()
    save_fig(fig,figdir,"figure_spectral_estimand_sensitivity")
    specs=[]; conns=[]; rows=[]
    for policy in ["primary","strict150","strict100","proxy","ica","notch50"]:
        for base in ["A","B"]:
            zz=s[(s.policy==policy)&(s.metric=="relative")&(s.design=="common")&(s.baseline==base)]
            zz=zz.set_index(["band","roi"]).reindex(features); specs.append(zz.hedges_g.to_numpy())
            cg=conn[(conn.policy==policy)&(conn.scenario==primary_scenario)&(conn.feature_type=="global")&(conn.baseline==base)]
            cg=cg.set_index("band").reindex(BANDS);conns.append(cg.hedges_g.to_numpy())
            ns="—" if zz.n_active.isna().all() else f"{int(zz.n_active.dropna().iloc[0])}/{int(zz.n_passive.dropna().iloc[0])}"
            nc="—" if cg.n_active.isna().all() else f"{int(cg.n_active.dropna().iloc[0])}/{int(cg.n_passive.dropna().iloc[0])}"
            rows.append(f"{policy} {base} (S:{ns}; C:{nc})")
    combined=np.concatenate([specs,conns],axis=1);lim=max(np.nanmax(abs(combined)),.1)
    fig,ax=plt.subplots(figsize=(12,7.1))
    im=heatmap(ax,combined,rows,cols+["conn Θ","conn α","conn β"],"Artifact-sensitivity fits: S = spectral, C = connectivity; Active/Passive n",lim)
    ax.axvline(8.5,color=DARK,lw=2)
    fig.colorbar(im,ax=ax,shrink=.8,label="Hedges' g")
    fig.tight_layout();save_fig(fig,figdir,"figure_artifact_sensitivity")
    cc=cov[(cov.policy=="primary")&(cov.n_active>=2)&(cov.n_passive>=2)].sort_values(["seconds","n_epochs","bandwidth"])
    rows=[];mat=[]
    for r in cc.itertuples():
        z=conn[(conn.policy=="primary")&(conn.scenario==r.scenario)&(conn.feature_type=="global")].set_index(["baseline","band"])
        mat.append(z.reindex([(b,k) for b in ["A","B"] for k in BANDS]).hedges_g.to_numpy())
        rows.append(f"{r.seconds:g}s × {r.n_epochs} · {r.bandwidth:g} Hz ({r.n_active}/{r.n_passive})")
    fig,ax=plt.subplots(figsize=(8,max(4,.35*len(rows)+1.5)))
    im=heatmap(ax,mat,rows,[f"{b} {k}" for b in ["A","B"] for k in BANDS],
               "Connectivity grid (eligible cohort shown; structural failures in CSV)")
    fig.colorbar(im,ax=ax,shrink=.8,label="Hedges' g");fig.tight_layout()
    save_fig(fig,figdir,"figure_connectivity_grid")


def psd_plot(psd,phases,figdir):
    fig,axes=plt.subplots(2,2,figsize=(10.5,7))
    for i,(r,ax) in enumerate(zip(ROIS,axes.flat)):
        for phase,color in zip(phases,PHASE_COLORS):
            z=psd[(psd.roi==r)&(psd.phase==phase)].pivot(index="subject",columns="freq_hz",values="psd_uv2_per_hz")
            freq=z.columns.to_numpy(float); a=z.to_numpy()
            m=a.mean(axis=0);lo,hi=np.quantile(a,[.25,.75],axis=0)
            ax.plot(freq,m,label=phase,color=color,lw=1.6);ax.fill_between(freq,lo,hi,color=color,alpha=.14)
        ax.set_yscale("log");ax.set_title(f"{'ABC'[i]}  {r}",loc="left",fontweight="bold")
        ax.set_ylabel("PSD (µV²/Hz)")
    ax=axes.flat[-1]
    for r,c in zip(ROIS,[COLOR_A,COLOR_B,"#4F8564"]):
        z=psd[psd.roi==r].pivot(index=["subject","freq_hz"],columns="phase",values="psd_uv2_per_hz")
        d=(z[phases[-1]]-z[phases[0]]).unstack(level="freq_hz")
        f=d.columns.to_numpy(float);a=d.to_numpy()
        ax.plot(f,a.mean(axis=0),label=r,color=c,lw=1.6)
        lo,hi=np.quantile(a,[.25,.75],axis=0);ax.fill_between(f,lo,hi,color=c,alpha=.12)
    ax.axhline(0,color=GRAY,lw=.8);ax.set_title("D  Paired V4 − V1",loc="left",fontweight="bold")
    ax.set_ylabel("PSD difference (µV²/Hz)");ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:
        ax.set_xlim(1,40);ax.set_xlabel("Frequency (Hz)")
        for edge in [4,8,13,30]:ax.axvline(edge,ls=":",color=GRAY,lw=.8,alpha=.8)
        ax.spines[["top","right"]].set_visible(False)
    # Resolve the scientific band range in the difference panel rather than letting 1-Hz power dominate.
    ax=axes.flat[-1]
    ax.set_xlim(4,30)
    diffs=psd[psd.freq_hz.between(4,30)].pivot(index=["subject","roi","freq_hz"],columns="phase",values="psd_uv2_per_hz")
    dd=(diffs[phases[-1]]-diffs[phases[0]]).groupby(["roi","freq_hz"])
    ll=float(dd.quantile(.25).min());hh=float(dd.quantile(.75).max())
    margin=.08*max(hh-ll,1e-9);ax.set_ylim(ll-margin,hh+margin)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.995),ncol=4,frameon=False)
    fig.tight_layout(rect=[0,0,1,.95]);save_fig(fig,figdir,"figure_psd_panel")


def topo_plot(w,channels,phases,figdir):
    info=mne.create_info(channels,256,ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    for band_subset,name in [(["Theta"],"figure_theta_topographies"),(BANDS,"figure_multiband_topographies")]:
        fig,axes=plt.subplots(len(band_subset),5,figsize=(12,2.65*len(band_subset)+.45),
                             squeeze=False,layout="constrained")
        for row,band in enumerate(band_subset):
            z=w[w.band==band].groupby(["phase","channel"]).relative.mean().unstack().reindex(index=phases,columns=channels)
            a=z.to_numpy();lim=max(a.max(),1e-5);d=a[-1]-a[0];dlim=max(abs(d).max(),1e-5)
            for i,phase in enumerate(phases):
                im,_=mne.viz.plot_topomap(a[i],info,axes=axes[row,i],show=False,cmap="viridis",
                    vlim=(0,lim),contours=0,sensors=True,image_interp="linear",extrapolate="local",sphere=.095)
                if row==0:axes[row,i].set_title(phase.replace("T1_",""),fontsize=11)
                if i==0:axes[row,i].text(-.10,.5,band,rotation=90,transform=axes[row,i].transAxes,
                                          va="center",ha="center",fontsize=10,fontweight="bold")
            im2,_=mne.viz.plot_topomap(d,info,axes=axes[row,4],show=False,cmap="RdBu_r",
                vlim=(-dlim,dlim),contours=0,sensors=True,image_interp="linear",extrapolate="local",sphere=.095)
            if row==0:axes[row,4].set_title("V4 − V1",fontsize=11)
            fig.colorbar(im,ax=axes[row,:4].tolist(),shrink=.64,location="bottom",pad=.02,label=f"{band} relative power")
            fig.colorbar(im2,ax=axes[row,4],shrink=.67,location="bottom",pad=.02,label="Difference")
        save_fig(fig,figdir,name)


def beta_network(edges,channels,figdir):
    montage=mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    pos=np.array([montage[c][:2] for c in channels])
    select=edges[edges.band=="Beta"].copy()
    matrices={}
    for b in ["A","B"]:
        z=select.pivot(index=["subject","group","channel_i","channel_j"],columns="state",values="value")
        z["delta"]=z.task-z[b]
        dif=(z.reset_index().groupby(["group","channel_i","channel_j"]).delta.mean().unstack("group"))
        dif["contrast"]=dif.Active-dif.Passive
        mat=np.zeros((len(channels),len(channels)))
        for (i,j),r in dif.iterrows():
            a=channels.index(i);bb=channels.index(j);mat[a,bb]=mat[bb,a]=r.contrast
        matrices[b]=mat
    edge_lim=max(max(abs(m).max() for m in matrices.values()),1e-8)
    node_lim=max(max(abs(m.sum(axis=1)).max() for m in matrices.values()),1e-8)
    edge_norm=TwoSlopeNorm(vmin=-edge_lim,vcenter=0,vmax=edge_lim)
    node_norm=TwoSlopeNorm(vmin=-node_lim,vcenter=0,vmax=node_lim)
    cmap=plt.get_cmap("RdBu_r")
    ii,jj=np.triu_indices(len(channels),1)
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    for row,(b,m) in enumerate(matrices.items()):
        strength=m.sum(axis=1)
        threshold=np.quantile(abs(m[ii,jj]),.8)
        for col,ax in enumerate(axes[row]):
            ax.set_aspect("equal");ax.axis("off");ax.set_xlim(pos[:,0].min()-.026,pos[:,0].max()+.026)
            ax.set_ylim(pos[:,1].min()-.026,pos[:,1].max()+.034)
            for j,c in enumerate(channels):
                # Labels sit outside the sensor markers, even for larger strength glyphs.
                vx=pos[j,0]-pos[:,0].mean();vy=pos[j,1]-pos[:,1].mean()
                scale=max(np.hypot(vx,vy),1e-8)
                ax.annotate(c,xy=pos[j],xytext=(9*vx/scale,9*vy/scale),textcoords="offset points",
                            fontsize=8,ha="left" if vx>0 else "right",va="center",zorder=5)
            ax.set_title(f"Baseline {b} — {'edge contrasts' if col==0 else 'signed node strength'}",fontsize=10.5)
        ax=axes[row,0]
        for i,j in zip(ii,jj):
            w=m[i,j]
            if abs(w)>=threshold:
                ax.plot(pos[[i,j],0],pos[[i,j],1],c=cmap(edge_norm(w)),lw=.6+3*abs(w)/edge_lim,alpha=.82,zorder=1)
        ax.scatter(pos[:,0],pos[:,1],s=32,color=DARK,zorder=3)
        ax=axes[row,1]
        ax.scatter(pos[:,0],pos[:,1],c=strength,s=40+390*abs(strength)/node_lim,cmap=cmap,norm=node_norm,
                   ec=DARK,lw=.4,zorder=3)
    fig.colorbar(ScalarMappable(norm=edge_norm,cmap=cmap),ax=axes[:,0].tolist(),shrink=.8,label="Difference in beta wPLI² change")
    fig.colorbar(ScalarMappable(norm=node_norm,cmap=cmap),ax=axes[:,1].tolist(),shrink=.8,label="Difference in signed strength change")
    save_fig(fig,figdir,"figure_beta_network")


def theta_sensor_3d(w,channels,phases,figdir):
    """Noninterpolated standard-montage sensor view, complementary to topomaps."""
    montage=mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    pos=np.array([montage[c][:2] for c in channels])
    z=w[w.band=="Theta"].groupby(["phase","channel"]).relative.mean().unstack()
    vals=z.reindex(index=phases,columns=channels).to_numpy();d=vals[-1]-vals[0]
    limit=max(abs(d).max(),1e-5)
    fig,axes=plt.subplots(1,5,figsize=(14,4.0),layout="constrained")
    for i,ax in enumerate(axes):
        v=vals[i] if i<4 else d
        norm=plt.Normalize(0,vals.max()) if i<4 else TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
        im=ax.scatter(pos[:,0],pos[:,1],c=v,cmap="viridis" if i<4 else "RdBu_r",norm=norm,
                     s=70 if i<4 else 38+100*abs(v)/limit,edgecolor=DARK,lw=.35,zorder=3)
        ax.set_aspect("equal");ax.set_xlim(pos[:,0].min()-.027,pos[:,0].max()+.027)
        ax.set_ylim(pos[:,1].min()-.029,pos[:,1].max()+.039);ax.set_axis_off()
        ax.set_title(phases[i] if i<4 else "V4 − V1",fontsize=11)
        if i in (0,4):
            for j,ch in enumerate(channels):
                vx=pos[j,0]-pos[:,0].mean();vy=pos[j,1]-pos[:,1].mean()
                scale=max(np.hypot(vx,vy),1e-8)
                ax.annotate(ch,xy=pos[j],xytext=(8*vx/scale,8*vy/scale),textcoords="offset points",
                         fontsize=7.5,ha="left" if vx>0 else "right",va="center",zorder=5)
        ax.text(.5,.98,"Anterior",ha="center",va="center",transform=ax.transAxes,fontsize=7,color=GRAY)
        ax.text(.5,.04,"Posterior",ha="center",va="center",transform=ax.transAxes,fontsize=7,color=GRAY)
    fig.colorbar(ScalarMappable(norm=plt.Normalize(0,vals.max()),cmap="viridis"),ax=axes[:4].tolist(),
                 shrink=.6,location="bottom",label="Theta relative power")
    fig.colorbar(im,ax=axes[4],shrink=.68,location="bottom",label="Difference")
    save_fig(fig,figdir,"figure_theta_sensor_space")


def compare_legacy(out):
    """Rounded frozen-reference checks are isolated from every current estimate."""
    ref=json.loads((Path(__file__).resolve().parents[1]/"config/legacy_reference.json").read_text())
    rows=[];cache={}
    for item in ref["records"]:
        name=item["table"]
        if name not in cache:cache[name]=load(out,name)
        z=cache[name]
        for key,value in item["where"].items():z=z[z[key]==value]
        if len(z)!=1:raise ValueError(f"Historical reference does not identify one computed row: {item}")
        actual=float(z.iloc[0][item["column"]])
        tolerance=0.5*10**(-item["rounding_decimals"])+1e-10
        rows.append(dict(source=item["source"],table=name,selector=json.dumps(item["where"],sort_keys=True),
            column=item["column"],reported=item["reported"],computed=actual,
            absolute_difference=abs(actual-item["reported"]),rounding_tolerance=tolerance,
            within_reported_rounding=bool(abs(actual-item["reported"])<=tolerance)))
    ans=pd.DataFrame(rows);ans.to_csv(out/"legacy_reference_checks.csv",index=False,float_format="%.12g")
    return ans


def make_report(out,c,summary):
    out=Path(out);figdir=out/"figures";td=out/"tables";figdir.mkdir(exist_ok=True);td.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.titlesize":11,"axes.labelsize":10,"figure.dpi":120,
                         "font.family":"DejaVu Sans","axes.unicode_minus":True})
    markers=load(out,"marker_audit");match=load(out,"matched_counts");match=match[match.policy=="primary"]
    rec=load(out,"recording_qc");base=load(out,"baseline_inference");bp=load(out,"baseline_posterior");bc=load(out,"baseline_channels")
    spec=load(out,"spectral_inference")
    sp=spec[(spec.policy=="primary")&(spec.design=="common")&(spec.metric=="relative")]
    conn=load(out,"connectivity_inference")
    pri=conn[(conn.policy=="primary")&(conn.scenario==summary["primary_connectivity_scenario"])]
    glob=pri[pri.feature_type=="global"]
    cov=load(out,"connectivity_grid_coverage")
    omni=load(out,"within_omnibus");pairs=load(out,"within_pairwise")
    endpoints=pairs[(pairs.phase_a=="T1_V1")&(pairs.phase_b=="T1_V4")]
    theta=load(out,"within_theta_connectivity");theta=theta[theta.policy=="primary"]
    coverage=load(out,"within_coverage")
    ica=load(out,"ica_audit");pc=load(out,"policy_coverage")
    # Full participant-level audit and primary matched counts.
    table(td/"marker_audit.tex",["ID","Group","Raw","SET event","TSV","Raw matched","A/B pairs","Cycle start"],
          [[esc(r.subject),r.group,r.pulse_count,r.embedded_event_entries,r.bids_event_rows,r.bids_raw_matches,
            r.n_signed_baselines,fmt(r.first_cycle_position,0)] for r in markers.itertuples()],"llrrrrrr")
    table(td/"matched_counts.tex",["ID","Group","A","B","Task","A--task","B--task","Common"],
          [[esc(r.subject),r.group,r.available_A,r.available_B,r.available_task,r.pair_A_task,r.pair_B_task,
            r.common_three_state] for r in match.itertuples()],"llrrrrrr")
    bz=base[(base.policy=="primary") & (base.metric!="legacy_alpha_1_45")]
    table(td/"baseline_validation.tex",["Denominator","n","A mean","B mean","B--A [95\\% CI]","$d_z$","Wilcoxon $p$"],
          [[r.metric.removeprefix("alpha_").replace("_","--")+" Hz",r.n,fmt(r.mean_A),fmt(r.mean_B),
            fmt(r.difference)+" "+ci(r.ci_low,r.ci_high),fmt(r.dz),pv(r.wilcoxon_p)] for r in bz.itertuples()],"lrrrrrr")
    sb=sp.set_index(["baseline","band","roi"])
    table(td/"spectral_relative.tex",["Base","Band","ROI","Mean difference [95\\% CI]","$g$","$p$","$q_9$","$q_{18}$"],
          [[b,k,r,fmt(sb.loc[(b,k,r),"difference"],4)+" "+ci(sb.loc[(b,k,r),"ci_low"],sb.loc[(b,k,r),"ci_high"],4),
            fmt(sb.loc[(b,k,r),"hedges_g"]),pv(sb.loc[(b,k,r),"p_exact"]),pv(sb.loc[(b,k,r),"q_family"]),
            pv(sb.loc[(b,k,r),"q_across_baselines"])] for b in ("A","B") for k in BANDS for r in ROIS],"lllrrrrr")
    gb=glob.set_index(["baseline","band"])
    table(td/"connectivity_global.tex",["Base","Band","Mean difference [95\\% CI]","$g$","$p$","$q_3$","$q_6$","LOO"],
          [[b,k,fmt(gb.loc[(b,k),"difference"],4)+" "+ci(gb.loc[(b,k),"ci_low"],gb.loc[(b,k),"ci_high"],4),
            fmt(gb.loc[(b,k),"hedges_g"]),pv(gb.loc[(b,k),"p_exact"]),pv(gb.loc[(b,k),"q_family"]),
            pv(gb.loc[(b,k),"q_across_baselines"]),
            f"{int(gb.loc[(b,k),'loo_same_direction'])}/{int(gb.loc[(b,k),'loo_total'])}"] for b in ("A","B") for k in BANDS],"llrrrrrr")
    tp=pri[(pri.band=="Beta")&pri.feature_type.isin(["net_strength","relative_net_strength"])]
    table(td/"topology_beta.tex",["Measure","Base","ROI","$g$","$p$","$q_9$","$q_{18}$","LOO"],
          [["Signed" if r.feature_type=="net_strength" else "Normalized",r.baseline,r.feature,
            fmt(r.hedges_g),pv(r.p_exact),pv(r.q_family),pv(r.q_across_baselines),
            f"{int(r.loo_same_direction)}/{int(r.loo_total)}"] for r in tp.itertuples()],"lllrrrrr")
    oo=omni.set_index(["band","roi"])
    table(td/"within_omnibus.tex",["Band","ROI","$\\chi^2_F$","$p$","$q_9$","Kendall's $W$"],
          [[b,r,fmt(oo.loc[(b,r),"friedman_chi2"]),pv(oo.loc[(b,r),"p_raw"]),pv(oo.loc[(b,r),"q_9"]),
            fmt(oo.loc[(b,r),"kendall_w"])] for b in BANDS for r in ROIS],"llrrrr")
    table(td/"within_endpoints.tex",["Band","ROI","V1--V4 [95\\% CI]","$d_z$","$p$","$q_6$","$q_{54}$","Same sign"],
          [[r.band,r.roi,fmt(r.difference,4)+" "+ci(r.ci_low,r.ci_high,4),fmt(r.dz),pv(r.p_exact),
            pv(r.q_6_within_feature),pv(r.q_54_all_pairwise),f"{int(r.sign_concordant)}/{int(r.n)}"]
           for r in endpoints.itertuples()],"llrrrrrr")
    table(td/"within_theta.tex",["Network","V1","V4","V4--V1 [95\\% CI]","$d_z$","$p$","$q_4$"],
          [[r.feature,fmt(r.mean_v1,4),fmt(r.mean_v4,4),fmt(r.difference,4)+" "+ci(r.ci_low,r.ci_high,4),
            fmt(r.dz),pv(r.p_exact),pv(r.q_4)] for r in theta.itertuples()],"lrrrrrr")
    artifact_rows=[]
    for policy in ["primary","strict150","strict100","proxy","ica","notch50"]:
        m=load(out,"matched_counts");m=m[m.policy==policy]
        ccov=cov[(cov.policy==policy)&(cov.scenario==summary["primary_connectivity_scenario"])].iloc[0]
        zz=coverage[coverage.policy==policy];nwithin=int(zz.feasible.sum())
        ssub=spec[(spec.policy==policy)&(spec.design=="common")&(spec.metric=="relative")]
        artifact_rows.append([policy,len(m),fmt(m.common_three_state.min(),0),fmt(m.common_three_state.median(),1),
            f"{ccov.n_active}/{ccov.n_passive}",nwithin,int((ssub.q_across_baselines<.05).sum())])
    table(td/"artifact_summary.tex",["Policy","Processed","Min common","Median","Fixed9 A/P","Within n","$q_{18}<.05$"],artifact_rows,"lrrrrrr")
    gg=cov[cov.policy=="primary"].groupby(["seconds","n_epochs"],as_index=False).first()
    table(td/"connectivity_grid.tex",["Window (s)","Epochs","Exposure (s)","Active","Passive","Feasibility"],
          [[r.seconds,r.n_epochs,r.exposure_sec,r.n_active,r.n_passive,
            "All 15" if r.all15 else ("Cap exceeded" if r.status=="structurally_infeasible" else "Subset/none")]
           for r in gg.itertuples()],"rrrrrl")
    sensitivity=[]
    for (design,metric),z in spec[spec.policy=="primary"].groupby(["design","metric"]):
        for baseline,x in z.groupby("baseline"):
            srow=x.loc[x.hedges_g.abs().idxmax()]
            sensitivity.append([design.replace("_"," "),metric.replace("_"," "),baseline,
                f"{srow.band}/{srow.roi}",fmt(srow.hedges_g),pv(x.q_across_baselines.min()),
                int((x.q_across_baselines<.05).sum())])
    table(td/"spectral_estimands.tex",["Exposure","Metric","Base","Largest $|g|$","$g$","Min $q_{18}$","$q<.05$"],sensitivity,"llllrrr")
    # Additional complete CSVs (small output tables) for reproducible supplement and evidence.
    sp.to_csv(out/"primary_spectral_inference.csv",index=False,float_format="%.12g")
    pri.to_csv(out/"primary_connectivity_inference.csv",index=False,float_format="%.12g")
    glob.to_csv(out/"primary_global_connectivity.csv",index=False,float_format="%.12g")
    endpoints.to_csv(out/"primary_within_endpoints.csv",index=False,float_format="%.12g")
    theta.to_csv(out/"primary_theta_connectivity.csv",index=False,float_format="%.12g")
    workflow(figdir,summary,match,rec,sp,glob,omni,pairs)
    workflow(figdir,summary,match,rec,sp,glob,omni,pairs,True)
    baseline_plot(bp,bc,figdir)
    effect_plot(sp,ordered_features(sp),figdir,"figure_spectral_baseline_sensitivity","roi")
    effect_plot(glob,[(b,"Global") for b in BANDS],figdir,"figure_connectivity_effects","feature")
    sensitivity_plots(spec,conn,cov,figdir,summary["primary_connectivity_scenario"])
    psd_plot(load(out,"within_psd"),c["within_active"]["phase_codes"],figdir)
    topo_plot(load(out,"within_channels"),c["channels"],c["within_active"]["phase_codes"],figdir)
    beta_network(load(out,"primary_edges"),c["channels"],figdir)
    theta_sensor_3d(load(out,"within_channels"),c["channels"],c["within_active"]["phase_codes"],figdir)
    # Counts are computed, not frozen manuscript numbers.
    frozen=compare_legacy(out)
    report=dict(summary)
    report.update(legacy_reference_checks=len(frozen),legacy_reference_matches=int(frozen.within_reported_rounding.sum()))
    report.update(primary_retention_min=float(rec.primary_retention.min()),primary_retention_max=float(rec.primary_retention.max()),
      common_matched_total=int(match.common_three_state.sum()),common_matched_min=int(match.common_three_state.min()),
      common_matched_max=int(match.common_three_state.max()),common_matched_median=float(match.common_three_state.median()),
      legacy_A_pair_total=int(match.pair_A_task.sum()),legacy_B_pair_total=int(match.pair_B_task.sum()),
      primary_spectral_q18_below_05=int((sp.q_across_baselines<.05).sum()),
      primary_global_q6_below_05=int((glob.q_across_baselines<.05).sum()),
      primary_network_q_family_below_05=int((pri.q_family<.05).sum()),
      within_omnibus_q9_below_05=int((omni.q_9<.05).sum()),within_pairwise_q6_below_05=int((pairs.q_6_within_feature<.05).sum()),
      within_pairwise_q54_below_05=int((pairs.q_54_all_pairwise<.05).sum()),theta_conn_q4_below_05=int((theta.q_4<.05).sum()),
      grid_configs=int((cov.policy=="primary").sum()),grid_all15=int(((cov.policy=="primary")&cov.all15).sum()),
      ica_converged=int((ica.status=="converged").sum()),ica_removed_components=int(ica.removed_components.sum()),
      sparse_source_matches=int(markers.bids_raw_matches.sum()),
      numerical_figures=sorted(x.name for x in figdir.glob("*.png")),generated_tex_tables=sorted(x.name for x in td.glob("*.tex")))
    (out/"report_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
