import json, math, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "/tmp/claude-0/s/545796486186/scratchpad/deliverables"
FIG = f"{OUT}/figs"
R = json.load(open(f"{OUT}/ceiling_results.json"))
S = json.load(open(f"{OUT}/su8_sweep_summary.json"))

INK="#1b1b2f"; ACCENT="#4b3f9e"; ACC2="#c1440e"; GREEN="#1b7a4b"; GREY="#8a8a99"; GOLD="#b8860b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
    "xtick.color":INK,"ytick.color":INK})

def h2(q): return 0.0 if q<=0 or q>=1 else -q*math.log2(q)-(1-q)*math.log2(1-q)
def henv(q): return 0.5+math.sqrt(max(q*(1-q),0))

# ---- Fig 1: dataflow -------------------------------------------------------
fig,ax=plt.subplots(figsize=(7.6,4.4)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,6)
def box(x,y,w,h,t,fc,tc="white",fs=9.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.12",fc=fc,ec="none"))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",color=tc,fontsize=fs,weight="bold")
def arrow(x1,y1,x2,y2,c=INK):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,lw=1.6,color=c))
box(0.2,4.7,2.3,0.9,"Random U samples\nu ~ N(0, s)",ACCENT)
box(0.2,3.0,2.3,0.9,"Exact simulator\nQBER, chi, F_AE",INK)
box(0.2,1.3,2.3,0.9,"Labeled dataset\n(train/val/test)",ACCENT)
arrow(1.35,4.7,1.35,3.95); arrow(1.35,3.0,1.35,2.25)
box(3.3,3.0,2.3,0.9,"GNN predictor\n(QBER, chi)",GREEN)
arrow(2.5,1.75,3.3,3.1,GREY)
box(3.3,1.3,2.3,0.9,"U-only diffusion\n(DDPM denoiser)",ACC2)
arrow(2.5,1.75,3.3,1.75,GREY)
box(6.4,2.15,3.2,1.0,"Guided sampling\nCFG + frozen-GNN guidance\n-> candidate U's",ACCENT,fs=9)
arrow(5.6,3.45,6.4,2.9,GREEN); arrow(5.6,1.75,6.4,2.4,ACC2)
box(6.4,0.5,3.2,0.9,"Exact re-evaluation\n+ select best feasible U",INK)
arrow(8.0,2.15,8.0,1.4)
ax.text(5,5.7,"BB84 U-only DiffusionNAG attack pipeline",ha="center",fontsize=13,weight="bold",color=INK)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_dataflow.png",dpi=200,bbox_inches="tight"); plt.close()

# ---- Fig 2: envelopes + achieved ------------------------------------------
fig,ax=plt.subplots(figsize=(7.0,4.6))
qs=[i/400 for i in range(1,200)]
ax.plot(qs,[henv(q) for q in qs],color=ACC2,lw=2.2,label="Helstrom envelope  F_AE = 1/2 + sqrt(Q(1-Q))")
ax.plot(qs,[h2(q) for q in qs],color=ACCENT,lw=2.2,label="Holevo ceiling  chi = h(Q)")
hr=R["helstrom_reach"]
ax.scatter([hr[k]["su4_qber"] for k in hr],[hr[k]["su4_F_AE"] for k in hr],s=90,color=ACC2,
           edgecolor="white",zorder=5,marker="o",label="SU(4) F_AE achieved (on envelope)")
hc=R["holevo_ceiling"]
ax.scatter([hc[k]["su4_qber"] for k in hc],[hc[k]["su4_chi"] for k in hc],s=90,color=GREY,
           edgecolor="white",zorder=5,marker="s",label="SU(4) chi achieved (below h(Q))")
ax.scatter([hc[k]["su8_qber"] for k in hc],[hc[k]["su8_chi"] for k in hc],s=110,color=GREEN,
           edgecolor="white",zorder=6,marker="D",label="SU(8) chi achieved (reaches h(Q))")
ax.set_xlabel("QBER  Q"); ax.set_ylabel("Eve figure of merit")
ax.set_xlim(0,0.25); ax.set_ylim(0,1.0)
ax.legend(fontsize=8.0,loc="upper left",framealpha=0.95)
ax.set_title("One probe saturates Helstrom; a second probe is needed for Holevo",fontsize=11.5,weight="bold")
ax.grid(alpha=0.18)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_envelopes.png",dpi=200,bbox_inches="tight"); plt.close()

# ---- Fig 3: Holevo gap bars -----------------------------------------------
fig,ax=plt.subplots(figsize=(7.0,3.8))
targets=list(hc.keys()); n=len(targets); x=np.arange(n); w=0.26
hQ=[h2(hc[k]["su8_qber"]) for k in targets]
s4=[hc[k]["su4_chi"] for k in targets]; s8=[hc[k]["su8_chi"] for k in targets]
ax.bar(x-w,s4,w,color=GREY,label="SU(4) one probe")
ax.bar(x,s8,w,color=GREEN,label="SU(8) two probes")
ax.bar(x+w,hQ,w,color=ACCENT,label="h(Q) collective bound")
ax.set_xticks(x); ax.set_xticklabels([f"Q~{k}" for k in targets])
ax.set_ylabel("Holevo chi"); ax.set_ylim(0,0.75)
ax.legend(fontsize=9,ncol=3,loc="upper left")
ax.set_title("Holevo information: the SU(8) probe closes the one-probe gap",fontsize=11.5,weight="bold")
ax.grid(axis="y",alpha=0.18)
for i,(a,b) in enumerate(zip(s4,s8)):
    ax.text(i-w,a+0.01,f"{a:.2f}",ha="center",fontsize=8)
    ax.text(i,b+0.01,f"{b:.2f}",ha="center",fontsize=8,weight="bold",color=GREEN)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_holevo_bars.png",dpi=200,bbox_inches="tight"); plt.close()

# ---- Fig 4: guided sampler % of h(Q) --------------------------------------
fig,ax=plt.subplots(figsize=(7.2,4.0))
labels=[f"{d['channel']}\ns={d['strength']}" for d in S]
pct=[d["chi_pct_of_hQ"] for d in S]
x=np.arange(len(S))
bars=ax.bar(x,pct,0.55,color=[GREEN if p>=85 else GOLD for p in pct])
ax.axhline(100,color=ACCENT,lw=1.8,ls="--")
ax.text(len(S)-0.5,101.5,"collective ceiling  h(Q) = 100%",ha="right",va="bottom",
        fontsize=8.5,color=ACCENT,weight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=9)
ax.set_ylabel("achieved chi as % of h(Q)"); ax.set_ylim(0,112)
ax.set_title("Trained guided sampler: SU(8) attacks reach 82-94% of the collective ceiling",
             fontsize=11,weight="bold")
for i,(p,d) in enumerate(zip(pct,S)):
    ax.text(i,p+1.5,f"{p:.0f}%",ha="center",fontsize=9,weight="bold")
    ax.text(i,4,f"Q={d['selected_qber']:.2f}\nchi={d['selected_chi']:.2f}",ha="center",
            fontsize=7.5,color="white",weight="bold")
ax.grid(axis="y",alpha=0.18)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_sampler.png",dpi=200,bbox_inches="tight"); plt.close()

# ---- Fig 5: amplitude-damping benchmark vs paper --------------------------
fig,ax=plt.subplots(figsize=(7.0,4.0))
ad=R["amplitude_damping_helstrom"]
gammas=sorted(ad.keys(),key=float)
paper=[ad[g]["paper_F_AE"] for g in gammas]
ours=[ad[g]["su4_F_AE"] for g in gammas]
x=np.arange(len(gammas)); w=0.36
ax.bar(x-w/2,paper,w,color=GREY,label="Mordarski et al. (reproduced)")
ax.bar(x+w/2,ours,w,color=ACC2,label="This work (exact-optimized F_AE)")
ax.set_xticks(x); ax.set_xticklabels([f"gamma={g}" for g in gammas])
ax.set_ylabel("Eve fidelity  F_AE"); ax.set_ylim(0.70,0.90)
ax.set_title("Amplitude-damping benchmark: this work meets/exceeds the paper",fontsize=11,weight="bold")
for i,(p,o) in enumerate(zip(paper,ours)):
    ax.text(i-w/2,p+0.004,f"{p:.3f}",ha="center",fontsize=8)
    ax.text(i+w/2,o+0.004,f"{o:.3f}",ha="center",fontsize=8,weight="bold",color=ACC2)
ax.legend(fontsize=9,loc="upper right"); ax.grid(axis="y",alpha=0.18)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_benchmark.png",dpi=200,bbox_inches="tight"); plt.close()

print("figures written to", FIG)
