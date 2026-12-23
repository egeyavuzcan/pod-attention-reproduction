import pandas as pd, matplotlib.pyplot as plt
P=[("prefill","cl","Prefill attention only","Context length"),("decode","bs","Decode attention only","Decode batch size"),("fused","bs","POD-Attention","Hybrid batch config")]
fig,ax=plt.subplots(1,3,figsize=(16,4.6),sharey=True)
for a,(f,c,t,x) in zip(ax,P):
    d=pd.read_csv(f"results/fig1/{f}.csv",sep=";"); l=d[c].astype(str).str.upper(); r=range(len(d))
    b1=a.bar([i-.2 for i in r],d["sm-util"],.4,color="#2459C2",label="Compute")
    b2=a.bar([i+.2 for i in r],d["dram-util"],.4,color="#D9772F",label="Memory bandwidth")
    for b in(b1,b2): a.bar_label(b,fmt="%.0f",fontsize=11)
    a.set_xticks(list(r),l,fontsize=12); a.set_title(t,fontsize=15,fontweight="bold"); a.set_xlabel(x,fontsize=13); a.set_ylim(0,108); a.spines[["top","right"]].set_visible(False)
ax[0].set_ylabel("Utilization (%)",fontsize=13); ax[0].legend(fontsize=12,loc="upper left",frameon=False)
fig.tight_layout(); fig.savefig("figures/fig1.png",dpi=130)
