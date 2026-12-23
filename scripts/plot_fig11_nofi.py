# Figure 11 without FlashInfer; same 20% filter as the paper (Section 5.1)
import pandas as pd, numpy as np, matplotlib.pyplot as plt
d=pd.read_csv("results/fig11_nofi.txt",sep=";",index_col=False)
f=d[(d.fa_p>=.2*d.fa_serial)&(d.fa_d>=.2*d.fa_serial)]
C=[("fa_stream","FA_Streams","tab:brown"),("HFuse","FA_HFuse","tab:red"),("fa_fused","POD","tab:green")]
S=[100*(f.fa_serial/f[c]-1) for c,_,_ in C]
fig,a=plt.subplots(figsize=(8.2,4.4)); v=a.violinplot(S,showmedians=True,widths=.7)
for b,(_,_,k) in zip(v["bodies"],C): b.set_facecolor(k); b.set_alpha(.75)
for l in("cbars","cmaxes","cmins","cmedians"): v[l].set_color("#333"); v[l].set_linewidth(1.5)
a.axhline(0,color="black",lw=1.8); a.set_xticks([1,2,3],[f"{n}\nmean {x.mean():.0f}%" for (_,n,_),x in zip(C,S)],fontsize=15); a.set_xlim(.4,3.6); a.set_ylabel("Speedup over FA_Serial (%)",fontsize=14); a.tick_params(axis="y",labelsize=13); a.grid(axis="y",alpha=.5); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/fig11.png",dpi=160)
