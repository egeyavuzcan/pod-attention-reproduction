"""Prints the numbers in the README from the raw files in results/. Run from the repository root."""
import pandas as pd


def gain(base, new):
    return 100 * (base / new - 1)


print("Figure 6 (Yi-6B): mean / max speedup over serial")
d = pd.read_csv("results/fig6.txt", sep=";", index_col=False)
for bs, g in d.groupby("bs"):
    print(f"  decode batch {bs}:", ", ".join(
        f"{n} {(g.fa_serial / g[c]).mean():.2f}x / {(g.fa_serial / g[c]).max():.2f}x"
        for n, c in (("streams", "fa_streams"), ("HFuse", "Hfuse"), ("POD", "fa_fused"))))

print("Figure 7: mean gain over serial")
d = pd.read_csv("results/fig7_parsed.txt", sep="\t")
for n, c in (("CTA", "cta(sequential)-barrier"), ("streams", "kernel(streams)"),
             ("intra-thread", "intra-thread-barrier"), ("SM-aware CTA", "cta(sm-aware)-barrier")):
    print(f"  {n}: {gain(d.serial, d[c]).mean():.1f}%")

d = pd.read_csv("results/fig11_nofi.txt", sep=";", index_col=False)
f = d[(d.fa_p >= .2 * d.fa_serial) & (d.fa_d >= .2 * d.fa_serial)]
for name, x in (("filtered as in the paper", f), ("all configurations", d)):
    print(f"Figure 11, {name}: n={len(x)}")
    for n, c in (("streams", "fa_stream"), ("HFuse", "HFuse"), ("POD", "fa_fused")):
        g = gain(x.fa_serial, x[c])
        print(f"  {n}: mean {g.mean():.1f}%, median {g.median():.1f}%, min {g.min():.1f}%, "
              f"max {g.max():.1f}%, slower than serial in {(g < 0).sum()}")

print("Figure 13 (Llama-3-8B): faster CTA count per batch size (rows) and context length (columns)")
d = pd.read_csv("results/fig13.txt", sep=";", index_col=False)
d["best"] = ["2" if a < b else "4" if b < a else "=" for a, b in zip(d.fu_2cta, d.fu_4cta)]
print(d.pivot(index="bs", columns="cl", values="best").to_string())

print("Figure 14: time saved by proportional over 50:50 scheduling")
d = pd.read_csv("results/fig14.txt", sep="\t")
for m in ("llama", "yi"):
    print(f"  {m}:", ", ".join(f"{b}: {100 * (1 - p / e):.1f}%" for b, e, p in
                               zip(d.bs, d[f"equal-{m}"], d[f"proportional-{m}"])))
