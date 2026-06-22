"""
Combined 3-panel decision-line figure for the paper (the #1 reviewer ask, 1.3):
NB & DistilBERT accuracy vs N, with the LLM zero-shot constant line (from cascade's
llm_only_acc) and the marked decision-N (smallest N where NB >= LLM zero-shot).
Output: figures/ncurve_combined.pdf
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
DATASETS = [("amazon_sentiment", "Amazon Polarity"), ("ag_news", "AG News"),
            ("20newsgroups", "20 Newsgroups")]

fig, axes = plt.subplots(1, 3, figsize=(9, 2.7))
for ax, (ds, title) in zip(axes, DATASETS):
    nc = json.load(open(f"{RES}/ncurve_{ds}.json"))
    ns = [x["n"] for x in nc["nb"]]
    nb = [x["accuracy"] for x in nc["nb"]]
    db = [x["accuracy"] for x in nc["distilbert"]]
    ax.plot(ns, nb, "o-", color="#1f77b4", label="Complement NB")
    ax.plot(ns, db, "s--", color="#ff7f0e", label="DistilBERT (FT)")
    try:
        llm = json.load(open(f"{RES}/cascade_{ds}.json"))["llm_only_acc"]
        ax.axhline(llm, color="gray", ls=":", label="LLM zero-shot")
        cross = next((n for n, a in zip(ns, nb) if a >= llm), None)
        if cross:
            ax.axvline(cross, color="red", alpha=0.35)
            ax.text(cross, 0.02 + ax.get_ylim()[0], f"N$\\geq${cross}", color="red", fontsize=7)
    except FileNotFoundError:
        pass
    ax.set_xscale("log")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Labeled examples $N$", fontsize=8)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("Accuracy", fontsize=8)
axes[0].legend(fontsize=6.5, loc="lower right")
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/ncurve_combined.pdf", bbox_inches="tight")
print("wrote figures/ncurve_combined.pdf")
