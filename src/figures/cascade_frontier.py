"""
Cascade accuracy-cost frontier (reviewer asks B5/B9): sweeping the NB confidence
threshold tau routes low-confidence samples to the LLM. Plot accuracy vs the
escalation fraction (a direct cost proxy) for each dataset; the left endpoint is
NB-only (free), the right endpoint is LLM-only (full cost).
Output: figures/cascade_frontier.pdf
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
DATASETS = [("amazon_sentiment", "Amazon Polarity", "#1f77b4", "o-"),
            ("ag_news", "AG News", "#ff7f0e", "s-"),
            ("20newsgroups", "20 Newsgroups", "#2ca02c", "^-")]

fig, ax = plt.subplots(figsize=(3.3, 2.6))
for ds, title, color, style in DATASETS:
    c = json.load(open(f"{RES}/cascade_{ds}.json"))
    pts = sorted(c["cascade"], key=lambda p: p["escalation_frac"])
    x = [p["escalation_frac"] for p in pts]
    y = [p["accuracy"] for p in pts]
    ax.plot(x, y, style, color=color, ms=3.5, lw=1.2, label=title)

ax.set_xlabel("Escalation fraction (cost proxy)", fontsize=8)
ax.set_ylabel("Accuracy", fontsize=8)
ax.tick_params(labelsize=7)
ax.set_xlim(-0.03, 1.03)
ax.grid(True, alpha=0.25, lw=0.5)
ax.text(0.0, ax.get_ylim()[0], "NB\nonly", fontsize=6, color="gray",
        ha="left", va="bottom")
ax.text(1.0, ax.get_ylim()[0], "LLM\nonly", fontsize=6, color="gray",
        ha="right", va="bottom")
ax.legend(fontsize=6.5, loc="center right")
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/cascade_frontier.pdf", bbox_inches="tight")
print("wrote figures/cascade_frontier.pdf")
