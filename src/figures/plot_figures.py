"""
Generate all paper figures from existing benchmark data.
Outputs PDFs to paper/figures/ for \includegraphics in paper.tex.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

OUT = os.path.join(os.path.dirname(__file__), "../../paper/figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
})

# ── Figure 1: Pareto frontier (accuracy vs throughput) ────────────────────
fig, ax = plt.subplots(figsize=(3.3, 2.6))

# Data from paper tables (AG News, RTX 3090 throughput benchmarks)
models = [
    ("NB (CPU)",                89.1,  26240,  "C0", "o", 70),
    ("LR (CPU)",                88.4,  26000,  "C0", "v", 50),
    ("DistilBERT\n(fine-tuned)",92.3,   1192,  "C1", "s", 60),
    ("RoBERTa\n(fine-tuned)",   93.1,    686,  "C2", "^", 60),
    ("Qwen3.5-8B\nzero-shot",   86.8,    2.4,  "C3", "D", 50),
    ("Qwen3.5-8B\nfew-shot k=5",89.7,   2.4,  "C4", "P", 50),
]

offsets = {
    "NB (CPU)":                  (1.25,  0.3),
    "LR (CPU)":                  (1.25, -1.2),
    "DistilBERT\n(fine-tuned)":  (1.25,  0.3),
    "RoBERTa\n(fine-tuned)":     (1.25,  0.3),
    "Qwen3.5-8B\nzero-shot":     (1.25, -1.4),
    "Qwen3.5-8B\nfew-shot k=5":  (1.25,  0.3),
}

for label, acc, tput, color, marker, size in models:
    ax.scatter(tput, acc, color=color, marker=marker, s=size, zorder=5,
               edgecolors="white", linewidths=0.5)
    dx, dy = offsets.get(label, (1.25, 0.3))
    ax.annotate(label, xy=(tput, acc), xytext=(tput * dx, acc + dy),
                fontsize=6.5, color=color, va="center")

# Pareto front: NB, DistilBERT, RoBERTa
pareto_x = [686, 1192, 26240]
pareto_y = [93.1, 92.3, 89.1]
ax.plot(pareto_x, pareto_y, "k--", lw=0.8, alpha=0.4, label="Pareto frontier")

ax.set_xscale("log")
ax.set_xlabel("Throughput (samples/sec, log scale)")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(83, 95)
ax.set_xlim(1, 120000)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{int(x):,}" if x >= 1 else f"{x:.1f}"))
ax.set_xticks([2, 50, 686, 1192, 26240])
ax.set_xticklabels(["2", "50", "686", "1,192", "26,240"], rotation=30, ha="right")
ax.grid(True, which="major", ls=":", alpha=0.4)
ax.set_title("Accuracy–Throughput Pareto Frontier (AG News)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pareto_frontier.pdf"), bbox_inches="tight")
print("Saved pareto_frontier.pdf")
plt.close()

# ── Figure 2: GPU throughput vs batch size ─────────────────────────────────
fig, ax = plt.subplots(figsize=(3.3, 2.6))

# RTX 3090 data
bs_rtx   = [1,   4,   8,   16,  32,  64,  128, 256, 512]
tput_rtx = [74, 215, 220, 210, 201, 191, 179, 164, 156]

# V100-16GB data
bs_v100   = [1,  4,  8,  16,  32,  64, 128, 256, 512]
tput_v100 = [16, 42, 46,  45,  42,  39,  36,  34,  33]

# DistilBERT on RTX 3090
bs_distil   = [64,   128,  256]
tput_distil = [1192, 1174, 1157]

ax.plot(bs_rtx, tput_rtx, "C0o-", ms=4, lw=1.2, label="OLMo-2-1B (RTX 3090)")
ax.plot(bs_v100, tput_v100, "C0s--", ms=4, lw=1.0, alpha=0.7, label="OLMo-2-1B (V100-16GB)")
ax.plot(bs_distil, tput_distil, "C1^-", ms=4, lw=1.2, label="DistilBERT (RTX 3090)")

# NB baseline
nb_cpu_rtx = 26240
nb_cpu_v100 = 14742
ax.axhline(nb_cpu_rtx, color="C0", ls=":", lw=1.0, alpha=0.6)
ax.axhline(nb_cpu_v100, color="C0", ls="-.", lw=1.0, alpha=0.6)
ax.annotate("NB CPU (RTX node)", xy=(512, nb_cpu_rtx), xytext=(200, nb_cpu_rtx * 1.05),
            fontsize=6.5, color="C0", alpha=0.8)
ax.annotate("NB CPU (V100 node)", xy=(512, nb_cpu_v100), xytext=(150, nb_cpu_v100 * 1.08),
            fontsize=6.5, color="C0", alpha=0.6)

ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Batch size")
ax.set_ylabel("Throughput (samples/sec)")
ax.set_xticks([1, 4, 8, 16, 32, 64, 128, 256, 512])
ax.set_xticklabels([1, 4, 8, 16, 32, 64, 128, 256, 512])
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{int(x):,}" if x >= 100 else f"{int(x)}"))
ax.legend(loc="lower left", framealpha=0.8)
ax.grid(True, which="major", ls=":", alpha=0.4)
ax.set_title("GPU Throughput vs. Batch Size")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "throughput_curve.pdf"), bbox_inches="tight")
print("Saved throughput_curve.pdf")
plt.close()

# ── Figure 3: N-curve (measured results from bayes-ncurve k8s job) ────────
fig, ax = plt.subplots(figsize=(3.3, 2.6))
ns = [50, 100, 250, 500, 1000, 2000, 5000, 10000]
# Measured results from bayes-ncurve Kubernetes job
nb_acc       = [52.0, 58.0, 75.4, 80.6, 82.6, 83.4, 84.6, 85.6]
distil_acc   = [61.0, 76.2, 81.0, 84.2, 87.2, 88.8, 90.0, 90.2]
zeroshot_acc = [88.0] * len(ns)   # constant (no training)
fewshot_acc  = [84.0] * len(ns)   # constant (k=5 in-context)

ax.plot(ns, nb_acc,       "C0o-",  ms=4, lw=1.2, label="CNB (TF-IDF 2gram)")
ax.plot(ns, distil_acc,   "C1s-",  ms=4, lw=1.2, label="DistilBERT (fine-tuned)")
ax.plot(ns, zeroshot_acc, "C3--",  lw=1.0,        label="Llama 3 zero-shot")
ax.plot(ns, fewshot_acc,  "C4-.",  lw=1.0,        label="Llama 3 few-shot k=5")

ax.set_xscale("log")
ax.set_xlabel("Training set size N (log scale)")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(45, 95)
ax.set_xticks(ns)
ax.set_xticklabels(["50","100","250","500","1K","2K","5K","10K"])
ax.legend(loc="lower right", framealpha=0.8)
ax.grid(True, which="major", ls=":", alpha=0.4)
ax.set_title("Accuracy vs. Training Set Size (AG News)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "ncurve.pdf"), bbox_inches="tight")
print("Saved ncurve.pdf (measured results)")
plt.close()

# ── Figure 4: Three-tier cascade accuracy–throughput curve (measured) ─────
fig, ax = plt.subplots(figsize=(3.3, 2.6))

# Measured three-tier cascade results (bayes-speculative-v2, tau_nb / tau_db sweep)
cascade_tput = [218, 325, 414, 243, 467, 273, 530]
cascade_acc  = [87.6, 88.8, 90.0, 87.6, 90.0, 88.0, 90.2]

# Reference points (v2 run)
nb_tput, nb_acc         = 18239, 85.6
distil_tput, distil_acc = 854,   90.8
olmo_tput, olmo_acc     = 30,    72.0   # 500-sample training; standalone 92.9%

ax.scatter(nb_tput, nb_acc, color="C0", marker="o", s=70, zorder=5,
           edgecolors="white", linewidths=0.5, label="NB (CPU)")
ax.scatter(distil_tput, distil_acc, color="C1", marker="s", s=70, zorder=5,
           edgecolors="white", linewidths=0.5, label="DistilBERT only")
ax.scatter(olmo_tput, olmo_acc, color="C3", marker="D", s=50, zorder=5,
           edgecolors="white", linewidths=0.5, label="OLMo only")
ax.scatter(cascade_tput, cascade_acc, color="C2", marker="^", s=50, zorder=5,
           edgecolors="white", linewidths=0.5, label="3-tier cascade")

# Highlight best operating point
ax.scatter([530], [90.2], color="C2", marker="*", s=180, zorder=6,
           edgecolors="black", linewidths=0.5)
ax.annotate("best\n(τ=0.7/0.7)", xy=(530, 90.2), xytext=(700, 89.2),
            fontsize=6, color="C2", arrowprops=dict(arrowstyle="->", lw=0.6, color="C2"))

ax.set_xscale("log")
ax.set_xlabel("Effective throughput (samples/sec, log scale)")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(70, 93)
ax.set_xlim(20, 30000)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{int(x):,}" if x >= 100 else f"{int(x)}"))
ax.legend(loc="lower left", framealpha=0.8, fontsize=7)
ax.grid(True, which="major", ls=":", alpha=0.4)
ax.set_title("Speculative Cascade Accuracy vs. Throughput")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "speculative_cascade.pdf"), bbox_inches="tight")
print("Saved speculative_cascade.pdf (measured)")
plt.close()

print("All figures saved to paper/figures/")
