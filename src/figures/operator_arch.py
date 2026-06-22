"""
Operator architecture figure (reviewer B5: "add an architecture figure").
Single-column block diagram of the Helm operator's routing control loop:
requests -> policy-driven router -> CNB (CPU) or LLM (GPU), with Prometheus
metrics feeding the decision and the selected-model gauge exported back out.
Output: figures/operator_arch.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FS = 7.0
fig, ax = plt.subplots(figsize=(3.3, 2.45))
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=FS, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.04,rounding_size=0.12",
                 linewidth=0.9, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=5)

def arrow(x1, y1, x2, y2, style="-|>", color="#333333", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                 mutation_scale=8, linewidth=lw, color=color,
                 connectionstyle=f"arc3,rad={rad}", zorder=4))

# --- nodes ---
box(0.1, 3.4, 1.7, 1.2, "Incoming\nrequests", "#eef2f7", "#90a4b8")
box(3.0, 3.25, 2.7, 1.55, "Router\n(control loop)\n7.2 us/req",
    "#fff3e0", "#e8a33d", fs=FS)
box(7.6, 5.2, 2.3, 1.3, "CNB\n(CPU)", "#e7f3e7", "#5fa85f")
box(7.6, 1.7, 2.3, 1.3, "LLM\n(GPU)", "#fde7e7", "#cf6b6b")

# policy thresholds feeding the router (top)
box(2.55, 6.2, 3.6, 1.5,
    "Policy thresholds\nminLabeledExamples\nmaxLatencyMs / targetThroughput",
    "#f3eefb", "#9b7fc4", fs=6.2)
# prometheus metrics feeding the router (bottom)
box(2.55, 0.15, 3.6, 1.35,
    "Prometheus metrics\nrate / latency / util / carbon",
    "#eaf4f9", "#6fa8c7", fs=6.2)

# --- edges ---
arrow(1.8, 4.0, 3.0, 4.0)                       # requests -> router
arrow(4.35, 6.2, 4.35, 4.8)                     # policy -> router (thresholds in)
arrow(5.7, 4.4, 7.6, 5.7, rad=-0.25)            # router -> CNB
arrow(5.7, 3.7, 7.6, 2.5, rad=0.25)             # router -> LLM
# bidirectional Router <-> Prometheus: read metrics in (left), export gauge out (right)
arrow(3.85, 1.5, 3.85, 3.25)                    # metrics -> router
arrow(4.85, 3.25, 4.85, 1.5, color="#6fa8c7")   # router -> prometheus (gauge out)
ax.text(3.7, 2.42, "metrics\nin", ha="right", va="center",
        fontsize=5.6, color="#333333", style="italic")
ax.text(5.0, 2.42, "gauge\nout", ha="left", va="center",
        fontsize=5.6, color="#3d6f8c", style="italic")

plt.tight_layout(pad=0.2)
os.makedirs("figures", exist_ok=True)
out = "figures/operator_arch.pdf"
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
