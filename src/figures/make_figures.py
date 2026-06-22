"""
Generate camera-ready figures from committed result JSONs (P3-T4, P4-T4, P6-T3).

Reads results/ and writes PDFs to figures/:
  - ncurve_<dataset>.pdf       : NB & DistilBERT accuracy vs N, with the LLM zero-shot
                                 constant line (from the P2 <dataset>_results.json) and the
                                 marked decision-N crossing.
  - throughput_<gpu>.pdf       : throughput vs batch size for DistilBERT & OLMo, NB CPU line.
  - cascade_<dataset>.pdf      : accuracy vs LLM-escalation fraction (NB->LLM cascade).

Run after collecting results:
    python -m src.figures.make_figures --results results --figures figures
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _llm_zeroshot_acc(results_dir, dataset):
    """Pull the qwen zero-shot accuracy from the P2 <dataset>_results.json, if present."""
    p = os.path.join(results_dir, f"{dataset}_results.json")
    if not os.path.exists(p):
        return None
    rows = json.load(open(p))
    for r in rows:
        if "zero-shot" in r.get("model", "").lower():
            return r.get("accuracy")
    return None


def fig_ncurve(results_dir, fig_dir):
    for p in sorted(glob.glob(os.path.join(results_dir, "ncurve_*.json"))):
        d = json.load(open(p))
        ds = d["dataset"]
        ns = [x["n"] for x in d["nb"]]
        nb = [x["accuracy"] for x in d["nb"]]
        db = [x["accuracy"] for x in d["distilbert"]]
        plt.figure(figsize=(4, 3))
        plt.plot(ns, nb, "o-", label="Complement NB")
        plt.plot(ns, db, "s--", label="DistilBERT (FT)")
        llm = _llm_zeroshot_acc(results_dir, ds)
        if llm is not None:
            plt.axhline(llm, color="gray", ls=":", label="LLM zero-shot")
            # decision-N = smallest N where NB >= LLM zero-shot
            cross = next((n for n, a in zip(ns, nb) if a >= llm), None)
            if cross:
                plt.axvline(cross, color="red", ls="-", alpha=0.4)
                plt.text(cross, plt.ylim()[0], f" N={cross}", color="red", fontsize=8)
        plt.xscale("log")
        plt.xlabel("Labeled examples N")
        plt.ylabel("Accuracy")
        plt.title(f"{ds}: accuracy vs N")
        plt.legend(fontsize=7)
        plt.tight_layout()
        out = os.path.join(fig_dir, f"ncurve_{ds}.pdf")
        plt.savefig(out)
        plt.close()
        print(f"  wrote {out}")


def fig_throughput(results_dir, fig_dir):
    for p in sorted(glob.glob(os.path.join(results_dir, "throughput_*.json"))):
        d = json.load(open(p))
        gpu = d.get("gpu", "gpu")
        plt.figure(figsize=(4, 3))
        for key, lbl, mk in [("distilbert_gpu", "DistilBERT", "s--"), ("olmo_gpu", "OLMo-2-1B", "o-")]:
            rows = d.get(key) or []
            if rows:
                bs = [r["batch_size"] for r in rows]
                tp = [r["throughput_samples_per_sec"] for r in rows]
                plt.plot(bs, tp, mk, label=lbl)
        nb = d.get("nb_cpu", {}).get("throughput_samples_per_sec")
        if nb:
            plt.axhline(nb, color="green", ls=":", label="NB CPU")
        plt.xscale("log", base=2)
        plt.yscale("log")
        plt.xlabel("Batch size")
        plt.ylabel("Throughput (samples/s)")
        plt.title(f"Throughput ({gpu})")
        plt.legend(fontsize=7)
        plt.tight_layout()
        slug = "".join(c if c.isalnum() else "-" for c in gpu).lower()
        out = os.path.join(fig_dir, f"throughput_{slug}.pdf")
        plt.savefig(out)
        plt.close()
        print(f"  wrote {out}")


def fig_cascade(results_dir, fig_dir):
    for p in sorted(glob.glob(os.path.join(results_dir, "cascade_*.json"))):
        d = json.load(open(p))
        ds = d["dataset"]
        rows = d["cascade"]
        esc = [r["escalation_frac"] for r in rows]
        acc = [r["accuracy"] for r in rows]
        plt.figure(figsize=(4, 3))
        plt.plot([e * 100 for e in esc], acc, "o-", label="NB→LLM cascade")
        plt.axhline(d["nb_only_acc"], color="green", ls=":", label="NB only")
        plt.axhline(d["llm_only_acc"], color="gray", ls="--", label="LLM only")
        plt.xlabel("LLM escalation (%)")
        plt.ylabel("Accuracy")
        plt.title(f"{ds}: cascade frontier")
        plt.legend(fontsize=7)
        plt.tight_layout()
        out = os.path.join(fig_dir, f"cascade_{ds}.pdf")
        plt.savefig(out)
        plt.close()
        print(f"  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    print("Generating figures...")
    fig_ncurve(args.results, args.figures)
    fig_throughput(args.results, args.figures)
    fig_cascade(args.results, args.figures)
    print("Done.")


if __name__ == "__main__":
    main()
