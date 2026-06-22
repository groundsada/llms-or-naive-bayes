"""
Operator microbenchmark (P7-T3): routing-decision overhead + decision-flip behavior as the
labeled-example count crosses the decision-N, plus a Prometheus /metrics snapshot.

Run against a port-forwarded operator:
    kubectl -n mfsada port-forward svc/text-classifier-operator 8080:8080 &
    python scripts/operator_microbench.py --url http://localhost:8080 --out results/operator_microbench.json
"""
import argparse
import json
import statistics
import time
import urllib.request


def post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url + "/classify", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read())
    return body, (time.perf_counter() - t0) * 1000  # ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--out", default="results/operator_microbench.json")
    ap.add_argument("--n-overhead", type=int, default=200)
    args = ap.parse_args()

    text = "Apple unveiled a new chip that boosts laptop performance and battery life."

    # 1) Decision-flip sweep across the decision-N (dry_run = decision only).
    flip = []
    for n in [50, 100, 250, 400, 500, 600, 1000, 2000, 5000]:
        body, ms = post(args.url, {"text": text, "labeled_examples": n, "dry_run": True})
        flip.append({"labeled_examples": n, "model": body["model"], "reason": body["reason"],
                     "round_trip_ms": ms})
        print(f"  N={n:5d} -> {body['model']:3s}  ({body['reason']})")

    # 2) Latency-budget override: many labels but a tight budget should force CNB.
    budget, _ = post(args.url, {"text": text, "labeled_examples": 5000,
                                "max_latency_ms": 50, "dry_run": True})
    print(f"  tight budget (50ms, N=5000) -> {budget['model']} ({budget['reason']})")

    # 3) Routing overhead distribution (dry_run round-trip incl. localhost network).
    lats = []
    for _ in range(args.n_overhead):
        _, ms = post(args.url, {"text": text, "labeled_examples": 1000, "dry_run": True})
        lats.append(ms)
    lats.sort()
    overhead = {"n": len(lats), "mean_ms": statistics.mean(lats),
                "p50_ms": lats[len(lats) // 2], "p99_ms": lats[int(len(lats) * 0.99)],
                "min_ms": lats[0], "max_ms": lats[-1]}
    print(f"  routing round-trip: mean={overhead['mean_ms']:.3f}ms p50={overhead['p50_ms']:.3f} "
          f"p99={overhead['p99_ms']:.3f}")

    # 4) One real CNB inference (non-dry) to record end-to-end NB-path latency.
    cnb_body, cnb_ms = post(args.url, {"text": text, "labeled_examples": 1000})
    print(f"  CNB inference round-trip: {cnb_ms:.2f}ms -> {cnb_body['prediction']}")

    # 5) /metrics snapshot.
    with urllib.request.urlopen(args.url + "/metrics", timeout=30) as r:
        metrics = r.read().decode()
    sel = [l for l in metrics.splitlines() if l.startswith("textclassifier_selected_model")]

    out = {"decision_n": flip[0].get("decision_n", 500),
           "decision_flip": flip, "latency_budget_override": budget,
           "routing_overhead": overhead,
           "cnb_inference_round_trip_ms": cnb_ms,
           "selected_model_gauge": sel}
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}")
    print("selected_model gauge lines:")
    for l in sel:
        print("  " + l)


if __name__ == "__main__":
    main()
