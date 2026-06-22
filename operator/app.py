"""
Text-classifier routing operator (PEARC '26 deployments-track deliverable).

A FastAPI controller that routes each classification request to either the
Complement Naive Bayes model (cheap, CPU) or an LLM endpoint (expensive, GPU),
based on declarative thresholds — the operationalization of the paper's decision
line. Exposes Prometheus metrics so the routing decision is observable in-cluster.

Decision rule (per request, overridable by the request context):
  - If labeled examples available >= MIN_LABELED_EXAMPLES  -> route to CNB
    (NB is the cost-rational choice once enough labels exist), UNLESS the caller's
    latency budget is so loose AND labels so few that the LLM is warranted.
  - Else (few labels) -> route to the LLM (zero/few-shot).
  - A hard latency budget (max_latency_ms) below the LLM's typical latency forces CNB.

Prometheus (fixes review 7.2 — model is a LABELED gauge, never a string-valued gauge):
  textclassifier_selected_model{model="cnb"|"llm"} 1      # one-hot, last decision
  textclassifier_requests_total{model=...}                # counter
  textclassifier_decision_latency_seconds                 # routing overhead histogram
  textclassifier_inference_latency_seconds{model=...}     # backend latency histogram
"""
import os
import time

from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import (Counter, Gauge, Histogram, CONTENT_TYPE_LATEST,
                               generate_latest)
from starlette.responses import Response

# ── Config (also set via Helm values -> env) ───────────────────────────────────
MIN_LABELED_EXAMPLES = int(os.environ.get("MIN_LABELED_EXAMPLES", "500"))  # decision-N
LLM_TYPICAL_LATENCY_MS = float(os.environ.get("LLM_TYPICAL_LATENCY_MS", "2000"))
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://ellm.nrp-nautilus.io/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-small")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "EMPTY")
TRAIN_N = int(os.environ.get("TRAIN_N", "10000"))

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
TASK = ("You are a news topic classifier. Classify the article into exactly one of: "
        "World, Sports, Business, Sci/Tech. Reply with only the topic name.")

# ── Metrics ────────────────────────────────────────────────────────────────────
SELECTED = Gauge("textclassifier_selected_model", "1 for the last selected model", ["model"])
REQS = Counter("textclassifier_requests_total", "Requests routed", ["model"])
DECISION_LAT = Histogram("textclassifier_decision_latency_seconds", "Routing overhead")
INFER_LAT = Histogram("textclassifier_inference_latency_seconds", "Backend latency", ["model"])
for m in ("cnb", "llm"):
    SELECTED.labels(model=m).set(0)

app = FastAPI(title="text-classifier-operator")
_state = {"nb": None, "client": None}


class ClassifyRequest(BaseModel):
    text: str
    labeled_examples: int | None = None   # labels available for THIS workload
    max_latency_ms: float | None = None   # caller's latency budget
    dry_run: bool = False                 # return routing decision only (no inference)


def _route(labeled_examples: int, max_latency_ms: float | None) -> tuple[str, str]:
    """Return (model, reason)."""
    if max_latency_ms is not None and max_latency_ms < LLM_TYPICAL_LATENCY_MS:
        return "cnb", f"latency budget {max_latency_ms:.0f}ms < LLM ~{LLM_TYPICAL_LATENCY_MS:.0f}ms"
    if labeled_examples >= MIN_LABELED_EXAMPLES:
        return "cnb", f"labeled_examples {labeled_examples} >= decision-N {MIN_LABELED_EXAMPLES}"
    return "llm", f"labeled_examples {labeled_examples} < decision-N {MIN_LABELED_EXAMPLES}"


@app.on_event("startup")
def _startup():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline
    try:
        from datasets import load_dataset
        ds = load_dataset("fancyzhx/ag_news")
        tr = ds["train"].shuffle(seed=42).select(range(TRAIN_N))
        X = [e["text"] for e in tr]
        y = [LABELS[e["label"]] for e in tr]
    except Exception as e:  # offline fallback: tiny built-in seed set
        print(f"[startup] dataset load failed ({e}); using tiny seed set")
        X = ["stocks fell on the market", "the team won the game",
             "new chip released by company", "president signs treaty"] * 8
        y = ["Business", "Sports", "Sci/Tech", "World"] * 8
    nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100_000,
                                             sublinear_tf=True)),
                   ("clf", ComplementNB())])
    nb.fit(X, y)
    _state["nb"] = nb
    print(f"[startup] CNB trained on {len(X)} examples; decision-N={MIN_LABELED_EXAMPLES}")


def _classify_nb(text: str) -> str:
    return str(_state["nb"].predict([text])[0])


def _classify_llm(text: str) -> str:
    from openai import OpenAI
    if _state["client"] is None:
        _state["client"] = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    prompt = f"{TASK}\n\nArticle: {text[:1000]}\nReply with only one label: {', '.join(LABELS)}."
    r = _state["client"].chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=2000,
        messages=[{"role": "user", "content": prompt}])
    out = (r.choices[0].message.content or "").strip().lower()
    hits = [l for l in LABELS if l.lower() in out]
    return max(hits, key=len) if hits else "__unmatched__"


@app.post("/classify")
def classify(req: ClassifyRequest):
    t0 = time.perf_counter()
    labeled = req.labeled_examples if req.labeled_examples is not None else 0
    model, reason = _route(labeled, req.max_latency_ms)
    DECISION_LAT.observe(time.perf_counter() - t0)
    for m in ("cnb", "llm"):
        SELECTED.labels(model=m).set(1 if m == model else 0)
    REQS.labels(model=model).inc()

    if req.dry_run:
        return {"model": model, "reason": reason, "prediction": None,
                "decision_n": MIN_LABELED_EXAMPLES, "dry_run": True}

    t1 = time.perf_counter()
    pred = _classify_nb(req.text) if model == "cnb" else _classify_llm(req.text)
    INFER_LAT.labels(model=model).observe(time.perf_counter() - t1)
    return {"model": model, "reason": reason, "prediction": pred,
            "decision_n": MIN_LABELED_EXAMPLES}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "nb_ready": _state["nb"] is not None,
            "decision_n": MIN_LABELED_EXAMPLES}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
