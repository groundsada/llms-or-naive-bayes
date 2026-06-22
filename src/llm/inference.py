"""
LLM inference wrapper using OpenAI-compatible API (NRP endpoint).
Supports zero-shot and few-shot classification.
"""
import os
import time
import random
from typing import Optional
from openai import OpenAI


# Endpoint + token come from the environment so the same code can target either the
# self-hosted vLLM Service (Qwen3.6-27B) or the managed NRP endpoint (qwen3 397B).
# LLM_BASE_URL / LLM_API_KEY are the primary names; NRP_* kept as fallbacks.
DEFAULT_ENDPOINT = "https://ellm.nrp-nautilus.io/v1"
LLM_ENDPOINT = os.environ.get("LLM_BASE_URL") or os.environ.get("NRP_ENDPOINT") or DEFAULT_ENDPOINT
LLM_TOKEN = (
    os.environ.get("LLM_API_KEY")
    or os.environ.get("NRP_LLM_TOKEN")
    or "EMPTY"  # vLLM ignores the key; managed endpoint must inject a real one via env
)

# Sentinel returned when the model's reply matches no label — counted as a wrong
# prediction (honest) rather than silently falling back to labels[0].
UNMATCHED = "__unmatched__"

# Models that do internal chain-of-thought and need more tokens to produce a final answer
THINKING_MODELS = {"qwen3", "qwen3-small", "kimi", "glm-4.7", "glm-v", "glm-5",
                   "minimax-m2", "gpt-oss", "gemma", "gemma-small"}


def get_client(base_url: str = None, api_key: str = None):
    return OpenAI(api_key=api_key or LLM_TOKEN, base_url=base_url or LLM_ENDPOINT)


def build_zero_shot_prompt(text: str, labels: list[str], task_description: str) -> str:
    label_str = ", ".join(f'"{l}"' for l in labels)
    return (
        f"{task_description}\n\n"
        f"Text: {text[:1000]}\n\n"
        f"Reply with only one of these labels: {label_str}. No explanation."
    )


def build_few_shot_prompt(
    text: str,
    labels: list[str],
    task_description: str,
    examples: list[dict],  # [{"text": ..., "label": ...}]
) -> str:
    label_str = ", ".join(f'"{l}"' for l in labels)
    shots = "\n".join(
        f'Text: {ex["text"][:300]}\nLabel: {ex["label"]}'
        for ex in examples
    )
    return (
        f"{task_description}\n\n"
        f"Examples:\n{shots}\n\n"
        f"Now classify:\nText: {text[:1000]}\n\n"
        f"Reply with only one of these labels: {label_str}. No explanation."
    )


def classify_single(
    client: OpenAI,
    prompt: str,
    model: str,
    labels: list[str],
    temperature: float = 0.0,
    max_tokens: int = 10,
) -> tuple[str, float]:
    """Returns (predicted_label, latency_seconds)."""
    # Thinking models need more tokens to finish internal reasoning before producing output
    effective_max_tokens = 2000 if model in THINKING_MODELS else max_tokens

    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=effective_max_tokens,
    )
    latency = time.perf_counter() - t0

    content = response.choices[0].message.content
    # Thinking models sometimes put final answer after reasoning block
    if content is None:
        extra = getattr(response.choices[0].message, "model_extra", {}) or {}
        content = extra.get("reasoning_content") or extra.get("reasoning") or ""
    raw = (content or "").strip().lower()

    # Exact match first (robust for many-class where labels share prefixes).
    for label in labels:
        if raw == label.lower():
            return label, latency
    # Else longest substring match, so a specific label ("gun politics") wins over a
    # shorter one ("general politics") that is also a substring of the reply.
    hits = [l for l in labels if l.lower() in raw]
    if hits:
        return max(hits, key=lambda l: len(l)), latency
    # No label found — honest miss, not a labels[0] freebie.
    return UNMATCHED, latency


def run_llm_benchmark(
    X_test: list[str],
    y_test: list,
    X_train: list[str],
    y_train: list,
    labels: list[str],
    task_description: str,
    model: str,
    mode: str = "zero_shot",  # "zero_shot" or "few_shot"
    few_shot_k: int = 5,
    max_samples: Optional[int] = None,
    verbose: bool = True,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
):
    """Run LLM classification on test set. Returns (predictions, latencies)."""
    client = get_client(base_url=base_url, api_key=api_key)

    few_shot_examples = []
    if mode == "few_shot":
        # Sample k examples per label
        label_to_indices = {}
        for i, lbl in enumerate(y_train):
            label_to_indices.setdefault(lbl, []).append(i)
        for lbl in labels:
            idxs = label_to_indices.get(lbl, [])
            sampled = random.sample(idxs, min(few_shot_k, len(idxs)))
            for idx in sampled:
                few_shot_examples.append({"text": X_train[idx], "label": lbl})
        random.shuffle(few_shot_examples)

    samples = list(zip(X_test, y_test))
    if max_samples:
        samples = samples[:max_samples]

    def _prompt_for(text):
        if mode == "few_shot":
            return build_few_shot_prompt(text, labels, task_description, few_shot_examples)
        return build_zero_shot_prompt(text, labels, task_description)

    # Parallelize requests — the endpoint serves them concurrently, so wall-clock drops
    # ~CONCURRENCY-fold. Per-request latency is still measured per call (each thread times
    # its own request), so avg latency stays meaningful. Order is preserved.
    concurrency = int(os.environ.get("LLM_CONCURRENCY", "8"))
    if concurrency > 1:
        from concurrent.futures import ThreadPoolExecutor

        def work(item):
            text, _ = item
            try:
                return classify_single(client, _prompt_for(text), model, labels)
            except Exception as e:
                return UNMATCHED, 0.0

        predictions, latencies = [], []
        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for pred, latency in ex.map(work, samples):
                predictions.append(pred)
                latencies.append(latency)
                done += 1
                if verbose and done % 100 == 0:
                    print(f"  [{done}/{len(samples)}] classified ({concurrency}-way)")
        return predictions, latencies

    predictions = []
    latencies = []

    for i, (text, true_label) in enumerate(samples):
        if verbose and i % 50 == 0:
            print(f"  [{i}/{len(samples)}] classifying...")

        prompt = _prompt_for(text)

        try:
            pred, latency = classify_single(client, prompt, model, labels)
        except Exception as e:
            print(f"  Error at sample {i}: {e}")
            pred = UNMATCHED
            latency = 0.0

        predictions.append(pred)
        latencies.append(latency)

    return predictions, latencies
