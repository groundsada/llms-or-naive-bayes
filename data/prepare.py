"""
Dataset preparation utilities.
Loads datasets from HuggingFace and prepares them for benchmarking.

n_train / n_test semantics:
  - a positive int  -> subsample that many examples (shuffled, fixed seed)
  - None or 0       -> use the FULL split (the "--full" mode for subsample-justification)
"""
from datasets import load_dataset


def _take(split, n, seed):
    """Shuffle and take n examples, or the whole split if n is falsy."""
    split = split.shuffle(seed=seed)
    if n:
        n = min(n, len(split))
        split = split.select(range(n))
    return split


def load_amazon_sentiment(n_train=10000, n_test=2000, seed=42):
    """
    Amazon Polarity dataset: binary sentiment (positive/negative).
    Full dataset is 3.6M train, 400k test — we subsample for speed by default.
    Pass n_train=None / n_test=None for the full split.
    """
    # Canonical namespaced id (newer datasets/huggingface_hub reject the bare "amazon_polarity").
    ds = load_dataset("fancyzhx/amazon_polarity")

    train = _take(ds["train"], n_train, seed)
    test = _take(ds["test"], n_test, seed)

    def to_text(ex):
        return ex["title"] + " " + ex["content"]

    X_train = [to_text(ex) for ex in train]
    y_train = [str(ex["label"]) for ex in train]  # "0" = neg, "1" = pos
    X_test  = [to_text(ex) for ex in test]
    y_test  = [str(ex["label"]) for ex in test]

    labels = ["0", "1"]
    label_names = {"0": "negative", "1": "positive"}
    task_description = (
        "You are a sentiment classifier. "
        "Given a product review, classify it as positive (1) or negative (0)."
    )

    return X_train, y_train, X_test, y_test, labels, label_names, task_description


# Human-readable label for each of the 20 newsgroups categories. Using readable
# names (instead of the raw "comp.sys.ibm.pc.hardware" strings) makes the LLM
# prompt natural and parsing robust, while NB/LR are label-string agnostic.
NG20_READABLE = {
    "alt.atheism":              "atheism",
    "comp.graphics":            "computer graphics",
    "comp.os.ms-windows.misc":  "Microsoft Windows OS",
    "comp.sys.ibm.pc.hardware": "PC hardware",
    "comp.sys.mac.hardware":    "Mac hardware",
    "comp.windows.x":           "X Window System",
    "misc.forsale":             "items for sale",
    "rec.autos":                "automobiles",
    "rec.motorcycles":          "motorcycles",
    "rec.sport.baseball":       "baseball",
    "rec.sport.hockey":         "hockey",
    "sci.crypt":                "cryptography",
    "sci.electronics":          "electronics",
    "sci.med":                  "medicine",
    "sci.space":                "outer space",
    "soc.religion.christian":   "Christianity",
    "talk.politics.guns":       "gun politics",
    "talk.politics.mideast":    "Middle East politics",
    "talk.politics.misc":       "general politics",
    "talk.religion.misc":       "general religion",
}


def load_20newsgroups(categories=None, seed=42):
    """
    20 Newsgroups: full 20-class topic classification (11,314 train / 7,532 test).

    Uses ALL 20 categories by default (the dataset's canonical setting), with
    headers/footers/quotes removed. Labels are mapped to human-readable names so
    the LLM prompt is natural; NB/LR are unaffected by the label strings.
    """
    from sklearn.datasets import fetch_20newsgroups

    # None => all 20 categories (fetch_20newsgroups default)
    train_data = fetch_20newsgroups(subset="train", categories=categories,
                                    remove=("headers", "footers", "quotes"),
                                    shuffle=True, random_state=seed)
    test_data  = fetch_20newsgroups(subset="test",  categories=categories,
                                    remove=("headers", "footers", "quotes"),
                                    shuffle=True, random_state=seed)

    cat_names = list(train_data.target_names)  # 20 raw newsgroup names, fixed order
    readable  = [NG20_READABLE.get(c, c) for c in cat_names]

    labels = readable
    label_names = {r: r for r in readable}
    task_description = (
        "You are a text classifier. Classify the following newsgroup post into "
        "exactly one of these 20 topics: " + ", ".join(readable) + ". "
        "Reply with only the topic name exactly as written above, nothing else."
    )

    X_train = list(train_data.data)
    y_train = [readable[t] for t in train_data.target]
    X_test  = list(test_data.data)
    y_test  = [readable[t] for t in test_data.target]

    return X_train, y_train, X_test, y_test, labels, label_names, task_description


def load_ag_news(n_train=10000, n_test=2000, seed=42):
    """
    AG News: 4-class topic classification (World, Sports, Business, Sci/Tech).
    Pass n_train=None / n_test=None for the full split (120k train / 7.6k test).
    """
    # Canonical namespaced id (newer datasets/huggingface_hub reject the bare "ag_news").
    ds = load_dataset("fancyzhx/ag_news")

    train = _take(ds["train"], n_train, seed)
    test  = _take(ds["test"], n_test, seed)

    # AG News label map: 0=World, 1=Sports, 2=Business, 3=Sci/Tech
    label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

    X_train = [ex["text"] for ex in train]
    y_train = [label_map[ex["label"]] for ex in train]
    X_test  = [ex["text"] for ex in test]
    y_test  = [label_map[ex["label"]] for ex in test]

    labels = list(label_map.values())
    label_names = {v: v for v in label_map.values()}
    task_description = (
        "You are a news topic classifier. "
        "Classify the following news article into exactly one of these topics: "
        "World, Sports, Business, Sci/Tech. "
        "Reply with only the topic name, nothing else."
    )

    return X_train, y_train, X_test, y_test, labels, label_names, task_description


def load_finance_sentiment(n_train=10000, n_test=2000, seed=42):
    """
    Twitter Financial News Sentiment: 3-class financial sentiment
    (bearish / bullish / neutral) over finance-news tweets.

    Used as a LOW-CONTAMINATION control for the Amazon zero-shot headline
    (reviewer A3): it is a sentiment task like Amazon, but (a) domain-specific
    and not a canonical text-classification benchmark, and (b) the labels are
    *financial* sentiment (e.g. "reels in expectations" is bearish), which is
    not recoverable from surface emotion words, so memorizing the text does not
    leak the label. Train split = train; test split = validation (no public
    test split). Honors n_train/n_test like the other loaders (None => full).
    """
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")

    train = _take(ds["train"], n_train, seed)
    test  = _take(ds["validation"], n_test, seed)

    # 0 = Bearish (negative), 1 = Bullish (positive), 2 = Neutral.
    label_map = {0: "bearish", 1: "bullish", 2: "neutral"}

    X_train = [ex["text"] for ex in train]
    y_train = [label_map[ex["label"]] for ex in train]
    X_test  = [ex["text"] for ex in test]
    y_test  = [label_map[ex["label"]] for ex in test]

    labels = list(label_map.values())
    label_names = {v: v for v in label_map.values()}
    task_description = (
        "You are a financial-sentiment classifier. Given a finance-related news "
        "tweet, classify its sentiment toward the asset/market as exactly one of: "
        "bearish (negative), bullish (positive), neutral. "
        "Reply with only the label word, nothing else."
    )

    return X_train, y_train, X_test, y_test, labels, label_names, task_description


DATASETS = {
    "amazon_sentiment": load_amazon_sentiment,
    "20newsgroups": load_20newsgroups,
    "ag_news": load_ag_news,
    "finance_sentiment": load_finance_sentiment,
}
