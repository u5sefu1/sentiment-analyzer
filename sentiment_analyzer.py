"""
Sentiment Analyzer — TF-IDF + Logistic Regression
Classifies text as positive, negative, or neutral.
"""

import argparse
import pickle
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

TEXTS = [
    # positive
    ("This product is absolutely amazing, I love it!", "positive"),
    ("Great quality, fast shipping, very happy with my purchase!", "positive"),
    ("Exceeded my expectations. Highly recommend to everyone.", "positive"),
    ("The best experience I've ever had. Will buy again.", "positive"),
    ("Fantastic service and wonderful staff. Five stars!", "positive"),
    ("I'm so happy with this! Works perfectly.", "positive"),
    ("Outstanding performance and beautiful design.", "positive"),
    ("Incredible value for the price. Really impressed.", "positive"),
    ("Superb quality, arrived on time. Very satisfied.", "positive"),
    ("Brilliant product, does exactly what it promises.", "positive"),
    ("Lovely item, packaged carefully. Delighted!", "positive"),
    ("Excellent customer support resolved my issue instantly.", "positive"),
    ("The food was delicious and the service was impeccable.", "positive"),
    ("This movie was breathtaking and emotionally powerful.", "positive"),
    ("Best book I've read this year. Couldn't put it down.", "positive"),
    ("Wow, just wow! Totally exceeded all my expectations.", "positive"),
    ("I'm genuinely impressed by the craftsmanship and attention to detail.", "positive"),
    ("Absolutely love it! Will definitely order again.", "positive"),
    ("Top-notch quality at a very reasonable price.", "positive"),
    ("The team was incredibly helpful and resolved everything quickly.", "positive"),
    ("Beautiful design and very intuitive to use.", "positive"),
    ("This is exactly what I needed. Perfectly made.", "positive"),
    ("Shipped within 24 hours and arrived in perfect condition.", "positive"),
    ("The performance is outstanding. Highly recommended!", "positive"),
    ("Just perfect. No complaints whatsoever.", "positive"),
    ("Very well made and sturdy. Exactly as advertised.", "positive"),
    ("Blown away by the quality. Will recommend to friends.", "positive"),
    ("Couldn't be happier with my purchase. Five stars!", "positive"),
    ("Exceptional product. Better than I expected.", "positive"),
    ("Amazing experience from ordering to delivery. Love it!", "positive"),
    # negative
    ("Terrible quality, broke after two days. Waste of money.", "negative"),
    ("Worst purchase ever. Completely disappointed.", "negative"),
    ("Awful customer service. Nobody helped me.", "negative"),
    ("This is garbage. Do not buy.", "negative"),
    ("Very poor build quality. Returned immediately.", "negative"),
    ("Horrible experience from start to finish. Avoid!", "negative"),
    ("Absolutely useless product. Total scam.", "negative"),
    ("Broken on arrival. Support ignored my emails.", "negative"),
    ("Disgusting smell, impossible to use. Requesting refund.", "negative"),
    ("Nothing works as advertised. Very frustrating.", "negative"),
    ("Cheap, flimsy, disappointing. Not as described.", "negative"),
    ("Terrible movie, boring and predictable.", "negative"),
    ("The food was cold and the staff was rude.", "negative"),
    ("Crashed my computer and lost all my data. Terrible.", "negative"),
    ("Complete waste of time and money. Stay away.", "negative"),
    ("Appalling quality. Fell apart on first use.", "negative"),
    ("I regret buying this. Completely worthless.", "negative"),
    ("The worst product I've ever owned. Pure garbage.", "negative"),
    ("Absolutely dreadful. Nothing works as described.", "negative"),
    ("Customer service was non-existent. No help at all.", "negative"),
    ("Looks nothing like the photos. Cheap imitation.", "negative"),
    ("Sent the wrong item and refused to refund. Scam!", "negative"),
    ("Horrible smell, horrible quality. Tossed it straight away.", "negative"),
    ("Do not waste your money. Utter disappointment.", "negative"),
    ("Defective product and zero support. One star is too many.", "negative"),
    ("Fell apart immediately. Complete junk.", "negative"),
    ("Misleading description, poor quality. Very unhappy.", "negative"),
    ("This broke within an hour. Absolutely outrageous.", "negative"),
    ("Rude staff, terrible food, never coming back.", "negative"),
    ("Total rip-off. I want my money back.", "negative"),
    # neutral
    ("The item arrived in the expected timeframe.", "neutral"),
    ("Product works as described in the listing.", "neutral"),
    ("Standard quality, nothing special about it.", "neutral"),
    ("Delivery was on time. Package was intact.", "neutral"),
    ("It does what it says. Neither good nor bad.", "neutral"),
    ("Average product, meets basic requirements.", "neutral"),
    ("Acceptable for the price. Not outstanding.", "neutral"),
    ("The instructions were clear and setup was straightforward.", "neutral"),
    ("Ordinary experience. Got what I paid for.", "neutral"),
    ("The software runs without issues on my machine.", "neutral"),
    ("Typical product in this category. Nothing surprising.", "neutral"),
    ("Received the item. It matches the description.", "neutral"),
    ("The service was adequate, nothing exceptional.", "neutral"),
    ("Film had its moments but was fairly predictable.", "neutral"),
    ("The restaurant was okay. Food was edible.", "neutral"),
    ("Fairly standard item, does the basic job.", "neutral"),
    ("Packaging was simple but the item was undamaged.", "neutral"),
    ("Works fine. No issues so far.", "neutral"),
    ("It's an average product. Does what it should.", "neutral"),
    ("Nothing to rave about but nothing to complain about either.", "neutral"),
    ("Functional. Serves its purpose without anything extra.", "neutral"),
    ("The product arrived on schedule and was as expected.", "neutral"),
    ("It's okay. I've seen better, I've seen worse.", "neutral"),
    ("Features are basic but sufficient for everyday use.", "neutral"),
    ("Delivered as promised. Meets the stated specifications.", "neutral"),
    ("The quality is consistent with what I paid.", "neutral"),
    ("Neutral experience overall. No surprises.", "neutral"),
    ("Mediocre but functional. It does the job.", "neutral"),
    ("Not remarkable in any way but perfectly usable.", "neutral"),
    ("Standard shipping and standard product. Fine.", "neutral"),
]

LABELS = {"positive": 0, "negative": 1, "neutral": 2}
LABEL_NAMES = ["positive", "negative", "neutral"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def build_dataset():
    texts, labels = zip(*TEXTS)
    return list(texts), [LABELS[l] for l in labels]


def train(save_path="model.pkl"):
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline

    X, y = build_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    model = LogisticRegression(max_iter=2000, C=3.0, random_state=42)

    pipeline = Pipeline([("tfidf", vectorizer), ("clf", model)])

    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
    print(f"\nCross-val Accuracy (5-fold): {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test  Accuracy: {acc:.2%}\n")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    _plot_confusion_matrix(y_test, y_pred)

    with open(save_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to '{save_path}'")


def _plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Confusion matrix saved to 'confusion_matrix.png'")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_model(path="model.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at '{path}'. Run: python sentiment_analyzer.py train")
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(texts: list[str], model_path="model.pkl") -> list[dict]:
    pipeline = load_model(model_path)
    probs = pipeline.predict_proba(texts)
    results = []
    for text, prob in zip(texts, probs):
        idx = int(np.argmax(prob))
        results.append({
            "text": text,
            "sentiment": LABEL_NAMES[idx],
            "confidence": float(prob[idx]),
            "scores": dict(zip(LABEL_NAMES, prob.tolist())),
        })
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cli():
    parser = argparse.ArgumentParser(description="Text Sentiment Analyzer")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("train", help="Train and save the model")

    p_pred = sub.add_parser("predict", help="Predict sentiment for given text(s)")
    p_pred.add_argument("texts", nargs="+", help="Text(s) to classify")
    p_pred.add_argument("--model", default="model.pkl")

    p_demo = sub.add_parser("demo", help="Run predictions on built-in demo texts")
    p_demo.add_argument("--model", default="model.pkl")

    args = parser.parse_args()

    if args.cmd == "train":
        train()
    elif args.cmd == "predict":
        for r in predict(args.texts, args.model):
            print(f"\nText      : {r['text']}")
            print(f"Sentiment : {r['sentiment'].upper()} ({r['confidence']:.1%})")
            print(f"Scores    : {', '.join(f'{k}={v:.2f}' for k, v in r['scores'].items())}")
    elif args.cmd == "demo":
        demos = [
            "I absolutely love this! Best thing ever.",
            "This is a disaster. Do not buy.",
            "Arrived on time. Works as expected.",
            "Completely blown away by the quality!",
            "Meh, it's okay I guess.",
        ]
        for r in predict(demos, args.model):
            bar = "█" * int(r["confidence"] * 20)
            print(f"[{r['sentiment']:8s}] {bar:<20s} {r['confidence']:.0%}  — {r['text']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    cli()
