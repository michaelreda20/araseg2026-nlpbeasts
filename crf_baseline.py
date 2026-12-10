"""
AraSeg 2026 -- Paragraph-Aware (PA), Closed Track
Fast CRF baseline (sklearn-crfsuite).

Why this first: it trains in under a minute on a laptop CPU, is fully
"closed track" compliant (no external data/embeddings, hand-built features
only), and gets you a valid submission fast. Run this FIRST to lock in a
safe submission, then try bilstm_crf.py if you have time left.

Usage:
    python crf_baseline.py --hf_token_public <token_for_public_dataset_or_none> \
                            --blind_token <YOUR_BLIND_TEST_HF_TOKEN>

If the public MBZUAI/AraSeg-2026-Shared-Task-PA dataset is not gated, you can
omit --hf_token_public.
"""

import argparse
import os
import zipfile
from collections import Counter

import sklearn_crfsuite
from datasets import load_dataset

PUBLIC_DS = "MBZUAI/AraSeg-2026-Shared-Task-PA"
BLIND_DS = "MBZUAI/AraSeg-2026-Shared-Task-PA-Blind"

ARABIC_PUNCT_STRONG = {".", "؟", "!", "...", "…"}
ARABIC_PUNCT_WEAK = {",", "،", ";", "؛", ":"}
BRACKETS_OPEN = {"(", "[", "{", "«", '"'}
BRACKETS_CLOSE = {")", "]", "}", "»", '"'}


# ------------------------- feature engineering -------------------------

def shape(token):
    if token == "\n":
        return "NEWLINE"
    if token.isdigit():
        return "DIGIT"
    if all(c in ARABIC_PUNCT_STRONG or c in ARABIC_PUNCT_WEAK or
           c in BRACKETS_OPEN or c in BRACKETS_CLOSE or not c.isalnum()
           for c in token):
        return "PUNCT"
    return "WORD"


def dist_to_prev_newline(tokens, i):
    d = 0
    for j in range(i, -1, -1):
        if tokens[j] == "\n":
            return d
        d += 1
    return d


def dist_to_next_newline(tokens, i):
    d = 0
    for j in range(i, len(tokens)):
        if tokens[j] == "\n":
            return d
        d += 1
    return d


def token_feats(tokens, i):
    tok = tokens[i]
    feats = {
        "bias": 1.0,
        "tok": tok,
        "shape": shape(tok),
        "len": len(tok),
        "is_strong_punct": tok in ARABIC_PUNCT_STRONG,
        "is_weak_punct": tok in ARABIC_PUNCT_WEAK,
        "is_open_bracket": tok in BRACKETS_OPEN,
        "is_close_bracket": tok in BRACKETS_CLOSE,
        "is_newline": tok == "\n",
        "is_digit": tok.isdigit(),
        "is_first": i == 0,
        "is_last": i == len(tokens) - 1,
    }
    # window context (word identity + shape) at -2..+2
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(tokens):
            feats[f"tok[{off}]"] = tokens[j]
            feats[f"shape[{off}]"] = shape(tokens[j])
        else:
            feats[f"tok[{off}]"] = "<EDGE>"
            feats[f"shape[{off}]"] = "<EDGE>"

    # next non-newline token's shape -- helps distinguish "end of sentence
    # right before a new paragraph" vs "mid-paragraph".
    nxt = i + 1
    while nxt < len(tokens) and tokens[nxt] == "\n":
        nxt += 1
    feats["next_nonnl_shape"] = shape(tokens[nxt]) if nxt < len(tokens) else "<END>"

    feats["dist_prev_nl"] = min(dist_to_prev_newline(tokens, i), 10)
    feats["dist_next_nl"] = min(dist_to_next_newline(tokens, i), 10)
    return feats


def doc2features(tokens):
    return [token_feats(tokens, i) for i in range(len(tokens))]


def doc2labels(labels):
    return [str(l) for l in labels]


# ------------------------- metric (matches eval.py) -------------------------

def boundary_prf(gold_labels, pred_labels):
    """Per-document P/R/F1 on the '1' class, then macro-averaged over docs."""
    precisions, recalls, f1s = [], [], []
    for gold, pred in zip(gold_labels, pred_labels):
        tp = sum(1 for g, p in zip(gold, pred) if g == "1" and p == "1")
        n_pred = sum(1 for p in pred if p == "1")
        n_gold = sum(1 for g in gold if g == "1")
        prec = tp / n_pred if n_pred else (1.0 if n_gold == 0 else 0.0)
        rec = tp / n_gold if n_gold else (1.0 if n_pred == 0 else 0.0)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    n = len(f1s)
    return 100 * sum(precisions) / n, 100 * sum(recalls) / n, 100 * sum(f1s) / n


# ------------------------- force-last-token-boundary trick -------------------------

def apply_force_last(pred_labels):
    """Every document must end with a sentence boundary. Cheap, near-free
    precision/recall gain -- verify the assumption on train/dev first
    (this script prints the stat before applying it)."""
    out = []
    for pred in pred_labels:
        pred = list(pred)
        if pred:
            pred[-1] = "1"
        out.append(pred)
    return out


# ------------------------- submission writer -------------------------

def write_submission(doc_ids, pred_labels, out_dir="."):
    csv_path = os.path.join(out_dir, "prediction")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Document ID,Prediction\n")
        for did, pred in zip(doc_ids, pred_labels):
            f.write(f"{did},{''.join(pred)}\n")
    zip_path = os.path.join(out_dir, "prediction.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="prediction")
    print(f"Wrote {csv_path} and {zip_path}")


# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_token_public", default=None,
                     help="HF token for the public train/dev set (often not needed)")
    ap.add_argument("--blind_token", required=True,
                     help="Token from the organizers' email, for the -Blind dataset")
    ap.add_argument("--use_dev_in_train", action="store_true",
                     help="After validating, retrain on train+dev before predicting blind test")
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    print("Loading public train/dev...")
    public = load_dataset(PUBLIC_DS, token=args.hf_token_public)
    train = public["train"]
    dev = public["dev"]

    print(f"train docs: {len(train)}  dev docs: {len(dev)}")

    # sanity-check the "last token is always a boundary" assumption
    last_is_1 = sum(1 for ex in train if ex["labels"][-1] == 1)
    print(f"Fraction of train docs ending in a boundary: {last_is_1}/{len(train)} "
          f"= {last_is_1/len(train):.3f}")

    X_train = [doc2features(ex["tokens"]) for ex in train]
    y_train = [doc2labels(ex["labels"]) for ex in train]
    X_dev = [doc2features(ex["tokens"]) for ex in dev]
    y_dev = [doc2labels(ex["labels"]) for ex in dev]

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.5,
        c2=0.01,
        max_iterations=200,
        all_possible_transitions=True,
    )
    print("Training CRF on train split...")
    crf.fit(X_train, y_train)

    pred_dev = crf.predict(X_dev)
    p, r, f1 = boundary_prf(y_dev, pred_dev)
    print(f"[dev, raw]          P={p:.2f} R={r:.2f} F1={f1:.2f}")

    pred_dev_forced = apply_force_last(pred_dev)
    p2, r2, f1_2 = boundary_prf(y_dev, pred_dev_forced)
    print(f"[dev, +force-last]  P={p2:.2f} R={r2:.2f} F1={f1_2:.2f}")
    force_helps = f1_2 > f1

    # Optionally fold dev into training for the final model (common practice
    # once you've picked hyperparameters/tricks using dev as validation).
    if args.use_dev_in_train:
        print("Retraining on train+dev for the final blind-test model...")
        X_full = X_train + X_dev
        y_full = y_train + y_dev
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=0.1, c2=0.1,
            max_iterations=200, all_possible_transitions=True,
        )
        crf.fit(X_full, y_full)

    print("Loading blind test set (this needs the organizers' token)...")
    blind = load_dataset(BLIND_DS, token=args.blind_token)
    blind_split = blind["test"] if "test" in blind else list(blind.values())[0]

    X_blind = [doc2features(ex["tokens"]) for ex in blind_split]
    doc_ids = [ex["doc_id"] for ex in blind_split]

    pred_blind = crf.predict(X_blind)
    if force_helps:
        print("Applying force-last-token trick (it helped on dev).")
        pred_blind = apply_force_last(pred_blind)

    # length sanity check -- must match token counts exactly
    for did, toks, pred in zip(doc_ids, [ex["tokens"] for ex in blind_split], pred_blind):
        assert len(toks) == len(pred), f"length mismatch for {did}"

    write_submission(doc_ids, pred_blind, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
