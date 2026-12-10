"""
AraSeg 2026 -- Paragraph-Aware (PA), Closed Track
Char+Word BiLSTM-CRF, trained entirely from scratch on the AraSeg corpus
(no pretrained embeddings / no pretrained LM -> closed-track compliant).

v2: chunks long documents into bounded-length pieces before batching, then
stitches chunk-level predictions back into full-document predictions before
scoring/writing submissions. This avoids OOM on documents that run to
thousands of tokens (some AraSeg docs are full book chapters).

Requires: pip install torch pytorch-crf datasets

Usage:
    python bilstm_crf.py --blind_token <YOUR_BLIND_TEST_HF_TOKEN> \
                          --epochs 40 --use_dev_in_train --max_len 300 --batch_size 4
"""

import argparse
import os
import random
import zipfile
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchcrf import CRF
from datasets import load_dataset

PUBLIC_DS = "MBZUAI/AraSeg-2026-Shared-Task-PA"
BLIND_DS = "MBZUAI/AraSeg-2026-Shared-Task-PA-Blind"

PAD, UNK = "<pad>", "<unk>"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=13):
    random.seed(seed)
    torch.manual_seed(seed)


# ------------------------- chunking -------------------------

def make_chunks(doc, max_len, has_labels=True):
    """Split one document into non-overlapping chunks of <= max_len tokens.
    Returns a list of dicts, each a self-contained training/inference item,
    tagged with doc_id/chunk_idx/n_chunks so full documents can be
    reconstructed later."""
    tokens = doc["tokens"]
    labels = doc["labels"] if has_labels else [0] * len(tokens)
    n = len(tokens)
    n_chunks = max(1, (n + max_len - 1) // max_len)
    items = []
    for ci in range(n_chunks):
        start, end = ci * max_len, min((ci + 1) * max_len, n)
        items.append({
            "doc_id": doc["doc_id"],
            "chunk_idx": ci,
            "n_chunks": n_chunks,
            "tokens": tokens[start:end],
            "labels": labels[start:end],
        })
    return items


def flatten_docs(docs, max_len, has_labels=True):
    flat = []
    for doc in docs:
        flat.extend(make_chunks(doc, max_len, has_labels=has_labels))
    return flat


def stitch(items, chunk_preds):
    """Reconstruct full-document prediction lists from per-chunk predictions.
    items and chunk_preds must be the same length and in matching order."""
    by_doc = defaultdict(dict)
    for item, pred in zip(items, chunk_preds):
        by_doc[item["doc_id"]][item["chunk_idx"]] = pred
    doc_ids = []
    full_preds = []
    seen = set()
    for item in items:
        did = item["doc_id"]
        if did in seen:
            continue
        seen.add(did)
        doc_ids.append(did)
        chunks = by_doc[did]
        full = []
        for ci in range(len(chunks)):
            full.extend(chunks[ci])
        full_preds.append(full)
    return doc_ids, full_preds


# ------------------------- vocab -------------------------

class Vocab:
    def __init__(self, tokens, min_freq=1):
        from collections import Counter
        c = Counter(tokens)
        self.itos = [PAD, UNK] + [w for w, f in c.items() if f >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, w):
        return self.stoi.get(w, self.stoi[UNK])


def build_vocabs(train_docs):
    all_tokens, all_chars = [], []
    for ex in train_docs:
        all_tokens.extend(ex["tokens"])
        for t in ex["tokens"]:
            all_chars.extend(list(t))
    word_vocab = Vocab(all_tokens, min_freq=1)
    char_vocab = Vocab(all_chars, min_freq=1)
    return word_vocab, char_vocab


# ------------------------- dataset -------------------------

class SegDataset(Dataset):
    """Operates on already-chunked items (see make_chunks/flatten_docs)."""

    def __init__(self, items, word_vocab, char_vocab, max_word_len=12):
        self.items = items
        self.wv, self.cv = word_vocab, char_vocab
        self.max_word_len = max_word_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        tokens = item["tokens"]
        word_ids = [self.wv.encode(t) for t in tokens]
        char_ids = []
        for t in tokens:
            cids = [self.cv.encode(c) for c in t[: self.max_word_len]]
            cids += [self.cv.stoi[PAD]] * (self.max_word_len - len(cids))
            char_ids.append(cids)
        return {
            "doc_id": item["doc_id"],
            "chunk_idx": item["chunk_idx"],
            "word_ids": torch.tensor(word_ids, dtype=torch.long),
            "char_ids": torch.tensor(char_ids, dtype=torch.long),
            "labels": torch.tensor(item["labels"], dtype=torch.long),
        }


def collate(batch, pad_word_id, pad_char_row):
    lengths = [len(b["word_ids"]) for b in batch]
    max_len = max(lengths)
    B = len(batch)
    max_word_len = batch[0]["char_ids"].shape[1]

    word_ids = torch.full((B, max_len), pad_word_id, dtype=torch.long)
    char_ids = torch.zeros((B, max_len, max_word_len), dtype=torch.long)
    labels = torch.zeros((B, max_len), dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, b in enumerate(batch):
        L = lengths[i]
        word_ids[i, :L] = b["word_ids"]
        char_ids[i, :L] = b["char_ids"]
        labels[i, :L] = b["labels"]
        mask[i, :L] = 1

    return {
        "doc_ids": [b["doc_id"] for b in batch],
        "chunk_idxs": [b["chunk_idx"] for b in batch],
        "word_ids": word_ids,
        "char_ids": char_ids,
        "labels": labels,
        "mask": mask,
        "lengths": lengths,
    }


# ------------------------- model -------------------------

class CharWordEncoder(nn.Module):
    def __init__(self, n_words, n_chars, word_dim=100, char_dim=30, char_hidden=50):
        super().__init__()
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.char_lstm = nn.LSTM(char_dim, char_hidden, batch_first=True, bidirectional=True)
        self.out_dim = word_dim + 2 * char_hidden

    def forward(self, word_ids, char_ids):
        B, T, W = char_ids.shape
        we = self.word_emb(word_ids)  # B,T,word_dim
        ce = self.char_emb(char_ids.view(B * T, W))  # (B*T),W,char_dim
        _, (h, _) = self.char_lstm(ce)  # 2,(B*T),char_hidden
        ch = torch.cat([h[0], h[1]], dim=-1).view(B, T, -1)  # B,T,2*char_hidden
        return torch.cat([we, ch], dim=-1)


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, hidden=128, num_layers=2, dropout=0.4):
        super().__init__()
        self.encoder = CharWordEncoder(n_words, n_chars)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(self.encoder.out_dim, hidden, num_layers=num_layers,
                             batch_first=True, bidirectional=True, dropout=dropout)
        self.classifier = nn.Linear(2 * hidden, 2)
        self.crf = CRF(2, batch_first=True)

    def _emissions(self, word_ids, char_ids):
        x = self.encoder(word_ids, char_ids)
        x = self.dropout(x)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        return self.classifier(x)

    def loss(self, word_ids, char_ids, labels, mask):
        emissions = self._emissions(word_ids, char_ids)
        return -self.crf(emissions, labels, mask=mask, reduction="mean")

    def decode(self, word_ids, char_ids, mask):
        emissions = self._emissions(word_ids, char_ids)
        return self.crf.decode(emissions, mask=mask)


# ------------------------- metric (matches eval.py, on full documents) -------------------------

def boundary_prf(gold_lists, pred_lists):
    precisions, recalls, f1s = [], [], []
    for gold, pred in zip(gold_lists, pred_lists):
        tp = sum(1 for g, p in zip(gold, pred) if g == 1 and p == 1)
        n_pred = sum(pred)
        n_gold = sum(gold)
        prec = tp / n_pred if n_pred else (1.0 if n_gold == 0 else 0.0)
        rec = tp / n_gold if n_gold else (1.0 if n_pred == 0 else 0.0)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    n = len(f1s)
    return 100 * sum(precisions) / n, 100 * sum(recalls) / n, 100 * sum(f1s) / n


@torch.no_grad()
def run_inference(model, loader):
    """Returns (items_in_order, chunk_preds_in_order) for stitching."""
    model.eval()
    items, preds = [], []
    for batch in loader:
        word_ids = batch["word_ids"].to(DEVICE)
        char_ids = batch["char_ids"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)
        decoded = model.decode(word_ids, char_ids, mask)
        for i, L in enumerate(batch["lengths"]):
            items.append({"doc_id": batch["doc_ids"][i], "chunk_idx": batch["chunk_idxs"][i]})
            preds.append(decoded[i])
    return items, preds


def evaluate_full_docs(model, loader, gold_docs_by_id):
    items, chunk_preds = run_inference(model, loader)
    doc_ids, full_preds = stitch(items, chunk_preds)
    gold = [gold_docs_by_id[d] for d in doc_ids]
    return boundary_prf(gold, full_preds), doc_ids, full_preds


def apply_force_last(pred_lists):
    out = []
    for p in pred_lists:
        p = list(p)
        if p:
            p[-1] = 1
        out.append(p)
    return out


def write_submission(doc_ids, pred_lists, out_dir="."):
    csv_path = os.path.join(out_dir, "prediction")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Document ID,Prediction\n")
        for did, pred in zip(doc_ids, pred_lists):
            f.write(f"{did},{''.join(str(x) for x in pred)}\n")
    zip_path = os.path.join(out_dir, "prediction.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="prediction")
    print(f"Wrote {csv_path} and {zip_path}")


# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_token_public", default=None)
    ap.add_argument("--blind_token", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=300,
                     help="max tokens per chunk -- lower this if you still OOM")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--use_dev_in_train", action="store_true")
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()
    set_seed()

    print(f"Device: {DEVICE}")
    public = load_dataset(PUBLIC_DS, token=args.hf_token_public)
    train_docs = list(public["train"])
    dev_docs = list(public["dev"])
    print(f"train docs: {len(train_docs)}  dev docs: {len(dev_docs)}")

    doc_lens = [len(ex["tokens"]) for ex in train_docs + dev_docs]
    print(f"token length -- min {min(doc_lens)}, max {max(doc_lens)}, "
          f"avg {sum(doc_lens)/len(doc_lens):.0f} (chunking at max_len={args.max_len})")

    word_vocab, char_vocab = build_vocabs(train_docs)
    print(f"word vocab: {len(word_vocab)}  char vocab: {len(char_vocab)}")

    train_items = flatten_docs(train_docs, args.max_len, has_labels=True)
    dev_items = flatten_docs(dev_docs, args.max_len, has_labels=True)
    dev_gold_by_id = {ex["doc_id"]: ex["labels"] for ex in dev_docs}
    print(f"train chunks: {len(train_items)}  dev chunks: {len(dev_items)}")

    train_ds = SegDataset(train_items, word_vocab, char_vocab)
    dev_ds = SegDataset(dev_items, word_vocab, char_vocab)

    def _collate(b):
        return collate(b, word_vocab.stoi[PAD], char_vocab.stoi[PAD])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    model = BiLSTMCRF(len(word_vocab), len(char_vocab)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_f1, best_state, bad_epochs = -1, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            word_ids = batch["word_ids"].to(DEVICE)
            char_ids = batch["char_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            opt.zero_grad()
            loss = model.loss(word_ids, char_ids, labels, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += loss.item()

        (p, r, f1), _, _ = evaluate_full_docs(model, dev_loader, dev_gold_by_id)
        print(f"epoch {epoch:3d}  loss={total_loss/len(train_loader):.4f}  "
              f"dev P={p:.2f} R={r:.2f} F1={f1:.2f}")

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    print(f"Best dev F1: {best_f1:.2f}")

    (p, r, f1), doc_ids, full_preds = evaluate_full_docs(model, dev_loader, dev_gold_by_id)
    gold = [dev_gold_by_id[d] for d in doc_ids]
    forced = apply_force_last(full_preds)
    p2, r2, f1_2 = boundary_prf(gold, forced)
    print(f"[dev, +force-last]  P={p2:.2f} R={r2:.2f} F1={f1_2:.2f}")
    force_helps = f1_2 > f1

    if args.use_dev_in_train:
        print("Short fine-tune pass on dev (small LR, a few epochs) before final predictions.")
        ft_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
        ft_opt = torch.optim.Adam(model.parameters(), lr=args.lr * 0.1)
        model.train()
        for _ in range(3):
            for batch in ft_loader:
                word_ids = batch["word_ids"].to(DEVICE)
                char_ids = batch["char_ids"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)
                mask = batch["mask"].to(DEVICE)
                ft_opt.zero_grad()
                loss = model.loss(word_ids, char_ids, labels, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                ft_opt.step()

    print("Loading blind test set...")
    blind = load_dataset(BLIND_DS, token=args.blind_token)
    blind_docs = list(blind["test"] if "test" in blind else list(blind.values())[0])
    blind_items = flatten_docs(blind_docs, args.max_len, has_labels=False)
    blind_ds = SegDataset(blind_items, word_vocab, char_vocab)
    blind_loader = DataLoader(blind_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    items, chunk_preds = run_inference(model, blind_loader)
    doc_ids, full_preds = stitch(items, chunk_preds)

    if force_helps:
        print("Applying force-last-token trick (it helped on dev).")
        full_preds = apply_force_last(full_preds)

    blind_len_by_id = {ex["doc_id"]: len(ex["tokens"]) for ex in blind_docs}
    for did, pred in zip(doc_ids, full_preds):
        assert blind_len_by_id[did] == len(pred), f"length mismatch for {did}"

    write_submission(doc_ids, full_preds, out_dir=args.out_dir)


if __name__ == "__main__":
    main()