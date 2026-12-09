"""
Offline SNPBERT feature extractor for the 3MT SNP modality.

SNPBERT = DNABERT (custom fork) + an LSTM head ("SentimentNet").  For every
subject it encodes 10 AD-risk genes (ABCA7, APOE, BIN1, CLU, CR1, PICALM,
MS4A6A, CD33, MS4A4E, CD2AP), takes the last LSTM cell output (120-D) per gene
and concatenates them in that fixed order → a 1200-D feature vector per subject.

These vectors are what 3MT's `FeatureVectorEmbedding` consumes.  We extract them
*offline* because the DNABERT fork ships an ancient `transformers` (with
`diploidTokenizer`) that cannot coexist with BioMedCLIP's modern transformers in
one process.

------------------------------------------------------------------------------
HOW TO RUN  (must use the DNABERT fork's `transformers`, NOT the adclip env's):

    # the fork needs a couple of legacy deps
    pip install boto3 sentencepiece sacremoses          # if missing

    PYTHONPATH=/nasdata4/0_kkh/8_gene/1_DNA_BERT/DNABERT/src \
    python 3MT/snp/extract_snp_features.py \
        --out 3MT/snp/snp_features.npz

Output: an .npz with
    keys   = subject ids   (both the raw id e.g. '101_018_S_0682' and the
                            stripped ADNI PTID e.g. '018_S_0682')
    values = float32 (1200,) feature vector
plus a parallel '<subject>__label' int entry (0 = NC, 1 = AD).
------------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch
import torch.nn as nn


# Fixed gene order — must match the order SNPBERT's downstream classifier was
# trained with (see the AD&NC classification notebook).
GENE_ORDER = ["ABCA7", "APOE", "BIN1", "CLU", "CR1", "PICALM",
              "MS4A6A", "CD33", "MS4A4E", "CD2AP"]

# Defaults point at the original KKH assets on /nasdata4.
DEF_BERT_CKPT = ("/nasdata4/0_kkh/8_gene/6_final/0_code/0_final_DNA_BERT/DNABERT/"
                 "examples/ADNI_623_gene_SNP_windowsize_0k_after_4-mer/checkpoint-230000")
DEF_BERT_CONFIG = ("/nasdata4/0_kkh/8_gene/1_DNA_BERT/DNABERT/src/transformers/"
                   "diploid-config/bert-config-4/config.json")
DEF_LSTM_CKPT = ("/nasdata4/0_kkh/8_gene/6_final/0_code/1_LSTM_representation/"
                 "1_final_lstm_result/windowsize_0k_after_4-mer/"
                 "windowsize_0k_after_4-mer_checkpoint-230000_state_dict_loss_mean_4.pt")
DEF_SNP_CSV = ("/nasdata4/0_kkh/8_gene/6_final/1_dataset/0_all/"
               "ADNI_623_gene_SNP_windowsize_0k_add_subname_after.csv")


def seq2kmer(seq: str, k: int = 4) -> str:
    """Convert a raw sequence into space-separated k-mers (as in SNPBERT)."""
    return " ".join(seq[x:x + k] for x in range(len(seq) + 1 - k))


class SentimentNet(nn.Module):
    """LSTM head from the SNPBERT AD/NC notebook (forward reproduced exactly)."""

    def __init__(self, vocab_size, output_size, embedding_dim, hidden_dim,
                 n_layers, bert=None, tokenizer=None, device="cpu", drop_prob=0.5):
        super().__init__()
        self.output_size = output_size
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        # self.embedding is vestigial in the original (unused in forward) but kept
        # so the pretrained state_dict loads with matching keys.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, n_layers,
                            dropout=drop_prob, batch_first=True)
        self.dropout = nn.Dropout(drop_prob)
        self.fc = nn.Linear(hidden_dim, output_size)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.LogSoftmax(dim=0)
        # runtime refs
        self._bert = bert
        self._tok = tokenizer
        self._device = device

    def forward(self, text: str, hidden):
        ids = self._tok.encode_plus(text, add_special_tokens=True, max_length=512)["input_ids"]
        ids = torch.tensor(ids, dtype=torch.long, device=self._device).unsqueeze(0)
        bert_out = self._bert(ids)
        embeds = bert_out[0][0].unsqueeze(0)               # (1, seq, 120)
        lstm_out, hidden = self.lstm(embeds, hidden)
        lstm_out = lstm_out.contiguous().view(-1, self.hidden_dim)
        return lstm_out[-1, :], hidden                     # (120,), hidden

    def init_hidden(self, batch_size=1):
        w = next(self.parameters()).data
        return (w.new(self.n_layers, batch_size, self.hidden_dim).zero_().to(self._device),
                w.new(self.n_layers, batch_size, self.hidden_dim).zero_().to(self._device))


def strip_ptid(raw: str) -> str:
    """'101_018_S_0682' → '018_S_0682' (drop the leading numeric run + underscore)."""
    return re.sub(r"^\d+_", "", raw, count=1)


def main():
    ap = argparse.ArgumentParser(description="Extract 1200-D SNPBERT features per subject")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "snp_features.npz"))
    ap.add_argument("--snp-csv", default=DEF_SNP_CSV)
    ap.add_argument("--bert-ckpt", default=DEF_BERT_CKPT)
    ap.add_argument("--bert-config", default=DEF_BERT_CONFIG)
    ap.add_argument("--lstm-ckpt", default=DEF_LSTM_CKPT)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # These imports REQUIRE the DNABERT fork on PYTHONPATH.
    from transformers import BertModel, BertConfig, diploidTokenizer

    print("Loading DNABERT (diploid) ...")
    config = BertConfig.from_pretrained(args.bert_config)
    tokenizer = diploidTokenizer.from_pretrained("dna4")
    bert = BertModel.from_pretrained(
        args.bert_ckpt, from_tf=bool(".ckpt" in args.bert_ckpt), config=config
    ).to(device).eval()

    print("Loading SNPBERT LSTM head ...")
    lstm = SentimentNet(
        vocab_size=100005, output_size=10, embedding_dim=120, hidden_dim=120,
        n_layers=1, bert=bert, tokenizer=tokenizer, device=device,
    ).to(device)
    lstm.load_state_dict(torch.load(args.lstm_ckpt, map_location=device))
    lstm.eval()

    # ── Read raw SNP CSV → {subject: {gene: (kmer, label)}} ──────────────────
    print(f"Reading {args.snp_csv} ...")
    subjects: dict = {}
    with open(args.snp_csv, "r") as f:
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 4:
                continue
            subj, gene, disease, seq = parts[0], parts[1], parts[2], parts[3]
            subjects.setdefault(subj, {})[gene] = (seq2kmer(seq, 4), disease)

    print(f"  {len(subjects)} subjects, {len(GENE_ORDER)} genes each")

    # ── Extract per-subject 1200-D feature ───────────────────────────────────
    out: dict = {}
    h = lstm.init_hidden(1)
    n_ok = 0
    with torch.no_grad():
        for subj, genes in subjects.items():
            if any(g not in genes for g in GENE_ORDER):
                missing = [g for g in GENE_ORDER if g not in genes]
                print(f"  ! {subj}: missing genes {missing} — skipped")
                continue
            feats = []
            for g in GENE_ORDER:
                kmer, _ = genes[g]
                out_g, _ = lstm(kmer, h)
                feats.append(out_g.detach().cpu())
            vec = torch.cat(feats, dim=0).numpy().astype(np.float32)   # (1200,)

            # label from first gene's disease code (1=NC→0, 2=AD→1)
            disease = genes[GENE_ORDER[0]][1]
            label = 0 if str(disease).strip() == "1" else 1

            for key in {subj, strip_ptid(subj)}:
                out[key] = vec
                out[f"{key}__label"] = np.int64(label)
            n_ok += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"\nSaved {n_ok} subjects → {args.out}")
    print(f"  feature dim = {len(GENE_ORDER) * 120} (= {len(GENE_ORDER)} genes x 120)")


if __name__ == "__main__":
    main()
