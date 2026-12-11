# ramp/data/collate.py
# -*- coding: utf-8 -*-

from typing import List, Dict, Any, Tuple
import torch


def build_collate_fn(
    tokenizer,
    max_gene_len: int,
    t1_img_size: Tuple[int, int, int],
    pet_img_size: Tuple[int, int, int],
    num_genes: int = 1,
):
    """
    What collate does:
      1) stack t1/pet tensors (per-modality dummy 0 if absent)
      2) tokenize snp_sequences (List[str] per sample) individually per gene
         -> snp_input_ids:   (B, G, L)
         -> snp_attention_mask: (B, G, L)
    """

    def _dummy_img(batch_size: int, chans: int, img_size: Tuple[int, int, int]):
        # (B, C, H, W, D)
        return torch.zeros((batch_size, chans, img_size[0], img_size[1], img_size[2]), dtype=torch.float32)

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        out: Dict[str, Any] = {}

        out["label"] = torch.tensor([int(b["label"]) for b in batch], dtype=torch.long)
        out["ptid"]  = [b.get("ptid", "") for b in batch]   # subject id (str list, for visualization)

        out["missing_t1"] = torch.tensor([bool(b.get("missing_t1", False)) for b in batch], dtype=torch.bool)
        out["missing_pet"] = torch.tensor([bool(b.get("missing_pet", False)) for b in batch], dtype=torch.bool)
        out["missing_snp"] = torch.tensor([bool(b.get("missing_snp", False)) for b in batch], dtype=torch.bool)

        # ---------- T1 ----------
        t1_list = []
        for b in batch:
            x = b.get("t1", None)
            if (x is None) or b.get("missing_t1", False):
                t1_list.append(None)
            else:
                t1_list.append(x)

        ref = next((x for x in t1_list if x is not None), None)
        if ref is None:
            out["t1"] = _dummy_img(B, 1, t1_img_size)
        else:
            stacked = []
            for x, m in zip(t1_list, out["missing_t1"].tolist()):
                stacked.append(torch.zeros_like(ref) if (x is None or m) else x)
            out["t1"] = torch.stack(stacked, dim=0)

        # ---------- PET ----------
        pet_list = []
        for b in batch:
            x = b.get("pet", None)
            pet_list.append(None if (x is None or b.get("missing_pet", False)) else x)

        ref_pet = next((x for x in pet_list if x is not None), None)
        if ref_pet is None:
            out["pet"] = _dummy_img(B, 1, pet_img_size)
        else:
            stacked = []
            for x, m in zip(pet_list, out["missing_pet"].tolist()):
                stacked.append(torch.zeros_like(ref_pet) if (x is None or m) else x)
            out["pet"] = torch.stack(stacked, dim=0)

        # ---------- SNP per-gene tokenization -> (B, G, L) ----------
        # collect each sample's list of gene sequences
        snp_seqs_batch: List[List[str]] = [b.get("snp_sequences", []) for b in batch]
        G = max((len(seqs) for seqs in snp_seqs_batch), default=0)

        if G == 0:
            # entire batch has SNP missing -> dummy (B, num_genes, max_gene_len)
            # num_genes must match to avoid a shape error in the encoder's concat_proj(hidden*num_genes, out_dim)
            out["snp_input_ids"] = torch.zeros(B, num_genes, max_gene_len, dtype=torch.long)
            out["snp_attention_mask"] = torch.zeros(B, num_genes, max_gene_len, dtype=torch.long)
        else:
            # target_G: fixed to num_genes (safe even if G != num_genes due to data mismatch)
            #   G > num_genes -> truncate trailing genes
            #   G < num_genes -> pad with empty strings
            target_G = num_genes if num_genes > 0 else G
            padded = [seqs[:target_G] + [""] * max(0, target_G - len(seqs)) for seqs in snp_seqs_batch]

            # gather B sequences per gene position and tokenize at once -> target_G calls
            # padded[b][g]: the g-th gene sequence of the b-th sample
            all_input_ids: List[torch.Tensor] = []
            all_attn_mask: List[torch.Tensor] = []
            for g in range(target_G):
                gene_texts = [padded[b][g] for b in range(B)]  # List[B strings]
                tok = tokenizer(
                    gene_texts,
                    padding="max_length",
                    truncation=True,
                    max_length=max_gene_len,
                    return_tensors="pt",
                )
                all_input_ids.append(tok["input_ids"])    # (B, L)
                all_attn_mask.append(tok["attention_mask"])  # (B, L)

            # stack -> (B, target_G, L)
            out["snp_input_ids"] = torch.stack(all_input_ids, dim=1)
            out["snp_attention_mask"] = torch.stack(all_attn_mask, dim=1)

        return out

    return collate
