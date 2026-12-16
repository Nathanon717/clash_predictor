"""
Targeted follow-up diagnostics for exp04_embeddings_fm_dpp:
  1. Best non-FM combination: comp_evo_inout + sep_tower + attrs
  2. Cardinality-normalized & LayerNorm FM: fm_norm_sep_tower + combined_norm_fm
  3. Fair SGNS direct scoring (masking zero-count tokens + Levy-Goldberg log-prior)
     and sgns_w_out linear probe
  4. Extended MMR/DPP grid + sim_thresh=0.35 substitute-duplicate diagnostics
Merges results cleanly into results.json under "followup".
"""

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(r"C:\stuff\dev\clash_predictor\.worktrees\literature\literature\experiments\exp04_embeddings_fm_dpp")
sys.path.insert(0, str(EXP_DIR))

import run as base

DEVICE = base.DEVICE


class NormalizedFMCardNet(base.FlexibleCardNet):
    """FlexibleCardNet with cardinality-normalized + LayerNorm FM branch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.use_fm:
            self.fm_norm = nn.LayerNorm(self.embed_dim)
            self.sum_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, seen_cards, tower_ids):
        table = self.get_input_table()
        pad_row = torch.zeros(1, self.embed_dim, device=table.device, dtype=table.dtype)
        table_pad = torch.cat([table, pad_row], dim=0)

        valid = (seen_cards != base.vocab_size).to(table.dtype)  # (B, L)
        card_emb = table_pad[seen_cards] * valid.unsqueeze(-1)   # (B, L, d)
        n_cards = valid.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)

        sum_pool = card_emb.sum(dim=1)
        t_local = self.tower_local_map[tower_ids]
        t_emb = self.tower_embed(t_local)

        if self.use_fm:
            n_pairs = (n_cards * (n_cards - 1.0) * 0.5).clamp(min=1.0)
            fm_raw = 0.5 * (sum_pool.pow(2) - card_emb.pow(2).sum(dim=1)) / n_pairs
            # Zero out fm_pool when n_cards < 2
            has_pair = (n_cards >= 2.0).to(table.dtype)
            fm_pool = self.fm_norm(fm_raw) * has_pair
            sum_feat = self.sum_norm(sum_pool / n_cards)
            feat = torch.cat([sum_feat, fm_pool, t_emb], dim=1)
        else:
            feat = torch.cat([sum_pool, t_emb], dim=1)

        h = self.trunk(feat)
        if self.compositional_out:
            w_out = self.out_table.full_table()
            return F.linear(h, w_out, self.out_bias)
        return self.head(h)


def main():
    t0 = time.time()
    print("Loading canonical split ...")
    train_decks, tr_decks, va_decks, test_decks = base.load_canonical_split()
    tr_cards, tr_towers = base.decks_to_arrays(tr_decks)
    va_cards, va_towers = base.decks_to_arrays(va_decks)
    te_cards, te_towers = base.decks_to_arrays(test_decks)

    tr_seen, tr_twr, tr_tgt = base.make_loo_arrays(tr_cards, tr_towers)
    va_seen, va_twr, va_tgt = base.make_loo_arrays(va_cards, va_towers)
    te_seen, te_twr, te_tgt = base.make_loo_arrays(te_cards, te_towers)

    matched_flags = base.build_matched_flags(train_decks, te_cards)
    tr_counts = Counter(c for d in train_decks for c in d["cards"])
    active_evo_pairs = [
        (b, e, name) for (b, e, name) in base.EVO_PAIRS if tr_counts[f"Evo {name}"] > 0 and tr_counts[name] > 0
    ]

    va_eval_cases = base.build_multicard_eval_cases(va_cards, va_towers, seed=9999)
    te_eval_cases = base.build_multicard_eval_cases(te_cards, te_towers, seed=9999)

    followup = {"models": {}, "embeddings": {}, "sgns_followup": {}, "reranking_extended": {}}

    def run_model(name, net, delta_l2=0.0):
        net, fit_info = base.train_loo_model(
            net,
            tr_seen, tr_twr, tr_tgt,
            va_seen, va_twr, va_tgt,
            lr=1e-3, batch=1024, max_epochs=150, patience=12,
            delta_l2=delta_l2, seed=42, name=name,
        )
        te_logits = base.predict_logits_net(net, te_seen, te_twr)
        loo = base.eval_loo_from_logits(te_logits, te_seen, te_tgt, matched_flags)
        rec = base.eval_recall_at_k_from_scores(
            lambda rev, twr: base.predict_logits_net(net, rev, twr), te_eval_cases
        )
        W_in = net.get_input_table().detach().cpu().numpy()
        emb_stats = base.analyze_embeddings(W_in, active_evo_pairs)
        followup["models"][name] = {"fit": fit_info, "loo": loo, "recall_at_k": rec}
        followup["embeddings"][name] = emb_stats
        print(
            f"    -> Top1={loo['top1']:.4f} Top3={loo['top3']:.4f} Top5={loo['top5']:.4f} "
            f"NLL={loo['nll']:.4f} ECE={loo['ece']:.4f} | "
            f"Match={loo['matched_top1']:.4f} Unmatch={loo['unmatched_top1']:.4f} "
            f"(UnmT5={loo['unmatched_top5']:.4f}, UnmNLL={loo['unmatched_nll']:.4f}) | "
            f"EvoT1={loo['evo_top1']:.4f} | MeanR@K={rec['mean']:.4f} (k1={rec['k1']:.4f},k4={rec['k4']:.4f},k7={rec['k7']:.4f})"
        )
        return net, W_in

    # 1. Best non-FM combination: Comp-Evo (In+Out) + SepTower + Attrs
    print("\n=== FOLLOW-UP 1: Best Non-FM Combination (Comp-Evo In+Out + SepTower + Attrs) ===")
    run_model(
        "comp_evo_inout_septower_attrs",
        base.FlexibleCardNet(
            embed_dim=64, hidden=(256, 128), dropout=0.2,
            compositional_in=True, compositional_out=True,
            use_attrs=True, use_fm=False, sep_tower=True,
        ),
        delta_l2=0.01,
    )

    # 2. Normalized FM (mean-pool + pair-normalized LayerNorm FM + SepTower)
    print("\n=== FOLLOW-UP 2: Cardinality-Normalized LayerNorm FM ===")
    run_model(
        "fm_norm_sep_tower",
        NormalizedFMCardNet(
            embed_dim=64, hidden=(256, 128), dropout=0.2,
            compositional_in=False, compositional_out=False,
            use_attrs=False, use_fm=True, sep_tower=True,
        ),
    )

    run_model(
        "combined_comp_fmnorm_tower_attrs",
        NormalizedFMCardNet(
            embed_dim=64, hidden=(256, 128), dropout=0.2,
            compositional_in=True, compositional_out=True,
            use_attrs=True, use_fm=True, sep_tower=True,
        ),
        delta_l2=0.01,
    )

    # 3. Fair SGNS direct scoring + sgns_w_out linear probe
    print("\n=== FOLLOW-UP 3: Fair SGNS Direct Scoring & W_out Linear Probe ===")
    sgns_model, _ = base.train_sgns(tr_cards, tr_towers, embed_dim=64, n_neg=5, epochs=30, seed=42)
    W_sgns_in = sgns_model.w_in.weight.detach().cpu().numpy()
    W_sgns_out = sgns_model.w_out.weight.detach().cpu().numpy()

    # Unigram log-prior (masking unseen zero-count tokens)
    tr_bags = np.concatenate([tr_cards, tr_towers[:, None]], axis=1)
    counts = np.bincount(tr_bags.ravel(), minlength=base.vocab_size).astype(np.float64)
    unseen_mask = counts == 0
    log_prior = np.where(counts > 0, np.log(np.maximum(counts, 1.0) / counts.sum()), -1e9).astype(np.float32)

    def sgns_scores_masked(rev, twr, add_prior=False):
        n = len(rev)
        mh = np.zeros((n, base.vocab_size), dtype=np.float32)
        for col in range(rev.shape[1]):
            mh[np.arange(n), rev[:, col]] = 1.0
        mh[np.arange(n), twr] = 1.0
        sc = (mh @ W_sgns_in) @ W_sgns_out.T
        if add_prior:
            sc = sc + log_prior[None, :]
        sc[:, unseen_mask] = -1e9
        return sc

    for label, add_p in [("sgns_direct_active_pmi", False), ("sgns_direct_active_pmi_plus_prior", True)]:
        loo = base.eval_loo_from_logits(
            sgns_scores_masked(te_seen, te_twr, add_prior=add_p), te_seen, te_tgt, matched_flags
        )
        rec = base.eval_recall_at_k_from_scores(
            lambda rev, twr, ap=add_p: sgns_scores_masked(rev, twr, add_prior=ap), te_eval_cases
        )
        followup["sgns_followup"][label] = {"loo": loo, "recall_at_k": rec}
        print(
            f"  [{label}] Top1={loo['top1']:.4f} Top5={loo['top5']:.4f} "
            f"NLL={loo['nll']:.4f} | MeanR@K={rec['mean']:.4f} (k1={rec['k1']:.4f},k4={rec['k4']:.4f},k7={rec['k7']:.4f})"
        )

    sfn_wout, fit_wout = base.train_linear_probe(
        W_sgns_out, tr_cards, tr_towers, va_eval_cases,
        mode="embed_sum", max_epochs=60, patience=8, batch=1024, lr=5e-3, seed=42, name="sgns_w_out"
    )
    rec_wout = base.eval_recall_at_k_from_scores(sfn_wout, te_eval_cases)
    followup["sgns_followup"]["probe_sgns_w_out"] = {"fit": fit_wout, "recall_at_k": rec_wout}
    print(f"    -> Test R@K sgns_w_out: Mean={rec_wout['mean']:.4f} (k1={rec_wout['k1']:.4f},k4={rec_wout['k4']:.4f},k7={rec_wout['k7']:.4f})")

    # 4. Extended MMR/DPP grid + sim_thresh=0.35 on Baseline Torch & BCE Probe
    print("\n=== FOLLOW-UP 4: Extended MMR/DPP Grid & sim_thresh=0.35 Diagnostics ===")
    net_base, _ = base.train_loo_model(
        base.FlexibleCardNet(embed_dim=64, hidden=(256, 128), dropout=0.2),
        tr_seen, tr_twr, tr_tgt, va_seen, va_twr, va_tgt,
        lr=1e-3, batch=1024, max_epochs=150, patience=12, seed=42, name="baseline_recheck",
    )
    W_base = net_base.get_input_table().detach().cpu().numpy()
    S_sub, phi_sub = base.compute_sub_similarity(W_base)

    # Also train bce_probe_ce quickly
    sfn_bce, _ = base.train_linear_probe(
        W_base, tr_cards, tr_towers, va_eval_cases,
        mode="embed_sum", max_epochs=60, patience=8, batch=1024, lr=5e-3, seed=42, name="bce_probe_ce"
    )

    # Ground truth stats at sim_thresh=0.35
    gt35 = {f"k{k}": base.ground_truth_sub_stats(te_eval_cases[k][2], S_sub, sim_thresh=0.35) for k in (2, 3, 4, 5)}
    followup["reranking_extended"]["ground_truth_sub_stats_0.35"] = gt35
    print("  GT hidden set S_sub>0.35 rates:", {k: round(v["gt_sub_dup_rate"], 4) for k, v in gt35.items()})

    for sname, sfn in [
        ("baseline_torch", lambda rev, twr: base.predict_logits_net(net_base, rev, twr)),
        ("bce_probe_ce", sfn_bce),
    ]:
        va_lk = {k: sfn(va_eval_cases[k][0], va_eval_cases[k][1]) for k in (2, 3, 4, 5)}
        te_lk = {k: sfn(te_eval_cases[k][0], te_eval_cases[k][1]) for k in (2, 3, 4, 5)}
        sres = {}

        # Vanilla and hard_evo at thresh=0.35
        for method in ("vanilla", "hard_evo"):
            rk = {f"k{k}": base.rerank_and_eval_k(te_lk[k], te_eval_cases[k][0], te_eval_cases[k][2], S_sub, phi_sub, method=method, sim_thresh=0.35) for k in (2, 3, 4, 5)}
            sres[method] = {
                "mean_recall_2_5": float(np.mean([rk[f"k{k}"]["recall"] for k in (2, 3, 4, 5)])),
                "mean_sub_dup_mistake_0.35": float(np.mean([rk[f"k{k}"]["sub_dup_mistake_rate"] for k in (2, 3, 4, 5)])),
                "mean_evo_dup": float(np.mean([rk[f"k{k}"]["evo_dup_rate"] for k in (2, 3, 4, 5)])),
            }

        for method, grid in [
            ("mmr_logp", [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]),
            ("dpp", [2.0, 5.0, 10.0, 20.0, 40.0]),
        ]:
            best_p, best_vr = grid[0], -1.0
            vsweep = {}
            for p in grid:
                vr = float(np.mean([
                    base.rerank_and_eval_k(va_lk[k], va_eval_cases[k][0], va_eval_cases[k][2], S_sub, phi_sub, method=method, param=p, sim_thresh=0.35)["recall"]
                    for k in (2, 3, 4, 5)
                ]))
                vsweep[str(p)] = vr
                if vr > best_vr:
                    best_vr, best_p = vr, p
            rk = {f"k{k}": base.rerank_and_eval_k(te_lk[k], te_eval_cases[k][0], te_eval_cases[k][2], S_sub, phi_sub, method=method, param=best_p, sim_thresh=0.35) for k in (2, 3, 4, 5)}
            sres[method] = {
                "best_param": best_p,
                "val_sweep": vsweep,
                "mean_recall_2_5": float(np.mean([rk[f"k{k}"]["recall"] for k in (2, 3, 4, 5)])),
                "mean_sub_dup_mistake_0.35": float(np.mean([rk[f"k{k}"]["sub_dup_mistake_rate"] for k in (2, 3, 4, 5)])),
                **rk,
            }
            print(
                f"  [{sname:14s}] {method:8s} (best_p={best_p:<4}): "
                f"MeanR@2-5={sres[method]['mean_recall_2_5']:.4f} | "
                f"SubDupErr@0.35={sres[method]['mean_sub_dup_mistake_0.35']:.4f} "
                f"(vs vanilla {sres['vanilla']['mean_sub_dup_mistake_0.35']:.4f}, hard_evo {sres['hard_evo']['mean_sub_dup_mistake_0.35']:.4f})"
            )
        followup["reranking_extended"][sname] = sres

    # Merge into results.json
    res_path = EXP_DIR / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    results["followup"] = followup
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nFollow-up complete and merged into {res_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
