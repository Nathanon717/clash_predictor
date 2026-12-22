"""High-throughput CUDA multilabel trainer for SumMLP.

Keeps the compact training corpus on GPU, samples exact subset masks from a
precomputed 1,960-row lookup table (zero per-batch CPU argsort or PCIe traffic),
replaces embedding_bag atomics with a multi-hot GEMM, operates directly in the
compact output space with fused BCE and ReLU+Dropout backward, maintains FP32
master weights with optional BF16 shadows / delayed-scale FP8 Tensor Core GEMMs,
and replays chunked CUDA Graphs to eliminate Python/WDDM launch overhead.
"""

import itertools
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_MASK_TABLE_CACHE: dict[int, torch.Tensor] = {}


def _pad16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _get_mask_table(device: torch.device) -> torch.Tensor:
    """Exact (1960, 8) bool table of revealed-slot masks for hidden counts h=1..7.

    LCM(C(8,1)..C(8,7)) = LCM(8, 28, 56, 70) = 280, so each block of 280 rows
    covers every subset of size 8-h with exact uniform multiplicity.
    """
    idx = device.index if device.index is not None else 0
    table = _MASK_TABLE_CACHE.get(idx)
    if table is None:
        blocks = []
        for h in range(1, 8):
            combos = list(itertools.combinations(range(8), 8 - h))
            reps = 280 // len(combos)
            mat = np.zeros((len(combos), 8), dtype=bool)
            for i, cols in enumerate(combos):
                mat[i, list(cols)] = True
            blocks.append(np.tile(mat, (reps, 1)))
        table = torch.from_numpy(np.concatenate(blocks, axis=0)).to(device)
        _MASK_TABLE_CACHE[idx] = table
    return table


class _FusedReLUDropout(torch.autograd.Function):
    """In-place Dropout(ReLU(x)) saving only the post-activation tensor y.

    Because ReLU(x) > 0 iff x > 0 and Dropout scales kept entries by 1/(1-p) > 0,
    an entry was active in both ReLU and Dropout iff y > 0.
    """

    @staticmethod
    def forward(ctx, x, p: float):
        F.relu_(x)
        if p > 0.0:
            F.dropout(x, p=p, training=True, inplace=True)
            ctx.inv_keep = 1.0 / (1.0 - p)
        else:
            ctx.inv_keep = 1.0
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        grad = torch.ops.aten.threshold_backward(grad_out, y, 0.0)
        if ctx.inv_keep != 1.0:
            grad.mul_(ctx.inv_keep)
        return grad, None


class _DelayedFP8Linear(torch.autograd.Function):
    """FP8 e4m3fn Tensor Core forward + dx, BF16 dw, with delayed scalar scales."""

    @staticmethod
    def forward(ctx, x, w, b, sx, isx, sw, isw, sg, isg):
        x8 = (x * isx).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        w8 = (w * isw).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, bias=b,
                               out_dtype=x.dtype, use_fast_accum=True)
        ctx.save_for_backward(x, w8, sw, sg, isg)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w8, sw, sg, isg = ctx.saved_tensors
        g8 = (grad_out * isg).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        w8_col = w8.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn).t()
        gx = torch._scaled_mm(g8, w8_col, scale_a=sg, scale_b=sw,
                              out_dtype=x.dtype, use_fast_accum=True)
        gw = grad_out.t() @ x
        gb = grad_out.sum(0)
        return gx, gw, gb, None, None, None, None, None, None


def can_use_fast_mlp(net, meta, options, dev) -> bool:
    from .mlp import SumMLP

    return (
        dev.type == "cuda"
        and isinstance(net, SumMLP)
        and meta["task"] == "multilabel"
        and not options.deterministic
        and options.micro_batch is None
        and any(p.requires_grad for p in net.parameters())
    )


class FastMLPTrainer:
    """GPU-resident multilabel SumMLP epoch runner with exact Recovery parity."""

    def __init__(self, net, base_optimizer, train, meta, *,
                 batch: int, lr: float, max_epochs: int, options, dev: torch.device):
        self.net = net
        self.base_optimizer = base_optimizer
        self.options = options
        self.dev = dev
        self.batch = batch
        self.lr = lr
        self.masks = options.masks_per_deck
        self.dropout = float(meta["dropout"])
        self.game_mode = net.game_mode
        self.precision = options.precision
        self.use_lp = self.precision in ("bf16", "fp8")
        self.compute_dtype = torch.bfloat16 if self.use_lp else torch.float32

        self.V = train.size
        self.V_in = net.embed.num_embeddings - 1  # padding_idx sits at V_in
        self.V_out = net.output_size
        self.V_in_pad = _pad16(self.V_in + 1)
        self.V_out_pad = _pad16(self.V_out + 1)
        self.N = len(train.rows)
        self.updates_per_pass = math.ceil(self.N / batch)
        self.updates = self.masks * self.updates_per_pass
        self.total_steps = max_epochs * self.updates

        # Pre-encode the entire dataset onto GPU in compact int16 form.
        rows_t = torch.from_numpy(np.ascontiguousarray(train.rows[:, :9], dtype=np.int64)).to(dev)
        rows_in = net.compact(rows_t).to(torch.int16)  # (N, 9): 8 cards + tower
        elig_idx = torch.as_tensor(np.flatnonzero(train.labels.eligible), device=dev, dtype=torch.int64)
        full_to_out = torch.full((self.V + 1,), self.V_out, device=dev, dtype=torch.int64)
        full_to_out[elig_idx] = torch.arange(self.V_out, device=dev)
        rows_out = full_to_out[rows_t[:, :8]].to(torch.int16)

        base_gpu = torch.as_tensor(train.labels.base, device=dev, dtype=torch.int64)
        uniq_bases, out_to_cbase = torch.unique(base_gpu[elig_idx], return_inverse=True)
        self.n_bases = len(uniq_bases)
        full_base_to_cbase = torch.full((self.V + 1,), self.n_bases, device=dev, dtype=torch.int64)
        full_base_to_cbase[uniq_bases] = torch.arange(self.n_bases, device=dev)
        rows_cbase = full_base_to_cbase[base_gpu[rows_t[:, :8]]].to(torch.int16)
        self.out_to_cbase_pad = torch.full((self.V_out_pad,), self.n_bases, device=dev, dtype=torch.int64)
        self.out_to_cbase_pad[:self.V_out] = out_to_cbase

        cols = [rows_in, rows_out, rows_cbase]
        self.has_extra = train.labels.extra is not None
        if self.has_extra:
            extra_gpu = torch.as_tensor(train.labels.extra, device=dev, dtype=torch.int64)
            rows_extra = net.compact(extra_gpu[rows_t[:, :8]]).to(torch.int16)
            cols.append(rows_extra)
        if self.game_mode is not None:
            rows_mode = torch.from_numpy(np.ascontiguousarray(train.rows[:, 9:10], dtype=np.int64)).to(dev, dtype=torch.int16)
            cols.append(rows_mode)
        self.rows_all = torch.cat(cols, dim=1).contiguous()
        self.mask_table = _get_mask_table(dev)

        hw = np.asarray(meta["hidden_weights"], dtype=np.float64)
        hw_probs = hw / hw.sum()
        self.uniform_hw = bool(np.allclose(hw_probs, 1.0 / 7.0))
        self.max_h_idx = int(np.flatnonzero(hw_probs > 0)[-1])
        cdf = np.cumsum(hw_probs)
        cdf[self.max_h_idx:] = 1.0
        self.cdf_gpu = torch.as_tensor(cdf, device=dev, dtype=torch.float32)

        # Build padded FP32 master parameters and optional BF16 shadows.
        self.linears = [m for m in net.mlp if isinstance(m, nn.Linear)]
        self.n_lin = len(self.linears)
        self.embed_trainable = bool(net.embed.weight.requires_grad)

        self.w_emb_m = torch.zeros((self.V_in_pad, net.embed.embedding_dim), dtype=torch.float32, device=dev)
        self.w_emb_m[:self.V_in].copy_(net.embed.weight.data[:self.V_in])
        self.w_emb_m.requires_grad_(self.embed_trainable)

        self.mode_emb_m = None
        if self.game_mode == "embedding":
            self.mode_emb_m = net.mode_embed.weight.data.clone().requires_grad_(net.mode_embed.weight.requires_grad)

        self.w_ms, self.b_ms = [], []
        for idx_l, lin in enumerate(self.linears):
            if idx_l == self.n_lin - 1:
                w = torch.zeros((self.V_out_pad, lin.in_features), dtype=torch.float32, device=dev)
                b = torch.zeros((self.V_out_pad,), dtype=torch.float32, device=dev)
                w[:self.V_out].copy_(lin.weight.data)
                b[:self.V_out].copy_(lin.bias.data)
            else:
                w = lin.weight.data.clone()
                b = lin.bias.data.clone()
            w.requires_grad_(lin.weight.requires_grad)
            b.requires_grad_(lin.bias.requires_grad)
            self.w_ms.append(w)
            self.b_ms.append(b)

        # Map each original net parameter to (master, active_row_count) for exact Recovery sync.
        self.param_pairs: list[tuple[nn.Parameter, torch.Tensor, int]] = [
            (net.embed.weight, self.w_emb_m, self.V_in),
        ]
        if self.mode_emb_m is not None:
            self.param_pairs.append((net.mode_embed.weight, self.mode_emb_m, len(self.mode_emb_m)))
        for idx_l, lin in enumerate(self.linears):
            active = self.V_out if idx_l == self.n_lin - 1 else len(lin.weight)
            self.param_pairs.append((lin.weight, self.w_ms[idx_l], active))
            self.param_pairs.append((lin.bias, self.b_ms[idx_l], active))

        self.trainable_masters = [m for orig, m, _ in self.param_pairs if orig.requires_grad]
        self.all_masters = [m for _, m, _ in self.param_pairs]
        for m in self.trainable_masters:
            m.grad = torch.zeros_like(m)

        if self.use_lp:
            self.w_emb_s = self.w_emb_m.detach().to(self.compute_dtype).requires_grad_(self.embed_trainable)
            self.mode_emb_s = (
                self.mode_emb_m.detach().to(self.compute_dtype).requires_grad_(self.mode_emb_m.requires_grad)
                if self.mode_emb_m is not None else None
            )
            self.w_ss = [w.detach().to(self.compute_dtype).requires_grad_(w.requires_grad) for w in self.w_ms]
            self.b_ss = [b.detach().to(self.compute_dtype).requires_grad_(b.requires_grad) for b in self.b_ms]
            self.trainable_shadows = [
                s for (orig, _, _), s in zip(
                    self.param_pairs,
                    [self.w_emb_s, *([self.mode_emb_s] if self.mode_emb_s is not None else []),
                     *[t for pair in zip(self.w_ss, self.b_ss) for t in pair]],
                )
                if orig.requires_grad
            ]
        else:
            self.w_emb_s = self.w_emb_m
            self.mode_emb_s = self.mode_emb_m
            self.w_ss = self.w_ms
            self.b_ss = self.b_ms
            self.trainable_shadows = self.trainable_masters

        # Build capturable fused optimizer matching TrainingOptions.build_optimizer groups exactly.
        self.lr_t = torch.tensor(lr, dtype=torch.float32, device=dev)
        if options.weight_decay:
            groups = [
                {"params": [p for p in self.trainable_masters if p.ndim >= 2], "weight_decay": options.weight_decay},
                {"params": [p for p in self.trainable_masters if p.ndim < 2], "weight_decay": 0.0},
            ]
        else:
            groups = [{"params": self.trainable_masters, "weight_decay": 0.0}]
        opt_cls = torch.optim.AdamW if options.optimizer == "adamw" else torch.optim.Adam
        self.opt = opt_cls(groups, lr=self.lr_t, fused=True, capturable=True)

        # Copy any restored optimizer moments from Recovery into padded fast optimizer state.
        self._load_optimizer_from_base()

        # Select FP8 layers when precision == "fp8" and batch & layer dims are 16-aligned.
        self.fp8_scales: dict[int, list[torch.Tensor]] = {}
        if self.precision == "fp8" and batch % 16 == 0:
            for li, w in enumerate(self.w_ms):
                out_f, in_f = w.shape
                if out_f % 16 == 0 and in_f % 16 == 0 and (
                    out_f * in_f >= 1024 * 1024 or (batch >= 4096 and in_f >= 128 and out_f >= 128)
                ):
                    self.fp8_scales[li] = [
                        torch.tensor(0.01, dtype=torch.float32, device=dev),
                        torch.tensor(100.0, dtype=self.compute_dtype, device=dev),
                        torch.tensor(0.002, dtype=torch.float32, device=dev),
                        torch.tensor(500.0, dtype=self.compute_dtype, device=dev),
                        torch.tensor(1e-4, dtype=torch.float32, device=dev),
                        torch.tensor(1e4, dtype=self.compute_dtype, device=dev),
                    ]
        self.use_fp8 = bool(self.fp8_scales)
        self._fp8_calibrated = False

        # Precompute LR table for the full planned horizon.
        self.lrs_gpu = torch.tensor(
            [options.learning_rate(lr, st, self.total_steps) for st in range(1, self.total_steps + 1)],
            dtype=torch.float32, device=dev,
        )

        # Static buffers held on self for CUDA Graph lifetime safety.
        self.n_full = self.N // batch
        self.rem = self.N - self.n_full * batch
        # When FP8 is enabled and rem == 0, reserve the last batch of each pass for eager scale refresh.
        self.n_graph_batches = self.n_full - (1 if self.use_fp8 and self.rem == 0 and self.n_full > 0 else 0)
        self.perm_buf = torch.empty(self.N, dtype=torch.int64, device=dev)
        self.step_buf = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.offset_buf = torch.zeros((), dtype=torch.int64, device=dev)
        self.loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
        self.max_norm = torch.zeros((), dtype=torch.float32, device=dev)

        self.use_graph = self.n_graph_batches >= 4 and self.total_steps >= 4
        self.g_chunk = None
        self.chunk_k = 1
        self._graph_keepalive = None
        if self.use_graph:
            self._capture_graph()

    def _load_optimizer_from_base(self):
        if not self.base_optimizer.state:
            return
        for orig, master, active in self.param_pairs:
            if not orig.requires_grad or orig not in self.base_optimizer.state:
                continue
            src = self.base_optimizer.state[orig]
            dst = {}
            for k, v in src.items():
                if k == "step":
                    dst[k] = v.detach().to(self.dev, dtype=torch.float32, copy=True)
                else:
                    buf = torch.zeros_like(master)
                    buf[:active].copy_(v[:active].to(self.dev))
                    dst[k] = buf
            self.opt.state[master] = dst

    def sync_weights_to_net(self):
        with torch.no_grad():
            for orig, master, active in self.param_pairs:
                orig.data[:active].copy_(master.data[:active])
            self.net.embed.weight.data[self.V_in].zero_()

    def sync_to_base_for_recovery(self, last_lr: float):
        self.sync_weights_to_net()
        for group in self.base_optimizer.param_groups:
            group["lr"] = last_lr
        with torch.no_grad():
            for orig, master, active in self.param_pairs:
                if not orig.requires_grad or master not in self.opt.state:
                    continue
                src = self.opt.state[master]
                dst = self.base_optimizer.state.setdefault(orig, {})
                for k, v in src.items():
                    if k == "step":
                        dst[k] = v.detach().to(orig.device, dtype=torch.float32, copy=True)
                    else:
                        buf = torch.zeros_like(orig)
                        buf[:active].copy_(v[:active])
                        dst[k] = buf

    def _step(self, idx, cur_B: int, *, use_step_buf: bool, check_norm: bool,
              update_fp8_scales: bool, prealloc=None):
        if use_step_buf:
            self.lr_t.copy_(self.lrs_gpu.index_select(0, self.step_buf).squeeze(0))

        ra = self.rows_all.index_select(0, idx).long()
        cards_in = ra[:, :8]
        tower_in = ra[:, 8:9]
        r_out = ra[:, 9:17]
        r_cb = ra[:, 17:25]
        col = 25
        r_extra = None
        if self.has_extra:
            r_extra = ra[:, col:col + 8]
            col += 8
        r_mode = ra[:, col] if self.game_mode is not None else None

        if self.uniform_hw:
            mid = torch.randint(0, 1960, (cur_B,), device=self.dev)
        else:
            h_idx = torch.searchsorted(self.cdf_gpu, torch.rand((cur_B,), device=self.dev), right=True).clamp_(max=self.max_h_idx)
            mid = h_idx * 280 + torch.randint(0, 280, (cur_B,), device=self.dev)
        is_rev = self.mask_table.index_select(0, mid)

        if prealloc is not None:
            mh, tgt, seen = prealloc
            mh.zero_()
            tgt.zero_()
            seen.zero_()
        else:
            mh = torch.zeros((cur_B, self.V_in_pad), dtype=self.compute_dtype, device=self.dev)
            tgt = torch.zeros((cur_B, self.V_out_pad), dtype=torch.float32, device=self.dev)
            seen = torch.zeros((cur_B, self.n_bases + 1), dtype=torch.bool, device=self.dev)

        mh.scatter_(1, torch.where(is_rev, cards_in, self.V_in), 1.0)
        mh.scatter_(1, tower_in, 1.0)
        if r_extra is not None:
            mh.scatter_(1, torch.where(is_rev, r_extra, self.V_in), 1.0)
        tgt.scatter_(1, torch.where(is_rev, self.V_out, r_out), 1.0)
        seen.scatter_(1, torch.where(is_rev, r_cb, self.n_bases), True)
        seen[:, self.n_bases] = True
        cand_f = (~seen[:, self.out_to_cbase_pad]).float()
        wt = cand_f * (1.0 / (cur_B * cand_f.sum(dim=1, keepdim=True)))

        if self.use_lp:
            for sp in self.trainable_shadows:
                sp.grad = None
        else:
            for mp in self.trainable_masters:
                mp.grad = None

        h = mh @ self.w_emb_s
        if self.game_mode == "embedding":
            h = h + self.mode_emb_s.index_select(0, r_mode)
        elif self.game_mode == "binary":
            sign = r_mode[:, None].to(self.compute_dtype) * 2.0 - 1.0
            h = torch.cat((h, sign), dim=1)

        tracked = {}
        for li in range(self.n_lin):
            use_this_fp8 = (li in self.fp8_scales) and (cur_B == self.batch) and (not update_fp8_scales)
            if use_this_fp8:
                sx, isx, sw, isw, sg, isg = self.fp8_scales[li]
                h = _DelayedFP8Linear.apply(h, self.w_ss[li], self.b_ss[li], sx, isx, sw, isw, sg, isg)
            else:
                if update_fp8_scales and li in self.fp8_scales:
                    h_in = h.detach()
                h = F.linear(h, self.w_ss[li], self.b_ss[li])
                if update_fp8_scales and li in self.fp8_scales:
                    h.retain_grad()
                    tracked[li] = (h_in, h)
            if li < self.n_lin - 1:
                h = _FusedReLUDropout.apply(h, self.dropout)

        loss = F.binary_cross_entropy_with_logits(h.float(), tgt, weight=wt, reduction="sum")
        self.loss_sum.add_(loss.detach().double() * cur_B)
        loss.backward()

        if update_fp8_scales and tracked:
            with torch.no_grad():
                for li, (h_in, h_out) in tracked.items():
                    sx, isx, sw, isw, sg, isg = self.fp8_scales[li]
                    ax = h_in.abs().amax().float().clamp(min=1e-6) * 1.35 / 448.0
                    aw = self.w_ss[li].detach().abs().amax().float().clamp(min=1e-6) * 1.35 / 448.0
                    ag = h_out.grad.detach().abs().amax().float().clamp(min=1e-9) * 1.35 / 448.0
                    sx.copy_(ax)
                    isx.copy_((1.0 / ax).to(self.compute_dtype))
                    sw.copy_(aw)
                    isw.copy_((1.0 / aw).to(self.compute_dtype))
                    sg.copy_(ag)
                    isg.copy_((1.0 / ag).to(self.compute_dtype))

        if self.use_lp:
            torch._foreach_copy_([m.grad for m in self.trainable_masters],
                                 [sp.grad for sp in self.trainable_shadows])
        if self.embed_trainable:
            self.w_emb_m.grad[self.V_in:].zero_()

        if self.options.clip_grad is not None:
            norm = torch.nn.utils.clip_grad_norm_(self.trainable_masters, self.options.clip_grad)
            self.max_norm.copy_(torch.maximum(self.max_norm, norm))
        elif check_norm:
            if hasattr(torch.nn.utils, "get_total_norm"):
                norm = torch.nn.utils.get_total_norm([p.grad for p in self.trainable_masters])
            else:
                norm = torch.stack([p.grad.norm() for p in self.trainable_masters]).norm()
            self.max_norm.copy_(torch.maximum(self.max_norm, norm))

        self.opt.step()
        if self.use_lp:
            torch._foreach_copy_([sp.data for sp in self.trainable_shadows],
                                 [m.data for m in self.trainable_masters])

        if use_step_buf:
            self.step_buf.add_(1)
            self.offset_buf.add_(cur_B)

    def _capture_graph(self):
        B = self.batch
        k = 10
        while self.n_graph_batches % k != 0 and k > 1:
            k -= 1
        self.chunk_k = k

        arB = torch.arange(B, device=self.dev)
        mh_p = torch.empty((B, self.V_in_pad), dtype=self.compute_dtype, device=self.dev)
        tgt_p = torch.empty((B, self.V_out_pad), dtype=torch.float32, device=self.dev)
        seen_p = torch.empty((B, self.n_bases + 1), dtype=torch.bool, device=self.dev)
        prealloc = (mh_p, tgt_p, seen_p)
        # Keep strong references for the lifetime of the CUDA Graph.
        self._graph_keepalive = (arB, mh_p, tgt_p, seen_p)

        # Save weights, optimizer state, and CUDA RNG before warmup & capture.
        saved_masters = [m.data.clone() for m in self.all_masters]
        saved_opt_state = {
            p: {k_s: v_s.clone() for k_s, v_s in st.items()}
            for p, st in self.opt.state.items()
        }
        saved_rng = torch.cuda.get_rng_state(self.dev)

        self.perm_buf.copy_(torch.arange(self.N, device=self.dev))
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step_buf.zero_()
                self.offset_buf.zero_()
                self._step(self.perm_buf.index_select(0, arB + self.offset_buf), B,
                           use_step_buf=True, check_norm=True, update_fp8_scales=False,
                           prealloc=prealloc)
        torch.cuda.current_stream(self.dev).wait_stream(stream)

        g_chunk = torch.cuda.CUDAGraph()
        self.step_buf.zero_()
        self.offset_buf.zero_()
        with torch.cuda.graph(g_chunk):
            for i in range(k):
                self._step(self.perm_buf.index_select(0, arB + self.offset_buf), B,
                           use_step_buf=True, check_norm=(i == k - 1),
                           update_fp8_scales=False, prealloc=prealloc)
        self.g_chunk = g_chunk

        # Restore exact pre-capture weights, optimizer moments, and CUDA RNG state.
        with torch.no_grad():
            for m, orig in zip(self.all_masters, saved_masters):
                m.data.copy_(orig)
            if self.use_lp:
                torch._foreach_copy_([sp.data for sp in self.trainable_shadows],
                                     [m.data for m in self.trainable_masters])
            for p, st in self.opt.state.items():
                if p in saved_opt_state:
                    for k_s, v_s in saved_opt_state[p].items():
                        st[k_s].copy_(v_s)
                else:
                    for v_s in st.values():
                        v_s.zero_()
        self.step_buf.zero_()
        self.offset_buf.zero_()
        self.loss_sum.zero_()
        self.max_norm.zero_()
        torch.cuda.set_rng_state(saved_rng, self.dev)

    def train_epoch(self, start_step: int) -> dict:
        self.net.train()
        self.loss_sum.zero_()
        self.max_norm.zero_()
        self.step_buf.fill_(start_step)
        first_lr = self.options.learning_rate(self.lr, start_step + 1, self.total_steps)
        last_lr = self.options.learning_rate(self.lr, start_step + self.updates, self.total_steps)

        B = self.batch
        n_chunks = self.n_graph_batches // self.chunk_k if self.use_graph else 0
        start_time = time.perf_counter()

        for _ in range(self.masks):
            torch.randperm(self.N, out=self.perm_buf, device=self.dev)
            if self.use_fp8 and not self._fp8_calibrated:
                # Calibrate delayed FP8 scales across the opening pass before graph replay.
                for bi in range(self.n_full):
                    self.lr_t.copy_(self.lrs_gpu.index_select(0, self.step_buf).squeeze(0))
                    refresh = bi in (0, 1, 4, 16) or (bi % 64 == 0)
                    self._step(self.perm_buf[bi * B:(bi + 1) * B], B,
                               use_step_buf=False, check_norm=(bi % 8 == 0),
                               update_fp8_scales=refresh)
                    self.step_buf.add_(1)
                if self.rem > 0:
                    self.lr_t.copy_(self.lrs_gpu.index_select(0, self.step_buf).squeeze(0))
                    self._step(self.perm_buf[self.n_full * B:], self.rem,
                               use_step_buf=False, check_norm=True, update_fp8_scales=True)
                    self.step_buf.add_(1)
                self._fp8_calibrated = True
                continue

            if self.use_graph:
                self.offset_buf.zero_()
                for _ in range(n_chunks):
                    self.g_chunk.replay()
                tail_start = self.n_graph_batches * B
                if tail_start < self.N:
                    # Handle either the reserved FP8 refresh full batch (when rem == 0) or the short rem batch.
                    for pos in range(tail_start, self.N, B):
                        end = min(pos + B, self.N)
                        self.lr_t.copy_(self.lrs_gpu.index_select(0, self.step_buf).squeeze(0))
                        self._step(self.perm_buf[pos:end], end - pos,
                                   use_step_buf=False, check_norm=True, update_fp8_scales=self.use_fp8)
                        self.step_buf.add_(1)
            else:
                for pos in range(0, self.N, B):
                    end = min(pos + B, self.N)
                    self.lr_t.copy_(self.lrs_gpu.index_select(0, self.step_buf).squeeze(0))
                    self._step(self.perm_buf[pos:end], end - pos,
                               use_step_buf=False, check_norm=True,
                               update_fp8_scales=(self.use_fp8 and (pos == 0 or end == self.N)))
                    self.step_buf.add_(1)

        n_examples = self.masks * self.N
        loss = self.loss_sum.item() / n_examples
        norm = self.max_norm.item()
        elapsed = time.perf_counter() - start_time
        self.sync_weights_to_net()
        return dict(
            train_loss=loss,
            max_grad_norm=norm,
            first_lr=first_lr,
            last_lr=last_lr,
            optimizer_steps=start_step + self.updates,
            train_s=elapsed,
            examples_per_s=n_examples / elapsed,
        )
