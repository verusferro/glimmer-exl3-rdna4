"""Lossless DFlash-2 Tree Speculation (SPEC_TREE_N=16) runner for ExLlamaV3 on ROCm/CUDA."""
from __future__ import annotations
from collections import deque
import math
import random
import time
from typing import Iterator

import numpy as np
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.cache import CacheLayer_quant
from exllamav3.modules.sparse_head import SparseHead, token_stats_path
from exllamav3.util.spec_tree import SpecTreeBuilder


def _sample_node_from_topk_np(
    vals_1d: np.ndarray,
    idx_1d: np.ndarray,
    top_p: float,
    drawn_tok: int | None,
    q_map: dict[int, float] | None,
    rng: random.Random,
) -> tuple[int, float]:
    """Exact SpecInfer / glimmer-turbo lossless verification on CPU from pre-fetched top-k scaled logits."""
    # Numerically stable softmax on top_k (typically 64 floats — ~3 microseconds in numpy!)
    shifted = vals_1d - vals_1d[0]  # torch.topk returns descending order
    exps = np.exp(shifted)
    probs = exps / exps.sum()

    if 0.0 < top_p < 1.0:
        cdf = np.cumsum(probs)
        # Keep tokens where (cdf - probs) < top_p (always keep rank 0)
        keep_n = int(np.searchsorted(cdf - probs, top_p, side="left"))
        if keep_n < 1:
            keep_n = 1
        probs = probs[:keep_n]
        probs = probs / probs.sum()
        idx_1d = idx_1d[:keep_n]

    # Exact Shannon entropy of filtered target distribution
    nz = probs > 1e-12
    ent = float(-np.sum(probs[nz] * np.log(probs[nz])))

    ids_list = idx_1d.tolist()
    p_list = probs.tolist()

    if drawn_tok is not None and q_map is not None:
        q_d = q_map.get(drawn_tok, 0.0)
        p_d = 0.0
        for tid, pv in zip(ids_list, p_list):
            if tid == drawn_tok:
                p_d = pv
                break
        if q_d > 0.0 and rng.random() * q_d < p_d:
            return drawn_tok, ent
        # Residual distribution: norm(max(0, p - q))
        res_ids = []
        res_w = []
        total = 0.0
        for tid, pv in zip(ids_list, p_list):
            rv = pv - q_map.get(tid, 0.0)
            if rv > 0.0:
                res_ids.append(tid)
                res_w.append(rv)
                total += rv
        if total > 1e-12:
            u = rng.random() * total
            acc = 0.0
            for tid, rv in zip(res_ids, res_w):
                acc += rv
                if u <= acc:
                    return tid, ent
            return res_ids[-1], ent

    # Direct draw from p
    u = rng.random()
    acc = 0.0
    for tid, pv in zip(ids_list, p_list):
        acc += pv
        if u <= acc:
            return tid, ent
    return ids_list[-1], ent


def _sample_node_full_vocab(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    drawn_tok: int | None,
    q_map: dict[int, float] | None,
    rng: random.Random,
) -> tuple[int, float]:
    """Fallback when top_k <= 0 (full vocabulary softmax)."""
    x = logits_1d.float()
    if temperature != 1.0:
        x = x / temperature
    probs = torch.softmax(x, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = (cdf - sorted_p) < top_p
        keep[0] = True
        nz = int(keep.sum().item())
        p_sub = sorted_p[:nz]
        p_sub = p_sub / p_sub.sum()
        ent = float(-(p_sub * torch.log(p_sub.clamp_min(1e-12))).sum().item())
        ids_list = order[:nz].cpu().tolist()
        p_list = p_sub.cpu().tolist()
        if drawn_tok is not None and q_map is not None:
            q_d = q_map.get(drawn_tok, 0.0)
            p_d = 0.0
            for tid, pv in zip(ids_list, p_list):
                if tid == drawn_tok:
                    p_d = pv
                    break
            if q_d > 0.0 and rng.random() * q_d < p_d:
                return drawn_tok, ent
            res_ids, res_w, total = [], [], 0.0
            for tid, pv in zip(ids_list, p_list):
                rv = pv - q_map.get(tid, 0.0)
                if rv > 0.0:
                    res_ids.append(tid); res_w.append(rv); total += rv
            if total > 1e-12:
                u = rng.random() * total; acc = 0.0
                for tid, rv in zip(res_ids, res_w):
                    acc += rv
                    if u <= acc: return tid, ent
                return res_ids[-1], ent
        u = rng.random(); acc = 0.0
        for tid, pv in zip(ids_list, p_list):
            acc += pv
            if u <= acc: return tid, ent
        return ids_list[-1], ent

    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    if drawn_tok is not None and q_map is not None:
        q_d = q_map.get(drawn_tok, 0.0)
        p_d = float(probs[drawn_tok].item())
        if q_d > 0.0 and rng.random() * q_d < p_d:
            return drawn_tok, ent
        q_vec = torch.zeros_like(probs)
        for tid, qp in q_map.items():
            if 0 <= tid < q_vec.numel():
                q_vec[tid] = qp
        res = (probs - q_vec).clamp_min_(0.0)
        s = float(res.sum().item())
        if s > 1e-12:
            res /= s
            return int(torch.multinomial(res, 1).item()), ent
    return int(torch.multinomial(probs, 1).item()), ent


class CopyIndex:
    """Latest earlier occurrence of the text's tail, for verifying copied text without a draft pass."""

    NGRAM = 8
    MATCH_MAX = 32

    def __init__(self):
        self.ends: dict[bytes, int] = {}  # n-gram -> index of its last token
        self.indexed = self.NGRAM - 1

    def propose(self, hist: np.ndarray, n: int, rows: int) -> tuple[int, list[int]]:
        """(match length, the `rows` tokens that followed the match) for the tail of hist[:n]."""
        g = self.NGRAM
        # The tail itself is indexed by a later call, so it never matches itself
        for i in range(self.indexed, n - 1):
            self.ends[hist[i - g + 1 : i + 1].tobytes()] = i
        self.indexed = max(self.indexed, n - 1)
        end = self.ends.get(hist[n - g : n].tobytes()) if n > g else None
        if end is None:
            return 0, []
        match = g
        while match < self.MATCH_MAX and match <= end and hist[end - match] == hist[n - 1 - match]:
            match += 1
        # np.resize cycles a continuation shorter than the window (text repeating with a short period)
        return match, np.resize(hist[end + 1 : min(end + 1 + rows, n)], rows).tolist()


class CopyChain:
    """Linear proposal with DraftTree's interface. Nothing is drawn, so the verifier samples from the target alone."""

    def __init__(self, ids: list[int]):
        self.n = len(ids)
        self.ids = ids
        self.parents = list(range(-1, self.n - 1))
        self.drawn = [-1] * self.n
        self.q_maps = [{}] * self.n

    def find_child(self, v: int, tok: int) -> int:
        return v + 1 if v + 1 < self.n and self.ids[v + 1] == tok else -1


class TreeSpecRunner:
    """Single-sequence ExLlamaV3 runner with lossless DFlash-2 SPEC_TREE_N=16 tree speculation."""

    def __init__(
        self,
        model,
        cache,
        tokenizer,
        draft_model,
        draft_cache,
        tree_n: int = 16,
        chunk_size: int = 512,
        sparse_head_cap: int = 0,
        copy_n: int = 32,
    ):
        self.copy_n = int(copy_n)  # most rows verified for copied text; 0 always drafts
        self.model = model
        self.cache = cache
        self.tokenizer = tokenizer
        self.draft_model = draft_model
        self.draft_cache = draft_cache
        self.tree_n = int(tree_n)
        self.chunk_size = int(chunk_size)

        self.device = torch.device("cuda:0")
        self.draft_model.attach_to(self.model)
        self.vocab_size = getattr(model.config, "unpadded_vocab_size", None) or model.config.vocab_size
        self.tree_builder = SpecTreeBuilder()
        self.rng = random.Random()

        # Optional dynamic SparseHead for DFlash-2 lm_head shortlist (~2.1 ms/step faster when warm,
        # with automatic breakeven miss-rate gating so it falls back to full lm_head on unseen domains)
        self.sparse_head: SparseHead | None = None
        if sparse_head_cap > 0 and getattr(model, "logit_layer_idx", None) is not None:
            lm = model.modules[model.logit_layer_idx]
            if getattr(lm, "sparse_head", None) is None:
                profile = token_stats_path(model.config.directory, self.vocab_size)
                sh = SparseHead(
                    lm,
                    capacity=int(sparse_head_cap),
                    vocab_size=self.vocab_size,
                    int8=False,
                    profile_path=profile,
                )
                lm.sparse_head = sh
                # Time full vs sparse head at M = block_size - 1 so the breakeven gate reflects exact DFlash-2 savings
                rows_cal = max(1, draft_model.config.block_size - 1)
                x_cal = torch.randn((1, rows_cal, lm.in_features), dtype=torch.half, device=lm.device)
                n_act_prev = sh.n_active
                sh.n_active = max(n_act_prev, 1)
                try:
                    for _ in range(2):
                        lm.forward(x_cal, {"head_raw_logits": True, "head_raw_unscaled": True})
                        sh._logits(x_cal.view(-1, lm.in_features))
                    torch.cuda.synchronize(lm.device)
                    t0 = time.perf_counter()
                    for _ in range(10):
                        lm.forward(x_cal, {"head_raw_logits": True, "head_raw_unscaled": True})
                    torch.cuda.synchronize(lm.device)
                    sh.t_full = (time.perf_counter() - t0) / 10.0
                    t0 = time.perf_counter()
                    for _ in range(10):
                        sh._logits(x_cal.view(-1, lm.in_features))
                    torch.cuda.synchronize(lm.device)
                    sh.t_sparse = (time.perf_counter() - t0) / 10.0
                finally:
                    sh.n_active = n_act_prev
            self.sparse_head = lm.sparse_head

        self.global_layers = [
            cl for cl in cache.layers.values()
            if isinstance(cl, CacheLayer_quant)
        ]
        self.swa_layers = list(cache.get_all_recurrent_layers().values())

        # Fixed sequential page table for single-sequence mode
        self.max_pages = cache.max_num_tokens // PAGE_SIZE
        self._bt_host = list(range(self.max_pages))
        self._bt_full = torch.arange(self.max_pages, dtype=torch.int32, device=self.device).unsqueeze(0)

        # Persistent single-slot recurrent states & prefix cache tracking
        self._rs_target = None
        self._rs_draft = None
        self._cached_ids: list[int] = []

        # Pre-allocated GPU staging buffers (never mutated while async H2D reads are in flight)
        self._tree_mask_dev = torch.zeros((self.tree_n,), dtype=torch.int32, device=self.device)
        self._tree_depths_dev = torch.zeros((self.tree_n,), dtype=torch.int32, device=self.device)
        self._pos_ids_dev = torch.zeros((1, self.tree_n), dtype=torch.int32, device=self.device)

    def _reset_states(self):
        if self._rs_target is not None:
            self._rs_target.free()
        if self._rs_draft is not None:
            self._rs_draft.free()
        self._rs_target = self.cache.get_new_state()
        self._rs_draft = self.draft_cache.get_new_state()
        self._cached_ids = []

    def _block_table_for(self, total_tokens: int) -> torch.Tensor:
        pages = (total_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        pages = ((pages + 15) // 16) * 16
        pages = min(pages, self.max_pages)
        return self._bt_full[:, :pages]

    def _compact_tree_kv(self, past_len: int, path: list[int], tree_n: int):
        """Compact accepted non-contiguous tree path nodes in both SWA and Q4 global caches."""
        k = len(path)
        if path == list(range(k)):
            return
        slot = self._rs_target.slot
        # SWA ring base where the tree_n tokens were written (position was already advanced by tree_n)
        base_swa = self._rs_target.position - tree_n - self._rs_target.window_beg
        for i in range(1, k):
            src = path[i]
            if src == i:
                continue
            dst_swa = base_swa + i
            src_swa = base_swa + src
            swa_dst = []
            swa_src = []
            for rsl in self.swa_layers:
                ks, vs = rsl.get_state_tensors()
                swa_dst.append(ks[slot, dst_swa])
                swa_src.append(ks[slot, src_swa])
                swa_dst.append(vs[slot, dst_swa])
                swa_src.append(vs[slot, src_swa])
            if swa_dst:
                torch._foreach_copy_(swa_dst, swa_src)

            sp, so = divmod(past_len + src, PAGE_SIZE)
            dp, do = divmod(past_len + i, PAGE_SIZE)
            sp_phys = self._bt_host[sp]
            dp_phys = self._bt_host[dp]
            gq_dst, gq_src = [], []
            gs_dst, gs_src = [], []
            for cl in self.global_layers:
                gq_dst.append(cl.qk[dp_phys, do]); gq_src.append(cl.qk[sp_phys, so])
                gq_dst.append(cl.qv[dp_phys, do]); gq_src.append(cl.qv[sp_phys, so])
                gs_dst.append(cl.sk[dp_phys, do]); gs_src.append(cl.sk[sp_phys, so])
                gs_dst.append(cl.sv[dp_phys, do]); gs_src.append(cl.sv[sp_phys, so])
            if gq_dst:
                torch._foreach_copy_(gq_dst, gq_src)
                torch._foreach_copy_(gs_dst, gs_src)

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        stop_ids: set[int] | None = None,
        stop_strings: list[str] | None = None,
        seed: int | None = None,
        cancel_event: Any = None,
        decode_special_tokens: bool = False,
    ) -> Iterator[dict]:
        """Yield incremental text deltas and a final stats event."""
        if seed is not None:
            self.rng.seed(seed)
        if stop_ids is None:
            stop_ids = set(self.model.config.eos_token_id_list)

        ids_cpu = prompt_ids.to("cpu", dtype=torch.long).contiguous()
        prompt_len = int(ids_cpu.shape[-1])
        assert prompt_len >= 1
        pf_end = prompt_len - 1
        prompt_prefix_list = ids_cpu[0, :pf_end].tolist()

        # 1. Reuse matching KV + SWA prefix from previous turn when both SWA rings can roll back cleanly
        lcp = 0
        if self._cached_ids and self._rs_target is not None and self._rs_draft is not None:
            max_cmp = min(len(self._cached_ids), pf_end)
            while lcp < max_cmp and self._cached_ids[lcp] == prompt_prefix_list[lcp]:
                lcp += 1
            if not (lcp > 0 and self._rs_target.can_stash_at(lcp) and self._rs_draft.can_stash_at(lcp)):
                lcp = 0

        if lcp > 0:
            self._rs_target.rewind(self._rs_target.position - lcp)
            self._rs_draft.rewind(self._rs_draft.position - lcp)
            past_len = lcp
        else:
            self._reset_states()
            past_len = 0

        # Invalidate cache until this request finishes cleanly
        self._cached_ids = []
        cached_prompt_tokens = lcp

        # Prefill only the uncached suffix [past_len .. pf_end - 1] in chunks
        torch.cuda.synchronize()
        t_pf0 = time.perf_counter()
        while past_len < pf_end:
            if cancel_event is not None and cancel_event.is_set():
                yield {
                    "stage": "done",
                    "eos": True,
                    "finish_reason": "cancelled",
                    "prompt_tokens": prompt_len,
                    "cached_prompt_tokens": cached_prompt_tokens,
                    "new_tokens": 0,
                    "time_prefill": time.perf_counter() - t_pf0,
                    "time_generate": 0.0,
                    "rounds": 0,
                    "accepted_draft_tokens": 0,
                    "mean_acc_len": 0.0,
                    "ms_per_step": 0.0,
                    "tokens_per_second": 0.0,
                    "prefill_per_second": 0.0,
                    "text": "",
                    "token_ids": [],
                }
                return
            c_end = min(pf_end, past_len + self.chunk_size)
            c_len = c_end - past_len
            chunk = ids_cpu[:, past_len:c_end]
            bt = self._block_table_for(c_end + 32)
            cs = torch.tensor([past_len], dtype=torch.int32)
            pf_params = {
                "attn_mode": "flash_attn",
                "block_table": bt,
                "cache": self.cache,
                "cache_seqlens": cs,
                "recurrent_states": [self._rs_target],
                # No pinned_staging here: it reuses one host buffer per shape, and chunks are queued without
                # a sync, so the next chunk could overwrite embeddings the GPU has not copied yet
            }
            pf_params.update(self.draft_model.draft_verifier_params)
            self.model.prefill(chunk, pf_params)
            # Update DFlash-2 drafter KV cache from prefill target taps
            self.draft_model.update_kv_from_target(
                target_hidden=pf_params["export_states"],
                cache=self.draft_cache,
                lengths=[c_len],
                params={
                    "block_table": bt,
                    "cache_seqlens": cs,
                    "recurrent_states": [self._rs_draft],
                },
            )
            past_len = c_end

        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t_pf0

        # Pre-seed SparseHead with this prompt's tokens so rewrites/code edits have 100% prompt-token coverage on step 0
        if self.sparse_head is not None:
            self.sparse_head.observe(ids_cpu[0], weight=self.sparse_head.prompt_weight)
            if self.sparse_head.n_active == 0 or self.sparse_head.since_rebuild > 0:
                self.sparse_head._flush()
                self.sparse_head.rebuild()

        # Pre-allocated growing int32 history buffer for spec-tree suffix matching
        copy_index = CopyIndex()
        copy_rounds = 0
        hist_cap = prompt_len + max_new_tokens + 64
        hist_buf = np.empty(hist_cap, dtype=np.int32)
        hist_buf[:pf_end] = ids_cpu[0, :pf_end].numpy()
        hist_len = pf_end
        anchor_id = int(ids_cpu[0, pf_end].item())
        generated: list[int] = []
        decode_buf: list[int] = []
        ent_window: deque[float] = deque(maxlen=8)
        rounds = 0
        accepted_draft = 0
        finish_reason = "length"
        prev_text = ""

        # Incremental decode loop
        t_gen0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            if cancel_event is not None and cancel_event.is_set():
                finish_reason = "cancelled"
                break
            bt = self._block_table_for(past_len + max(self.tree_n, self.copy_n) + 32)
            cs = torch.tensor([past_len], dtype=torch.int32)
            t_round0 = time.perf_counter()

            # 2a. Copied text: a long exact match replaces the draft pass, and a longer one widens the window.
            # One wrong token drops the match to zero, so drafting resumes until the texts line up again.
            tree = None
            if self.copy_n:
                hist_buf[hist_len] = anchor_id
                room = min(max_new_tokens - len(generated), self.cache.max_num_tokens - past_len - 1)
                match, chain = copy_index.propose(hist_buf, hist_len + 1, self.copy_n - 1)
                rows = self.copy_n if match >= 32 else self.tree_n if match >= 16 else 0
                rows = min(rows, room)
                if rows > 1:
                    tree = CopyChain([anchor_id] + chain[: rows - 1])
                    copy_rounds += 1
            drafted = tree is None

            # 2b. Draft pass: DFlash-2 forward -> 15-row lattice -> 16-node fitted tree
            if drafted:
                anc = torch.tensor([[anchor_id]], dtype=torch.long)
                d_params = {
                    "attn_mode": "flash_attn",
                    "block_table": bt,
                    "cache": self.draft_cache,
                    "cache_seqlens": cs,
                    "recurrent_states": [self._rs_draft],
                }
                if self.sparse_head is not None:
                    d_params["sparse_head"] = self.sparse_head.round_flag()
                out_state = self.draft_model.forward(input_ids=anc, params=d_params)
                lat_gpu, top_k_lat = self.draft_model.sample_lattice_from_state(out_state, d_params)

                lat_np = lat_gpu.cpu().numpy()
                cur_ent = (sum(ent_window) / len(ent_window)) if ent_window else 0.3
                tree = self.tree_builder.build(
                    hist_buf[:hist_len],
                    anchor_id,
                    lat_np,
                    top_k_lat,
                    n_nodes=self.tree_n,
                    depth_max=min(15, max_new_tokens - len(generated)),
                    draw=(temperature > 0.0),
                    temp=temperature if temperature > 0.0 else 1.0,
                    entropy=cur_ent,
                )

            # 2c. Target verify pass (single M=16 or M=32 forward!)
            tn = tree.n
            tree_ids = torch.tensor([tree.ids], dtype=torch.long)
            is_linear = all(tree.parents[i] == i - 1 for i in range(1, tn))

            t_params = {
                "attn_mode": "flash_attn",
                "block_table": bt,
                "cache": self.cache,
                "cache_seqlens": cs,
                "recurrent_states": [self._rs_target],
                "pinned_staging": True,
            }
            if not is_linear:
                self._tree_mask_dev[:tn].copy_(torch.tensor(tree.anc_mask, dtype=torch.int32), non_blocking=True)
                self._tree_depths_dev[:tn].copy_(torch.tensor(tree.depths, dtype=torch.int32), non_blocking=True)
                self._pos_ids_dev[0, :tn].copy_(self._tree_depths_dev[:tn])
                self._pos_ids_dev[0, :tn].add_(past_len)
                t_params["position_ids"] = self._pos_ids_dev[:, :tn]
                t_params["tree_mask"] = self._tree_mask_dev[:tn]
                t_params["tree_depths"] = self._tree_depths_dev[:tn]

            t_params.update(self.draft_model.draft_verifier_params)
            logits = self.model.forward(input_ids=tree_ids, params=t_params)

            # 2d. Batched GPU selection (1 sync total!) + lossless tree verification walk on CPU
            logits_v = logits[0, :tn, :self.vocab_size]
            if temperature <= 0.0:
                argm_cpu = torch.argmax(logits_v, dim=-1).cpu().tolist()
                top_vals_np = top_idx_np = None
            elif top_k > 0 and top_k < self.vocab_size:
                x = logits_v.float()
                if temperature != 1.0:
                    x = x / temperature
                tv, ti = torch.topk(x, top_k, dim=-1)
                top_vals_np = tv.cpu().numpy()
                top_idx_np = ti.cpu().numpy()
                argm_cpu = None
            else:
                argm_cpu = top_vals_np = top_idx_np = None

            path: list[int] = []
            emitted: list[int] = []
            hit_stop = False
            v = 0
            while v >= 0:
                path.append(v)
                if argm_cpu is not None:
                    tok = argm_cpu[v]
                elif top_vals_np is not None:
                    d_child = tree.drawn[v]
                    drawn_tok = tree.ids[d_child] if d_child >= 0 else None
                    tok, ent = _sample_node_from_topk_np(
                        top_vals_np[v], top_idx_np[v], top_p,
                        drawn_tok, tree.q_maps[v], self.rng,
                    )
                    ent_window.append(ent)
                else:
                    d_child = tree.drawn[v]
                    drawn_tok = tree.ids[d_child] if d_child >= 0 else None
                    tok, ent = _sample_node_full_vocab(
                        logits_v[v], temperature, top_p,
                        drawn_tok, tree.q_maps[v], self.rng,
                    )
                    ent_window.append(ent)

                emitted.append(tok)
                if tok in stop_ids:
                    hit_stop = True
                    finish_reason = "stop"
                    break
                if len(generated) + len(emitted) >= max_new_tokens:
                    hit_stop = True
                    finish_reason = "length"
                    break
                v = tree.find_child(v, tok)

            k = len(path)
            rounds += 1
            accepted_draft += (k - 1)

            # 2e. Compact KV cache if a non-prefix branch was accepted & rewind target SWA state
            self._compact_tree_kv(past_len, path, tn)
            self._rs_target.rewind(tn - k)

            # 2f. Always update DFlash-2 KV cache so target & draft states stay aligned for prefix caching
            taps = [t[:, path] for t in t_params["export_states"]]
            self.draft_model.update_kv_from_target(
                target_hidden=taps,
                cache=self.draft_cache,
                lengths=[k],
                params={
                    "block_table": bt,
                    "cache_seqlens": cs,
                    "recurrent_states": [self._rs_draft],
                },
            )

            # Advance sequence state
            if self.sparse_head is not None:
                self.sparse_head.observe(torch.tensor(emitted, dtype=torch.long), weight=1.0)
                if drafted:
                    self.sparse_head.note_round(time.perf_counter() - t_round0, max(1, tn - 1), 1)
                self.sparse_head.maintain()
            hist_buf[hist_len] = anchor_id
            hist_len += 1
            if k > 1:
                hist_buf[hist_len : hist_len + k - 1] = emitted[:-1]
                hist_len += k - 1
            anchor_id = emitted[-1]
            past_len += k

            # Emit text delta (excluding EOS token from text; hold incomplete UTF-8 tail bytes cleanly)
            emit_vis = emitted[:-1] if (hit_stop and finish_reason == "stop") else emitted
            generated.extend(emit_vis)
            if emit_vis:
                decode_buf.extend(emit_vis)
                decoded = self.tokenizer.decode(
                    torch.tensor(decode_buf, dtype=torch.long),
                    decode_special_tokens=decode_special_tokens,
                )
                if not hit_stop and decoded.endswith("\ufffd") and len(decode_buf) < 8:
                    delta = ""
                else:
                    delta = decoded
                    decode_buf.clear()
                if delta:
                    prev_text += delta
                    if stop_strings:
                        for ss in stop_strings:
                            idx = prev_text.find(ss)
                            if idx >= 0:
                                cut = len(prev_text) - idx
                                if cut < len(delta):
                                    delta = delta[:-cut]
                                else:
                                    delta = ""
                                prev_text = prev_text[:idx]
                                hit_stop = True
                                finish_reason = "stop"
                                break
                    if delta:
                        yield {"stage": "streaming", "text": delta}

            if hit_stop:
                break

        if decode_buf:
            tail = self.tokenizer.decode(
                torch.tensor(decode_buf, dtype=torch.long),
                decode_special_tokens=decode_special_tokens,
            )
            if tail:
                prev_text += tail
                yield {"stage": "streaming", "text": tail}

        torch.cuda.synchronize()
        t_gen = time.perf_counter() - t_gen0
        # Persist exact committed token prefix [0 .. past_len - 1] for multi-turn reuse
        if self._rs_target.position == past_len and self._rs_draft.position == past_len:
            self._cached_ids = hist_buf[:past_len].tolist()
        new_tokens = len(generated) + (1 if finish_reason == "stop" else 0)
        uncached_pf = max(0, pf_end - cached_prompt_tokens)
        yield {
            "stage": "done",
            "eos": True,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_len,
            "cached_prompt_tokens": cached_prompt_tokens,
            "new_tokens": new_tokens,
            "time_prefill": t_prefill,
            "time_generate": t_gen,
            "rounds": rounds,
            "copy_rounds": copy_rounds,
            "accepted_draft_tokens": accepted_draft,
            "mean_acc_len": new_tokens / max(1, rounds),
            "ms_per_step": (t_gen * 1000.0) / max(1, rounds),
            "tokens_per_second": new_tokens / max(1e-6, t_gen),
            "prefill_per_second": (uncached_pf / max(1e-6, t_prefill)) if uncached_pf > 0 else 0.0,
            "text": prev_text,
            "token_ids": generated,
        }
