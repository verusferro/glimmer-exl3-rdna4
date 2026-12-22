"""Python wrapper around glimmer-turbo's fitted DFlash-2 draft tree builder (libspec_tree.so)."""
from __future__ import annotations
import ctypes
import os
import random
import numpy as np
import torch

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libspec_tree.so")
_lib = None


def _load_lib():
    global _lib
    if _lib is None:
        if not os.path.isfile(_LIB_PATH):
            raise RuntimeError(f"libspec_tree.so not found at {_LIB_PATH}")
        lib = ctypes.CDLL(_LIB_PATH)
        lib.spec_tree_create.restype = ctypes.c_void_p
        lib.spec_tree_destroy.argtypes = [ctypes.c_void_p]
        lib.spec_tree_build.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        lib.spec_tree_build.restype = ctypes.c_int32
        _lib = lib
    return _lib


class DraftTree:
    __slots__ = ("n", "ids", "parents", "depths", "drawn", "q_maps", "children", "anc_mask")

    def __init__(self, n: int, ids, parents, depths, drawn, q_offsets, q_ids, q_probs):
        self.n = n
        self.ids = ids[:n].tolist()
        self.parents = parents[:n].tolist()
        self.depths = depths[:n].tolist()
        self.drawn = drawn[:n].tolist()
        self.q_maps: list[dict[int, float] | None] = [None] * n
        self.children: list[dict[int, int]] = [{} for _ in range(n)]
        # Build ancestor bitmasks: bit j of anc_mask[i] == 1 iff j is an ancestor of i (including i)
        anc = [0] * n
        for i in range(n):
            p = self.parents[i]
            anc[i] = (anc[p] if p >= 0 else 0) | (1 << i)
            if p >= 0:
                self.children[p][self.ids[i]] = i
            if self.drawn[i] >= 0:
                s, e = int(q_offsets[i]), int(q_offsets[i + 1])
                self.q_maps[i] = {int(q_ids[k]): float(q_probs[k]) for k in range(s, e)}
        self.anc_mask = anc

    def find_child(self, v: int, tok_id: int) -> int:
        return self.children[v].get(tok_id, -1)


class SpecTreeBuilder:
    def __init__(self):
        self._lib = _load_lib()
        self._ptr = self._lib.spec_tree_create()
        self._rng = random.Random(0x5EED1234)
        self._max_n = 64
        self._max_q = 64 * 33
        self._out_ids = np.empty(self._max_n, dtype=np.int32)
        self._out_parents = np.empty(self._max_n, dtype=np.int32)
        self._out_depths = np.empty(self._max_n, dtype=np.int32)
        self._out_drawn = np.empty(self._max_n, dtype=np.int32)
        self._out_q_offsets = np.empty(self._max_n + 1, dtype=np.int32)
        self._out_q_ids = np.empty(self._max_q, dtype=np.int32)
        self._out_q_probs = np.empty(self._max_q, dtype=np.float32)

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.spec_tree_destroy(self._ptr)
            self._ptr = None

    def build(
        self,
        hist_i32: np.ndarray,
        id_last: int,
        lattice_f32: np.ndarray,
        top_k: int,
        n_nodes: int = 16,
        depth_max: int = 15,
        draw: bool = True,
        temp: float = 1.0,
        entropy: float = 0.3,
    ) -> DraftTree:
        hist_c = np.ascontiguousarray(hist_i32, dtype=np.int32)
        lat_c = np.ascontiguousarray(lattice_f32, dtype=np.float32)
        n_rows, stride = lat_c.shape
        seed = self._rng.getrandbits(64)
        m = self._lib.spec_tree_build(
            self._ptr,
            hist_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(hist_c.size),
            int(id_last),
            lat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(stride),
            int(n_rows),
            int(top_k),
            int(n_nodes),
            int(depth_max),
            1 if draw else 0,
            float(temp),
            float(entropy),
            ctypes.c_uint64(seed),
            self._out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_parents.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_depths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_drawn.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_q_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._out_q_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._max_q,
        )
        return DraftTree(
            m,
            self._out_ids,
            self._out_parents,
            self._out_depths,
            self._out_drawn,
            self._out_q_offsets,
            self._out_q_ids,
            self._out_q_probs,
        )
