"""
Parity-Augmented Compact Fermionic (PACF) Encodings (d = 2, 100% 2D-Local)
and Generalized Superfast Encoding (GSE) Baselines for 2D Fermi-Hubbard Models.

Includes:
  1. Periodic 2x2 All-XY Local Phase Gauge on Derby-Klassen Compact Encoding
  2. Odd-Intersection Brick-Wall & Z-Tetromino Patches (single-spin PACF, 1.611-1.750 q/mode)
  3. Spin-Shared Bilayer PACF (1.556-1.750 q/spin-orbital, w(U) = 2 exact!)
  4. Open Planar 2D Hardware Chip Bilayer PACF (6x6, ZERO torus wraparound, 1.500 q/so, d = 2 exact!)
  5. Exact Generalized Superfast Encoding (GSE, Setia-Bravyi-Mezzacapo-Whitfield 2019) baselines
     on single-spin periodic, spinful bilayer periodic, and open planar 2D lattices.
"""

from __future__ import annotations
import numpy as np
from symplectic_core import (
    pauli_vec,
    symp_inner,
    in_rowspace_gf2,
    complete_stabilizer_group,
)


# ==============================================================================
# 1. PERIODIC DERBY-KLASSEN & ALL-XY LOCAL PHASE GAUGE
# ==============================================================================

def build_dk_periodic_torus(L: int):
    """Exact Derby-Klassen compact encoding on an even L x L periodic torus (1.500 q/mode, d=1)."""
    assert L % 2 == 0 and L >= 4
    n_modes = L * L
    coord_to_idx = {(r, c): r * L + c for r in range(L) for c in range(L)}
    even_faces = [(r, c) for r in range(L) for c in range(L) if (r + c) % 2 == 0]
    face_to_q = {f: n_modes + idx for idx, f in enumerate(even_faces)}
    n_q = n_modes + len(even_faces)

    V_ops = [pauli_vec(n_q, {j: "Z"}) for j in range(n_modes)]
    E_ops: dict[tuple[int, int], np.ndarray] = {}
    edges_set: set[tuple[int, int]] = set()
    for r in range(L):
        for c in range(L):
            u = coord_to_idx[(r, c)]
            v = coord_to_idx[(r, (c + 1) % L)]
            eh = (min(u, v), max(u, v))
            edges_set.add(eh)
            if (r + c) % 2 == 0:
                fq = face_to_q[(r, c)]
                ops = {u: "X", v: "X", fq: "X"}
            else:
                fq = face_to_q[((r - 1) % L, c)]
                ops = {u: "Y", v: "Y", fq: "X"}
            E_ops[eh] = pauli_vec(n_q, ops)

            v2 = coord_to_idx[((r + 1) % L, c)]
            ev = (min(u, v2), max(u, v2))
            edges_set.add(ev)
            if (r + c) % 2 == 0:
                fq = face_to_q[(r, c)]
                ops = {u: "X", v2: "Y", fq: "Y"}
            else:
                fq = face_to_q[(r, (c - 1) % L)]
                ops = {u: "X", v2: "Y", fq: "Y"}
            E_ops[ev] = pauli_vec(n_q, ops)

    edges = sorted(edges_set)
    S_loc = []
    for r in range(L):
        for c in range(L):
            if (r + c) % 2 == 1:
                p_edges = [
                    (coord_to_idx[(r, c)], coord_to_idx[(r, (c + 1) % L)]),
                    (coord_to_idx[(r, (c + 1) % L)], coord_to_idx[((r + 1) % L, (c + 1) % L)]),
                    (coord_to_idx[((r + 1) % L, (c + 1) % L)], coord_to_idx[((r + 1) % L, c)]),
                    (coord_to_idx[((r + 1) % L, c)], coord_to_idx[(r, c)]),
                ]
                s = np.zeros(2 * n_q, dtype=np.uint8)
                for a, b in p_edges:
                    s ^= E_ops[(min(a, b), max(a, b))]
                S_loc.append(s)

    return n_modes, edges, coord_to_idx, n_q, V_ops, E_ops, S_loc


def build_allxy_dk_torus(L: int):
    """
    Apply single-qubit local phase rotation S_v = sqrt(Z_v) on all odd columns (c % 2 == 1).
    Transforms 100% of horizontal and vertical edges into mixed X_u Y_v / Y_u X_v while keeping
    V_v = Z_v and all white-plaquette stabilizers weight-8.
    """
    n_m, edges, coord_to_idx, nq0, V0, E0, S0_loc = build_dk_periodic_torus(L)
    s_mask = np.zeros(nq0, dtype=np.uint8)
    for r in range(L):
        for c in range(L):
            if c % 2 == 1:
                s_mask[coord_to_idx[(r, c)]] = 1

    def apply_S(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for q in range(nq0):
            if s_mask[q] and out[q]:
                out[nq0 + q] ^= 1
        return out

    V = [apply_S(v) for v in V0]
    E = {e: apply_S(op) for e, op in E0.items()}
    S_loc = [apply_S(s) for s in S0_loc]

    # Assert 100% mixed XY/YX vertex endpoints on every edge
    for (u, v), op in E.items():
        pu = (int(op[u]), int(op[nq0 + u]))
        pv = (int(op[v]), int(op[nq0 + v]))
        assert pu in ((1, 0), (1, 1)) and pv in ((1, 0), (1, 1)) and pu != pv

    S_all = list(S_loc)
    lh = np.zeros(2 * nq0, dtype=np.uint8)
    lv = np.zeros(2 * nq0, dtype=np.uint8)
    for c in range(L):
        a, b = coord_to_idx[(0, c)], coord_to_idx[(0, (c + 1) % L)]
        lh ^= E[(min(a, b), max(a, b))]
    for r in range(L):
        a, b = coord_to_idx[(r, 0)], coord_to_idx[((r + 1) % L, 0)]
        lv ^= E[(min(a, b), max(a, b))]
    for lp in (lh, lv):
        cur = np.array(S_all, dtype=np.uint8)
        if not in_rowspace_gf2(cur, lp) and all(symp_inner(lp, s) == 0 for s in S_all):
            S_all.append(lp)

    return n_m, edges, coord_to_idx, nq0, V, E, S_loc, S_all


# ==============================================================================
# 2. ODD-INTERSECTION PATCH TILINGS & SINGLE-SPIN PACF (d = 2)
# ==============================================================================

def build_ztetromino_patches(L: int) -> list[list[int]]:
    """Periodic Z-tetromino tiling (p = 4) for any even L >= 4."""
    assert L % 2 == 0 and L >= 4
    idx = lambda r, c: (r % L) * L + (c % L)
    patches = []
    for r in range(0, L, 2):
        for c in range(0, L, 2):
            patches.append([idx(r, c), idx(r, c + 1), idx(r + 1, c + 1), idx(r + 1, c + 2)])
    return patches


def build_brickwall_patches(L: int, h: int, w: int, shift: int = 1) -> list[list[int]]:
    """
    Periodic brick-wall tiling of an even L x L torus by h x w rectangles (w >= 3 odd)
    using a proper cycle 3-coloring of band offsets in Z_w so every pair of vertically
    adjacent bands satisfies c_b != c_{b+1} (mod w), strictly capping w_plq_max = 10 for all L.
    """
    assert L % h == 0 and L % w == 0 and w >= 3
    n_bands = L // h
    offsets = [(b % 2) * shift for b in range(n_bands)]
    if n_bands % 2 == 1 and n_bands >= 3:
        offsets[-1] = (2 * shift) % w
    idx = lambda r, c: (r % L) * L + (c % L)
    patches = []
    for band_idx, r0 in enumerate(range(0, L, h)):
        c_off = offsets[band_idx] % L
        for c0 in range(0, L, w):
            patches.append([idx(r0 + dr, c0 + c_off + dc) for dr in range(h) for dc in range(w)])
    assert sorted(v for p in patches for v in p) == list(range(L * L))
    return patches


def build_pacf_1spin_torus(L: int, patches: list[list[int]]):
    """
    Single-spin 100%-local d = 2 Parity-Augmented Compact Fermionic (PACF) code:
      Z_v -> Z_v Z_{a_b},  X_v -> X_v,  Y_v -> Y_v Z_{a_b},
      S_{X, b} = X_{a_b} * prod_{v in P_b} X_v.
    """
    n_m, edges, _, nq0, V0, E0, S0_loc, S0_all = build_allxy_dk_torus(L)
    n_anc = len(patches)
    N = nq0 + n_anc
    v2a = {v: nq0 + bi for bi, p in enumerate(patches) for v in p}

    def enc(v: np.ndarray) -> np.ndarray:
        out = np.zeros(2 * N, dtype=np.uint8)
        out[:nq0] = v[:nq0]
        out[N : N + nq0] = v[nq0:]
        for vert in range(n_m):
            if v[nq0 + vert]:
                out[N + v2a[vert]] ^= 1
        return out

    Vn = [enc(v) for v in V0]
    En = {e: enc(op) for e, op in E0.items()}
    S_plq = [enc(s) for s in S0_loc]
    S_sx = []
    for bi, p in enumerate(patches):
        sx = np.zeros(2 * N, dtype=np.uint8)
        for v in p:
            sx[v] = 1
        sx[nq0 + bi] = 1
        S_sx.append(sx)

    S_loc = S_plq + S_sx
    S_all = [enc(s) for s in S0_all] + S_sx
    face_set = set(range(n_m, nq0))
    return n_m, N, Vn, En, S_loc, S_all, face_set


# ==============================================================================
# 3. SPIN-SHARED BILAYER PACF (d = 2, w(U) = 2 EXACT!)
# ==============================================================================

def build_bilayer_allxy_base(L: int):
    """Two decoupled All-XY Derby-Klassen spin planes (up: 0..nq1-1, down: nq1..2*nq1-1)."""
    nm1, _, _, nq1, V1, E1, Sl1, Sa1 = build_allxy_dk_torus(L)
    nm2 = 2 * nm1
    nq2 = 2 * nq1

    def lift(vec: np.ndarray, plane: int) -> np.ndarray:
        out = np.zeros(2 * nq2, dtype=np.uint8)
        off = plane * nq1
        out[off : off + nq1] = vec[:nq1]
        out[nq2 + off : nq2 + off + nq1] = vec[nq1:]
        return out

    V_bi = [lift(v, 0) for v in V1] + [lift(v, 1) for v in V1]
    E_bi: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), op in E1.items():
        E_bi[(u, v)] = lift(op, 0)
        E_bi[(nm1 + u, nm1 + v)] = lift(op, 1)
    Sl_bi = [lift(s, 0) for s in Sl1] + [lift(s, 1) for s in Sl1]
    Sa_bi = [lift(s, 0) for s in Sa1] + [lift(s, 1) for s in Sa1]
    spin_pairs = [(j, nm1 + j) for j in range(nm1)]
    face_set = set(range(nm1, nq1)) | set(range(nq1 + nm1, nq2))
    return nm1, nq1, nm2, nq2, V_bi, E_bi, Sl_bi, Sa_bi, spin_pairs, face_set


def build_bilayer_spin_shared_pacf(L: int, patches: list[list[int]]):
    """
    Spin-Shared Bilayer PACF (d = 2) sharing 1 ancilla a_b per spatial patch across spin up & down:
      V_{v,up}   -> Z_{v,up} Z_{a_b},    V_{v,dn} -> Z_{v,dn} Z_{a_b}
      V_{v,up} * V_{v,dn} = Z_{v,up} Z_{v,dn}   (weight 2 everywhere; ancilla cancels identically!)
      S_{X, b}   = X_{a_b} * prod_{v in P_b} (X_{v,up} X_{v,dn})
    """
    nm1, nq1, nm2, nq2, V0, E0, Sl0, Sa0, spin_pairs, face_set = build_bilayer_allxy_base(L)
    n_anc = len(patches)
    N = nq2 + n_anc
    v2a = {v: nq2 + bi for bi, p in enumerate(patches) for v in p}

    def enc(vec: np.ndarray) -> np.ndarray:
        out = np.zeros(2 * N, dtype=np.uint8)
        out[:nq2] = vec[:nq2]
        out[N : N + nq2] = vec[nq2:]
        for v in range(nm1):
            a = v2a[v]
            if vec[nq2 + v]:
                out[N + a] ^= 1
            if vec[nq2 + nq1 + v]:
                out[N + a] ^= 1
        return out

    Vn = [enc(v) for v in V0]
    En = {e: enc(op) for e, op in E0.items()}
    S_loc = [enc(s) for s in Sl0]
    S_all = [enc(s) for s in Sa0]
    for bi, p in enumerate(patches):
        sx = np.zeros(2 * N, dtype=np.uint8)
        for v in p:
            sx[v] = 1
            sx[nq1 + v] = 1
        sx[nq2 + bi] = 1
        S_loc.append(sx)
        S_all.append(sx)

    return nm2, N, Vn, En, S_loc, S_all, spin_pairs, face_set


# ==============================================================================
# 4. OPEN PLANAR 2D HARDWARE CHIP (ZERO TORUS WRAPAROUND, 1.500 q/so, d = 2!)
# ==============================================================================

def build_open_planar_allxy_dk(L: int):
    """Open planar L x L All-XY Derby-Klassen lattice (zero periodic wraparound)."""
    n_m = L * L
    c2i = {(r, c): r * L + c for r in range(L) for c in range(L)}
    edges = []
    for r in range(L):
        for c in range(L):
            if c + 1 < L:
                edges.append((c2i[(r, c)], c2i[(r, c + 1)]))
            if r + 1 < L:
                edges.append((c2i[(r, c)], c2i[(r + 1, c)]))
    edges = sorted(edges)

    face_edges: dict[tuple[int, int], list] = {}
    for u, v in edges:
        r1, c1 = divmod(u, L)
        r2, c2 = divmod(v, L)
        if r1 == r2:
            r, c = r1, min(c1, c2)
            f, role = ((r, c), "top") if (r + c) % 2 == 0 else ((r - 1, c), "bottom")
            face_edges.setdefault(f, []).append(((u, v), role, u, v))
        else:
            r, c = min(r1, r2), c1
            f, role = ((r, c), "left") if (r + c) % 2 == 0 else ((r, c - 1), "right")
            face_edges.setdefault(f, []).append(((u, v), role, u, v))

    active_faces = sorted([f for f, el in face_edges.items() if len(el) >= 2])
    f2q = {f: n_m + i for i, f in enumerate(active_faces)}
    nq0 = n_m + len(active_faces)

    V0 = [pauli_vec(nq0, {j: "Z"}) for j in range(n_m)]
    E0: dict[tuple[int, int], np.ndarray] = {}
    for f, el in face_edges.items():
        fq = f2q.get(f, None)
        for e, role, u, v in el:
            if role == "top":
                ops = {u: "X", v: "X"}
            elif role == "bottom":
                ops = {u: "Y", v: "Y"}
            else:
                ops = {u: "X", v: "Y"}
            if fq is not None:
                ops[fq] = "X" if role in ("top", "bottom") else "Y"
            E0[e] = pauli_vec(nq0, ops)

    S_loc = []
    for r in range(L - 1):
        for c in range(L - 1):
            if (r + c) % 2 == 1:
                pe = [
                    (c2i[(r, c)], c2i[(r, c + 1)]),
                    (c2i[(r, c + 1)], c2i[(r + 1, c + 1)]),
                    (c2i[(r + 1, c + 1)], c2i[(r + 1, c)]),
                    (c2i[(r + 1, c)], c2i[(r, c)]),
                ]
                s = np.zeros(2 * nq0, dtype=np.uint8)
                for a, b in pe:
                    s ^= E0[(min(a, b), max(a, b))]
                S_loc.append(s)

    s_mask = np.zeros(nq0, dtype=np.uint8)
    for r in range(L):
        for c in range(L):
            if c % 2 == 1:
                s_mask[c2i[(r, c)]] = 1

    def apply_S(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for q in range(nq0):
            if s_mask[q] and out[q]:
                out[nq0 + q] ^= 1
        return out

    V0 = [apply_S(v) for v in V0]
    E0 = {e: apply_S(op) for e, op in E0.items()}
    S_loc = [apply_S(s) for s in S_loc]
    S_loc = complete_stabilizer_group(nq0, V0, E0, S_loc, fix_global_parity=False)
    return n_m, edges, nq0, V0, E0, S_loc


def build_open_planar_bilayer_pacf(L: int = 6, ph: int = 2, pw: int = 3):
    """
    100% Open Planar Bilayer Spin-Shared PACF (ZERO torus wraparound!).
    Closes the 2 open black-face corners per spin plane via 2-qubit local repetition
    (X_c -> X_c X_{c'}, Z_c Z_{c'} weight-2 local corner stabilizer; +4 qubits total).
    For L=6, (ph, pw)=(2, 3): 108 qubits for 72 spin-orbitals = 1.500 q/so, d = 2 EXACT!
    """
    nm1, _, nq1, V1, E1, Sl1 = build_open_planar_allxy_dk(L)
    Sl1_m = np.array(Sl1, dtype=np.uint8)
    Sl1_om = np.hstack([Sl1_m[:, nq1:], Sl1_m[:, :nq1]])
    corner_verts = sorted(
        {
            q
            for q in range(nm1)
            for ch in ("X", "Y")
            if not np.any((Sl1_om @ pauli_vec(nq1, {q: ch})) & 1)
        }
    )

    patches = [
        [r * L + c for r in range(r0, r0 + ph) for c in range(c0, c0 + pw)]
        for r0 in range(0, L, ph)
        for c0 in range(0, L, pw)
    ]

    nq2 = 2 * nq1
    n_rep = 2 * len(corner_verts)
    n_anc = len(patches)
    N = nq2 + n_rep + n_anc

    rep_map: dict[int, int] = {}
    idx_rep = nq2
    for cv in corner_verts:
        rep_map[cv] = idx_rep
        idx_rep += 1
        rep_map[nq1 + cv] = idx_rep
        idx_rep += 1

    v2a = {v: nq2 + n_rep + bi for bi, p in enumerate(patches) for v in p}

    def lift_enc(vec: np.ndarray, plane: int) -> np.ndarray:
        out = np.zeros(2 * N, dtype=np.uint8)
        off = plane * nq1
        out[off : off + nq1] = vec[:nq1]
        out[N + off : N + off + nq1] = vec[nq1:]
        for cv in corner_verts:
            if vec[cv]:
                out[rep_map[off + cv]] ^= 1
        for v in range(nm1):
            if vec[nq1 + v]:
                out[N + v2a[v]] ^= 1
        return out

    V_bi = [lift_enc(v, 0) for v in V1] + [lift_enc(v, 1) for v in V1]
    E_bi: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), op in E1.items():
        E_bi[(u, v)] = lift_enc(op, 0)
        E_bi[(nm1 + u, nm1 + v)] = lift_enc(op, 1)

    S_loc = [lift_enc(s, 0) for s in Sl1] + [lift_enc(s, 1) for s in Sl1]
    for cq, rq in rep_map.items():
        S_loc.append(pauli_vec(N, {cq: "Z", rq: "Z"}))
    for bi, p in enumerate(patches):
        sx = np.zeros(2 * N, dtype=np.uint8)
        for v in p:
            sx[v] = 1
            sx[nq1 + v] = 1
            if v in rep_map:
                sx[rep_map[v]] = 1
            if (nq1 + v) in rep_map:
                sx[rep_map[nq1 + v]] = 1
        sx[nq2 + n_rep + bi] = 1
        S_loc.append(sx)

    spin_pairs = [(j, nm1 + j) for j in range(nm1)]
    face_set = set(range(nm1, nq1)) | set(range(nq1 + nm1, nq2))
    return 2 * nm1, N, V_bi, E_bi, S_loc, list(S_loc), spin_pairs, face_set


# ==============================================================================
# 5. GENERALIZED SUPERFAST ENCODING (GSE, Setia-Bravyi et al. 2019) BASELINES
# ==============================================================================

def build_gse_1spin_torus(L: int):
    """Exact GSE on a 4-valent L x L periodic torus (2.000 q/mode, w_hop=3, w_plq=8, d=2)."""
    n_modes = L * L
    c2i = {(r, c): r * L + c for r in range(L) for c in range(L)}
    n_q = 2 * n_modes
    base_ports = [
        lambda q0, q1: pauli_vec(n_q, {q0: "X"}),
        lambda q0, q1: pauli_vec(n_q, {q0: "Y"}),
        lambda q0, q1: pauli_vec(n_q, {q0: "Z", q1: "X"}),
        lambda q0, q1: pauli_vec(n_q, {q0: "Z", q1: "Y"}),
        lambda q0, q1: pauli_vec(n_q, {q0: "Z", q1: "Z"}),
    ]
    p_op = lambda j, idx: base_ports[idx](2 * j, 2 * j + 1)

    V_ops = [p_op(j, 4) for j in range(n_modes)]
    E_ops: dict[tuple[int, int], np.ndarray] = {}
    for r in range(L):
        for c in range(L):
            u = c2i[(r, c)]
            vr = c2i[(r, (c + 1) % L)]
            er = (min(u, vr), max(u, vr))
            if er not in E_ops:
                E_ops[er] = p_op(u, 0) ^ p_op(vr, 1)
            vd = c2i[((r + 1) % L, c)]
            ed = (min(u, vd), max(u, vd))
            if ed not in E_ops:
                E_ops[ed] = p_op(u, 2) ^ p_op(vd, 3)

    S_loc = []
    for r in range(L):
        for c in range(L):
            pe = [
                (c2i[(r, c)], c2i[(r, (c + 1) % L)]),
                (c2i[(r, (c + 1) % L)], c2i[((r + 1) % L, (c + 1) % L)]),
                (c2i[((r + 1) % L, (c + 1) % L)], c2i[((r + 1) % L, c)]),
                (c2i[((r + 1) % L, c)], c2i[(r, c)]),
            ]
            s = np.zeros(2 * n_q, dtype=np.uint8)
            for a, b in pe:
                s ^= E_ops[(min(a, b), max(a, b))]
            S_loc.append(s)
    S_loc = S_loc[:-1]  # L^2 - 1 independent local weight-8 plaquettes
    S_all = complete_stabilizer_group(n_q, V_ops, E_ops, S_loc, fix_global_parity=True)
    return n_modes, n_q, V_ops, E_ops, S_loc, S_all


def build_bilayer_gse_torus(L: int):
    """Exact Spinful Bilayer GSE on L x L periodic torus (2.000 q/so, w(U)=4, d=2)."""
    nm1, nq1, V1, E1, Sl1, Sa1 = build_gse_1spin_torus(L)
    nq2 = 2 * nq1

    def lift(vec: np.ndarray, pl: int) -> np.ndarray:
        out = np.zeros(2 * nq2, dtype=np.uint8)
        off = pl * nq1
        out[off : off + nq1] = vec[:nq1]
        out[nq2 + off : nq2 + off + nq1] = vec[nq1:]
        return out

    V_bi = [lift(v, 0) for v in V1] + [lift(v, 1) for v in V1]
    E_bi: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), op in E1.items():
        E_bi[(u, v)] = lift(op, 0)
        E_bi[(nm1 + u, nm1 + v)] = lift(op, 1)
    Sl_bi = [lift(s, 0) for s in Sl1] + [lift(s, 1) for s in Sl1]
    Sa_bi = [lift(s, 0) for s in Sa1] + [lift(s, 1) for s in Sa1]
    spin_pairs = [(j, nm1 + j) for j in range(nm1)]
    return 2 * nm1, nq2, V_bi, E_bi, Sl_bi, Sa_bi, spin_pairs


def build_open_planar_bilayer_gse(L: int = 6):
    """
    Open planar bilayer GSE (2 qubits/site = 2.000 q/so, (L-1)^2 interior plaquettes/plane).
    Note: On an open lattice, degree-2/3 boundary sites in GSE retain unused local ports
    (weight 1-2); only interior plaquette stabilizers are measured here to preserve full 2 q/site
    logical space without reducing boundary sites.
    """
    nm1 = L * L
    c2i = {(r, c): r * L + c for r in range(L) for c in range(L)}
    nq1 = 2 * nm1
    base_ports = [
        lambda q0, q1: pauli_vec(nq1, {q0: "X"}),
        lambda q0, q1: pauli_vec(nq1, {q0: "Y"}),
        lambda q0, q1: pauli_vec(nq1, {q0: "Z", q1: "X"}),
        lambda q0, q1: pauli_vec(nq1, {q0: "Z", q1: "Y"}),
        lambda q0, q1: pauli_vec(nq1, {q0: "Z", q1: "Z"}),
    ]
    p_op = lambda j, idx: base_ports[idx](2 * j, 2 * j + 1)
    V1 = [p_op(j, 4) for j in range(nm1)]
    E1: dict[tuple[int, int], np.ndarray] = {}
    for r in range(L):
        for c in range(L):
            u = c2i[(r, c)]
            if c + 1 < L:
                vr = c2i[(r, c + 1)]
                E1[(u, vr)] = p_op(u, 0) ^ p_op(vr, 1)
            if r + 1 < L:
                vd = c2i[(r + 1, c)]
                E1[(u, vd)] = p_op(u, 2) ^ p_op(vd, 3)

    S1 = []
    for r in range(L - 1):
        for c in range(L - 1):
            pe = [
                (c2i[(r, c)], c2i[(r, c + 1)]),
                (c2i[(r, c + 1)], c2i[(r + 1, c + 1)]),
                (c2i[(r + 1, c + 1)], c2i[(r + 1, c)]),
                (c2i[(r + 1, c)], c2i[(r, c)]),
            ]
            s = np.zeros(2 * nq1, dtype=np.uint8)
            for a, b in pe:
                s ^= E1[(min(a, b), max(a, b))]
            S1.append(s)

    nq2 = 2 * nq1

    def lift(vec: np.ndarray, pl: int) -> np.ndarray:
        out = np.zeros(2 * nq2, dtype=np.uint8)
        off = pl * nq1
        out[off : off + nq1] = vec[:nq1]
        out[nq2 + off : nq2 + off + nq1] = vec[nq1:]
        return out

    V_bi = [lift(v, 0) for v in V1] + [lift(v, 1) for v in V1]
    E_bi: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), op in E1.items():
        E_bi[(u, v)] = lift(op, 0)
        E_bi[(nm1 + u, nm1 + v)] = lift(op, 1)
    Sl_bi = [lift(s, 0) for s in S1] + [lift(s, 1) for s in S1]
    spin_pairs = [(j, nm1 + j) for j in range(nm1)]
    return 2 * nm1, nq2, V_bi, E_bi, Sl_bi, list(Sl_bi), spin_pairs
