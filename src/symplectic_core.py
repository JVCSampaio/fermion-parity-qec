"""
Exact binary symplectic algebra over F_2^{2N} for fermionic-to-qubit stabilizer codes.

Provides:
  - Symplectic Pauli representation [x_0..x_{N-1} | z_0..z_{N-1}] in F_2^{2N}
  - Exact GF(2) RREF, rank, nullspace, rowspace membership, and symplectic commutant
  - Commutant stabilizer completion and canonical symplectic logical pair extraction
  - Exhaustive Majorana / commutation / 1-qubit error detection auditor
"""

from __future__ import annotations
import numpy as np


def pauli_vec(n: int, ops: dict[int, str]) -> np.ndarray:
    """Construct binary symplectic vector in F_2^{2n} from {qubit: 'X'|'Y'|'Z'}."""
    v = np.zeros(2 * n, dtype=np.uint8)
    for q, ch in ops.items():
        if ch in ("X", "Y"):
            v[q] ^= 1
        if ch in ("Z", "Y"):
            v[n + q] ^= 1
    return v


def pauli_weight(v: np.ndarray) -> int:
    """Hamming weight (number of non-identity qubits) of a symplectic Pauli vector."""
    n = len(v) // 2
    return int(np.sum((v[:n] | v[n:]) > 0))


def symp_inner(u: np.ndarray, v: np.ndarray) -> int:
    """Binary symplectic inner product <u, v>_Omega in {0, 1} (1 iff u, v anticommute)."""
    n = len(u) // 2
    return int((np.dot(u[:n], v[n:]) + np.dot(u[n:], v[:n])) & 1)


def gf2_rref(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2)."""
    A = M.copy().astype(np.uint8) & 1
    rows, cols = A.shape
    r = 0
    pivots: list[int] = []
    for c in range(cols):
        piv = -1
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A[:r], pivots


def gf2_rank(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    return gf2_rref(M)[0].shape[0]


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Return basis vectors of {v in F_2^cols : M v = 0 mod 2}."""
    R, pivots = gf2_rref(M)
    cols = M.shape[1]
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        v = np.zeros(cols, dtype=np.uint8)
        v[fc] = 1
        for row_idx, pc in enumerate(pivots):
            if R[row_idx, fc]:
                v[pc] = 1
        basis.append(v)
    return np.array(basis, dtype=np.uint8).reshape(-1, cols)


def symp_commutant(ops_mat: np.ndarray) -> np.ndarray:
    """Basis of all Pauli vectors in F_2^{2n} commuting with every row of ops_mat."""
    n = ops_mat.shape[1] // 2
    omega_ops = np.hstack([ops_mat[:, n:], ops_mat[:, :n]])
    return gf2_nullspace(omega_ops)


def in_rowspace_gf2(M: np.ndarray, vec: np.ndarray) -> bool:
    if M.shape[0] == 0:
        return bool(np.all(vec == 0))
    return gf2_rank(np.vstack([M, vec[None, :]])) == gf2_rank(M)


def complete_stabilizer_group(
    n_q: int,
    V_ops: list[np.ndarray],
    E_ops: dict[tuple[int, int], np.ndarray],
    S_gens: list[np.ndarray],
    fix_global_parity: bool = False,
) -> list[np.ndarray]:
    """Complete commuting gauge stabilizers from the algebraic commutant of {V_ops, E_ops}."""
    all_ops = np.array(V_ops + list(E_ops.values()), dtype=np.uint8)
    comm = symp_commutant(all_ops)
    P_tot = np.zeros(2 * n_q, dtype=np.uint8)
    for v in V_ops:
        P_tot ^= v

    S_list = [s.copy() for s in S_gens if np.any(s)]
    S_mat = (
        np.array(S_list, dtype=np.uint8).reshape(-1, 2 * n_q)
        if S_list
        else np.zeros((0, 2 * n_q), dtype=np.uint8)
    )
    if fix_global_parity and not in_rowspace_gf2(S_mat, P_tot):
        S_list.append(P_tot)
        S_mat = np.array(S_list, dtype=np.uint8)

    if comm.shape[0] > 0:
        cands = [comm[i] for i in range(comm.shape[0])]
        if comm.shape[0] <= 10:
            for i in range(comm.shape[0]):
                for j in range(i + 1, comm.shape[0]):
                    cands.append(comm[i] ^ comm[j])
        cands.sort(key=pauli_weight)
        for c in cands:
            if not np.any(c):
                continue
            if S_mat.shape[0] > 0 and in_rowspace_gf2(S_mat, c):
                continue
            if not fix_global_parity:
                test_S = np.vstack([S_mat, c[None, :]]) if S_mat.shape[0] > 0 else c[None, :]
                if in_rowspace_gf2(test_S, P_tot):
                    continue
            if all(symp_inner(c, S_mat[a]) == 0 for a in range(S_mat.shape[0])):
                S_list.append(c)
                S_mat = np.array(S_list, dtype=np.uint8)

    if len(S_list) > 0:
        S_list.sort(key=pauli_weight)
        indep = []
        for s in S_list:
            cur = (
                np.array(indep, dtype=np.uint8).reshape(-1, 2 * n_q)
                if indep
                else np.zeros((0, 2 * n_q), dtype=np.uint8)
            )
            if not in_rowspace_gf2(cur, s):
                indep.append(s)
        S_list = indep
    return S_list


def extract_complete_logical_pair(
    n_q: int, S_all_mat: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Compute an exact independent stabilizer basis S_ind and canonical conjugate
    logical operator pairs (L_Z, L_X) of length k = n_q - rank(S_all).
    """
    indep_S = []
    cur = np.zeros((0, 2 * n_q), dtype=np.uint8)
    for row in S_all_mat:
        if not in_rowspace_gf2(cur, row):
            indep_S.append(row)
            cur = np.vstack([cur, row[None, :]])
    S_ind = np.array(indep_S, dtype=np.uint8)
    r = S_ind.shape[0]
    k = n_q - r

    C_basis = symp_commutant(S_ind)
    span = S_ind.copy()
    raw = []
    for v in C_basis:
        if not in_rowspace_gf2(span, v):
            raw.append(v.copy())
            span = np.vstack([span, v[None, :]])
    assert len(raw) == 2 * k, f"Expected {2 * k} logical generators, got {len(raw)}"

    L_Z: list[np.ndarray] = []
    L_X: list[np.ndarray] = []
    pool = list(raw)
    while pool:
        u = pool.pop(0)
        p_idx = next(idx for idx, w in enumerate(pool) if symp_inner(u, w) == 1)
        v = pool.pop(p_idx)
        L_Z.append(u)
        L_X.append(v)
        new_pool = []
        for w in pool:
            if symp_inner(w, v) == 1:
                w = w ^ u
            if symp_inner(w, u) == 1:
                w = w ^ v
            new_pool.append(w)
        pool = new_pool

    assert len(L_Z) == k and len(L_X) == k
    for i in range(k):
        for j in range(k):
            assert symp_inner(L_Z[i], L_Z[j]) == 0
            assert symp_inner(L_X[i], L_X[j]) == 0
            assert symp_inner(L_Z[i], L_X[j]) == (1 if i == j else 0)
    return S_ind, L_Z, L_X


def verify_fermionic_algebra_and_d2(
    name: str,
    n_modes: int,
    n_qubits: int,
    V: list[np.ndarray],
    E: dict[tuple[int, int], np.ndarray],
    S_loc: list[np.ndarray],
    S_all: list[np.ndarray],
    spin_pairs: list[tuple[int, int]] | None = None,
) -> dict:
    """
    Exact algebraic certification:
      1. [S_a, S_b] = 0, [V_j, V_k] = 0, [V_j, S_a] = 0, [E_e, S_a] = 0
      2. {E_{ij}, V_k} = 0 iff k in {i, j}; {E_{e1}, E_{e2}} = 0 iff |e1 & e2| == 1
      3. Exhaustive check of all 3 * N_q single-qubit Pauli errors under PURELY LOCAL S_loc
      4. Analytical proof of exact code distance d = 2 when 100% 1Q errors are detected
         and a weight-2 nontrivial logical operator (e.g., V_0 or U_0) exists.
    """
    S_all_mat = np.array(S_all, dtype=np.uint8)
    S_loc_mat = np.array(S_loc, dtype=np.uint8)
    S_all_om = np.hstack([S_all_mat[:, n_qubits:], S_all_mat[:, :n_qubits]])
    S_loc_om = np.hstack([S_loc_mat[:, n_qubits:], S_loc_mat[:, :n_qubits]])

    V_mat = np.array(V, dtype=np.uint8)
    E_keys = list(E.keys())
    E_mat = np.array([E[k] for k in E_keys], dtype=np.uint8)

    # Commutation checks via vectorized GF(2) products
    assert not np.any((S_all_mat.astype(np.int32) @ S_all_om.T.astype(np.int32)) & 1), f"{name}: S anticommute"
    V_om = np.hstack([V_mat[:, n_qubits:], V_mat[:, :n_qubits]])
    assert not np.any((V_mat.astype(np.int32) @ V_om.T.astype(np.int32)) & 1), f"{name}: V anticommute"
    assert not np.any((V_mat.astype(np.int32) @ S_all_om.T.astype(np.int32)) & 1), f"{name}: [V, S] != 0"
    assert not np.any((E_mat.astype(np.int32) @ S_all_om.T.astype(np.int32)) & 1), f"{name}: [E, S] != 0"

    # {E_e, V_k} relation
    ev_comm = (E_mat.astype(np.int32) @ V_om.T.astype(np.int32)) & 1
    ev_exp = np.zeros_like(ev_comm)
    for idx, (i, j) in enumerate(E_keys):
        ev_exp[idx, i] = 1
        ev_exp[idx, j] = 1
    assert np.array_equal(ev_comm, ev_exp), f"{name}: E-V Majorana relation failed"

    # {E_e1, E_e2} relation
    E_om = np.hstack([E_mat[:, n_qubits:], E_mat[:, :n_qubits]])
    ee_comm = (E_mat.astype(np.int32) @ E_om.T.astype(np.int32)) & 1
    ee_exp = np.zeros_like(ee_comm)
    for a, (i1, j1) in enumerate(E_keys):
        s1 = {i1, j1}
        for b in range(a + 1, len(E_keys)):
            i2, j2 = E_keys[b]
            if len(s1 & {i2, j2}) == 1:
                ee_exp[a, b] = 1
                ee_exp[b, a] = 1
    assert np.array_equal(ee_comm, ee_exp), f"{name}: E-E Majorana relation failed"

    k_L = int(n_qubits - gf2_rank(S_all_mat))

    # Exhaustive 1-qubit Pauli error detection under purely local S_loc
    escaped = []
    for q in range(n_qubits):
        for ch in ("X", "Y", "Z"):
            err = pauli_vec(n_qubits, {q: ch})
            if not np.any((S_loc_om @ err) & 1):
                escaped.append(f"{ch}_{q}")
    det_1q_pct = 100.0 * (3 * n_qubits - len(escaped)) / (3.0 * n_qubits)

    hop_w = []
    for (i, j), op in E.items():
        hop_w.append(pauli_weight(op ^ V[j]))
        hop_w.append(pauli_weight(V[i] ^ op))
    v_w = [pauli_weight(v) for v in V]
    u_w = [pauli_weight(V[u] ^ V[d]) for u, d in spin_pairs] if spin_pairs else []
    s_w = [pauli_weight(s) for s in S_loc]

    d_certified = 1
    has_w2_logical = False
    if len(escaped) == 0:
        # 100% 1Q detection -> d >= 2. Verify an explicit weight-2 nontrivial logical witness -> d == 2 exact.
        w2_candidates = [v for v in V if pauli_weight(v) == 2]
        if spin_pairs:
            w2_candidates.extend(
                [V[u] ^ V[d] for u, d in spin_pairs if pauli_weight(V[u] ^ V[d]) == 2]
            )
        has_w2_logical = any(not in_rowspace_gf2(S_all_mat, op) for op in w2_candidates)
        if not has_w2_logical:
            raise AssertionError(
                f"{name}: d >= 2 established (100% 1Q detection), but no weight-2 nontrivial logical witness found."
            )
        d_certified = 2

    return {
        "name": name,
        "n_modes": int(n_modes),
        "n_qubits": int(n_qubits),
        "q_per_mode": round(n_qubits / n_modes, 4),
        "k_logical": k_L,
        "avg_w_hop": round(float(np.mean(hop_w)), 4),
        "max_w_hop": int(np.max(hop_w)),
        "avg_w_V": round(float(np.mean(v_w)), 4),
        "avg_w_U": round(float(np.mean(u_w)), 4) if u_w else None,
        "max_w_U": int(np.max(u_w)) if u_w else None,
        "avg_w_S_local": round(float(np.mean(s_w)), 4),
        "max_w_S_local": int(np.max(s_w)),
        "det_1q_pct": round(det_1q_pct, 3),
        "escaped_1q": escaped,
        "w2_logical_witness_found": bool(has_w2_logical),
        "d_exact": d_certified,
    }
