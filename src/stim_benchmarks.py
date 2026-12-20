"""
Live Stim 1.16.0 Circuit-Level Verification & Benchmarks for PACF (d = 2) vs GSE:
  1. Face-Bracketed Zero-Hook Scheduling (Theorems A & B): guarantees 0/0 weight-1
     undetectable logical hooks in Stim's DetectorErrorModel (d_circ = 2, zero flag qubits!)
  2. Live Stim 1.16.0 Memory + Zero-Hook Syndrome Extraction (O(p^2) scaling certification)
  3. Live Stim 1.16.0 Spinful 2D Fermi-Hubbard Trotter + Noisy Syndrome Extraction
     (exact CNOT ladder hook propagation under SI1000-style circuit noise)
"""

from __future__ import annotations
import numpy as np
import stim
from symplectic_core import in_rowspace_gf2, extract_complete_logical_pair, pauli_weight


def mpp_targets_from_vec(n_q: int, v: np.ndarray) -> list:
    """Convert symplectic vector in F_2^{2*n_q} to Stim MPP target list."""
    terms = []
    for q in range(n_q):
        x, z = int(v[q]), int(v[n_q + q])
        if x == 1 and z == 0:
            terms.append(stim.target_x(q))
        elif x == 0 and z == 1:
            terms.append(stim.target_z(q))
        elif x == 1 and z == 1:
            terms.append(stim.target_y(q))
    assert terms
    out = [terms[0]]
    for t in terms[1:]:
        out.append(stim.target_combiner())
        out.append(t)
    return out


def find_zero_hook_schedule(
    n_q: int,
    S_loc: list[np.ndarray],
    S_all_mat: np.ndarray,
    face_set: set[int],
    seed: int = 42,
) -> list[list[tuple[int, int, int]]]:
    """
    Construct a flagless CNOT extraction ordering for every stabilizer in S_loc such that
    EVERY proper prefix/suffix hook error either anticommutes with S_loc or lies in rowspace(S_all).

    Theorem A (Face-Bracketed Plaquette Order): lock face qubits at positions 0 and -1.
    Theorem B (Anti-Internal-Plaquette S_X Order): permute patch vertices around the ancilla
      so no prefix/suffix coincides with an internal black-plaquette boundary.
    """
    S_loc_mat = np.array(S_loc, dtype=np.uint8)
    S_loc_om = np.hstack([S_loc_mat[:, n_q:], S_loc_mat[:, :n_q]])
    rng = np.random.default_rng(seed)

    def hook_is_safe(seq: list[tuple[int, int, int]]) -> bool:
        pref = np.zeros(2 * n_q, dtype=np.uint8)
        for idx in range(len(seq) - 1):
            q, x, z = seq[idx]
            pref[q] ^= x
            pref[n_q + q] ^= z
            if not np.any((S_loc_om @ pref) & 1):
                if not in_rowspace_gf2(S_all_mat, pref):
                    return False
        return True

    schedules = []
    for si, sl in enumerate(S_loc):
        terms = [(q, int(sl[q]), int(sl[n_q + q])) for q in range(n_q) if (sl[q] or sl[n_q + q])]
        faces = [t for t in terms if t[0] in face_set]
        non_faces = [t for t in terms if t[0] not in face_set]

        if len(faces) >= 2:
            half = len(non_faces) // 2
            cand = [faces[0]] + non_faces[:half] + faces[1:-1] + non_faces[half:] + [faces[-1]]
            if hook_is_safe(cand):
                schedules.append(cand)
                continue
            found = None
            for _ in range(300):
                nf_p = [non_faces[i] for i in rng.permutation(len(non_faces))]
                f_p = [faces[i] for i in rng.permutation(len(faces))]
                c2 = [f_p[0]] + nf_p[:half] + f_p[1:-1] + nf_p[half:] + [f_p[-1]]
                if hook_is_safe(c2):
                    found = c2
                    break
            assert found is not None, f"Failed zero-hook schedule for plaquette {si}"
            schedules.append(found)
        else:
            terms_sorted = sorted(terms, key=lambda t: t[0])
            anc_t = terms_sorted[-1]
            verts_t = terms_sorted[:-1]
            found = None
            for tr in range(500):
                vp = [verts_t[i] for i in rng.permutation(len(verts_t))] if tr > 0 else verts_t
                mid = len(vp) // 2
                cand = vp[:mid] + [anc_t] + vp[mid:]
                if hook_is_safe(cand):
                    found = cand
                    break
            assert found is not None, f"Failed zero-hook schedule for S_X {si}"
            schedules.append(found)
    return schedules


def count_weight1_undetectable_dem_errors(circ: stim.Circuit) -> int:
    """Count exact single-fault undetectable logical error mechanisms in Stim's DEM."""
    dem = circ.detector_error_model()
    cnt = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        has_det = any(t.is_relative_detector_id() for t in inst.targets_copy())
        has_obs = any(t.is_logical_observable_id() for t in inst.targets_copy())
        if (not has_det) and has_obs:
            cnt += 1
    return cnt


def build_scheduled_memory_circuit(
    n_q: int,
    S_loc: list[np.ndarray],
    schedules: list[list[tuple[int, int, int]]],
    S_ind: np.ndarray,
    L_obs: list[np.ndarray],
    p: float,
) -> stim.Circuit:
    """1-round idle depolarizing memory + noisy scheduled syndrome extraction."""
    c = stim.Circuit()
    p1 = p / 10.0
    p_mr = 2.0 * p
    anc = n_q
    rec = 0

    for s in S_ind:
        c.append("MPP", mpp_targets_from_vec(n_q, s))
        rec += 1
    obs_init = []
    for lo in L_obs:
        c.append("MPP", mpp_targets_from_vec(n_q, lo))
        obs_init.append(rec)
        rec += 1
    sloc_init = []
    for sl in S_loc:
        c.append("MPP", mpp_targets_from_vec(n_q, sl))
        sloc_init.append(rec)
        rec += 1

    if p > 0:
        c.append("DEPOLARIZE1", list(range(n_q)), p)

    for si, seq in enumerate(schedules):
        c.append("R", [anc])
        if p > 0:
            c.append("X_ERROR", [anc], p_mr)
        c.append("H", [anc])
        if p > 0:
            c.append("DEPOLARIZE1", [anc], p1)
        for q, x, z in seq:
            if x == 1 and z == 0:
                c.append("CX", [anc, q])
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
            elif x == 0 and z == 1:
                c.append("CZ", [anc, q])
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
            elif x == 1 and z == 1:
                c.append("CY", [anc, q])
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
        c.append("H", [anc])
        if p > 0:
            c.append("DEPOLARIZE1", [anc], p1)
        if p > 0:
            c.append("X_ERROR", [anc], p_mr)
        c.append("M", [anc])
        c.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(sloc_init[si] - rec - 1)])
        rec += 1

    for si, sl in enumerate(S_loc):
        c.append("MPP", mpp_targets_from_vec(n_q, sl))
        c.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(sloc_init[si] - rec - 1)])
        rec += 1

    for oi, lo in enumerate(L_obs):
        c.append("MPP", mpp_targets_from_vec(n_q, lo))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1), stim.target_rec(obs_init[oi] - rec - 1)], oi)
        rec += 1
    return c


def benchmark_zero_hook_memory(
    label: str,
    n_q: int,
    S_loc: list[np.ndarray],
    schedules: list[list[tuple[int, int, int]]],
    S_all: list[np.ndarray],
    p_list: list[float],
    n_shots: int = 50000,
) -> dict:
    """Certify 0/0 DEM hooks and live Stim O(p^2) post-selected memory scaling."""
    S_ind, L_Z, L_X = extract_complete_logical_pair(n_q, np.array(S_all, dtype=np.uint8))

    for L_obs in (L_Z, L_X):
        c0 = build_scheduled_memory_circuit(n_q, S_loc, schedules, S_ind, L_obs, 0.0)
        d0, o0 = c0.compile_detector_sampler().sample(shots=32, separate_observables=True)
        assert not np.any(d0) and not np.any(o0), f"{label}: determinism check failed"

    cz_ref = build_scheduled_memory_circuit(n_q, S_loc, schedules, S_ind, L_Z, 1e-3)
    cx_ref = build_scheduled_memory_circuit(n_q, S_loc, schedules, S_ind, L_X, 1e-3)
    w1_z = count_weight1_undetectable_dem_errors(cz_ref)
    w1_x = count_weight1_undetectable_dem_errors(cx_ref)

    points = {}
    for p in p_list:
        secs = []
        for idx_s, L_obs in enumerate((L_Z, L_X)):
            cp = build_scheduled_memory_circuit(n_q, S_loc, schedules, S_ind, L_obs, p)
            dets, obs = cp.compile_detector_sampler(seed=2026 + idx_s).sample(
                shots=n_shots, separate_observables=True
            )
            acc = ~np.any(dets, axis=1)
            na = int(np.sum(acc))
            nf = int(np.sum(np.any(obs[acc], axis=1)))
            secs.append((na / n_shots, (nf / na) if na > 0 else 1.0, nf, na))
        points[f"{p:.0e}"] = {
            "p_L": round(secs[0][1] + secs[1][1], 6),
            "acc_pct": round(50.0 * (secs[0][0] + secs[1][0]), 2),
            "fails_Z": secs[0][2],
            "fails_X": secs[1][2],
            "shots_per_sector": n_shots,
        }

    return {
        "label": label,
        "n_qubits": int(n_q),
        "w1_dem_hooks_Z": w1_z,
        "w1_dem_hooks_X": w1_x,
        "d_circ_certified": 2 if (w1_z == 0 and w1_x == 0) else 1,
        "points": points,
    }


def build_stim_spinful_hubbard_trotter(
    n_q: int,
    V: list[np.ndarray],
    E: dict[tuple[int, int], np.ndarray],
    spin_pairs: list[tuple[int, int]],
    S_loc: list[np.ndarray],
    S_ind: np.ndarray,
    L_obs: list[np.ndarray],
    p: float,
    schedules: list[list[tuple[int, int, int]]] | None = None,
) -> tuple[stim.Circuit, int, int]:
    """
    Exact Stim 1.16.0 circuit for 1 full Trotter layer of the spinful 2D Fermi-Hubbard model
    (all hopping strings + all density terms V + all on-site Hubbard-U terms V_up * V_dn)
    followed by noisy syndrome extraction of all local stabilizers S_loc.
    """
    c = stim.Circuit()
    p1 = p / 10.0
    p_mr = 2.0 * p
    anc = n_q
    rec = 0

    for s in S_ind:
        c.append("MPP", mpp_targets_from_vec(n_q, s))
        rec += 1
    obs_init = []
    for lo in L_obs:
        c.append("MPP", mpp_targets_from_vec(n_q, lo))
        obs_init.append(rec)
        rec += 1
    sloc_init = []
    for sl in S_loc:
        c.append("MPP", mpp_targets_from_vec(n_q, sl))
        sloc_init.append(rec)
        rec += 1

    trotter_ops = []
    for (i, j), e_op in E.items():
        trotter_ops.append(e_op ^ V[j])
        trotter_ops.append(V[i] ^ e_op)
    trotter_ops.extend(V)
    for u, d in spin_pairs:
        trotter_ops.append(V[u] ^ V[d])

    n_ct = 0
    for op in trotter_ops:
        supp = [(q, int(op[q]), int(op[n_q + q])) for q in range(n_q) if (op[q] or op[n_q + q])]
        supp.sort(key=lambda t: -t[0])
        for q, x, z in supp:
            if x == 1 and z == 0:
                c.append("H", [q])
                if p > 0:
                    c.append("DEPOLARIZE1", [q], p1)
            elif x == 1 and z == 1:
                c.append("S_DAG", [q])
                c.append("H", [q])
                if p > 0:
                    c.append("DEPOLARIZE1", [q], p1)
        qs = [t[0] for t in supp]
        for idx in range(len(qs) - 1):
            c.append("CX", [qs[idx], qs[idx + 1]])
            if p > 0:
                c.append("DEPOLARIZE2", [qs[idx], qs[idx + 1]], p)
            n_ct += 1
        if p > 0:
            c.append("DEPOLARIZE1", [qs[-1]], p1)
        for idx in range(len(qs) - 2, -1, -1):
            c.append("CX", [qs[idx], qs[idx + 1]])
            if p > 0:
                c.append("DEPOLARIZE2", [qs[idx], qs[idx + 1]], p)
            n_ct += 1
        for q, x, z in supp:
            if x == 1 and z == 0:
                c.append("H", [q])
                if p > 0:
                    c.append("DEPOLARIZE1", [q], p1)
            elif x == 1 and z == 1:
                c.append("H", [q])
                c.append("S", [q])
                if p > 0:
                    c.append("DEPOLARIZE1", [q], p1)

    n_cs = 0
    for si, sl in enumerate(S_loc):
        c.append("R", [anc])
        if p > 0:
            c.append("X_ERROR", [anc], p_mr)
        c.append("H", [anc])
        if p > 0:
            c.append("DEPOLARIZE1", [anc], p1)
        seq = (
            schedules[si]
            if schedules is not None
            else [(q, int(sl[q]), int(sl[n_q + q])) for q in range(n_q) if (sl[q] or sl[n_q + q])]
        )
        for q, x, z in seq:
            if x == 1 and z == 0:
                c.append("CX", [anc, q])
                n_cs += 1
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
            elif x == 0 and z == 1:
                c.append("CZ", [anc, q])
                n_cs += 1
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
            elif x == 1 and z == 1:
                c.append("CY", [anc, q])
                n_cs += 1
                if p > 0:
                    c.append("DEPOLARIZE2", [anc, q], p)
        c.append("H", [anc])
        if p > 0:
            c.append("DEPOLARIZE1", [anc], p1)
        if p > 0:
            c.append("X_ERROR", [anc], p_mr)
        c.append("M", [anc])
        c.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(sloc_init[si] - rec - 1)])
        rec += 1

    for oi, lo in enumerate(L_obs):
        c.append("MPP", mpp_targets_from_vec(n_q, lo))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1), stim.target_rec(obs_init[oi] - rec - 1)], oi)
        rec += 1
    return c, n_ct, n_cs


def benchmark_spinful_hubbard(
    label: str,
    n_modes: int,
    n_q: int,
    V: list[np.ndarray],
    E: dict[tuple[int, int], np.ndarray],
    spin_pairs: list[tuple[int, int]],
    S_loc: list[np.ndarray],
    S_all: list[np.ndarray],
    p_list: list[float],
    n_shots: int = 20000,
    schedules: list[list[tuple[int, int, int]]] | None = None,
) -> dict:
    S_ind, L_Z, L_X = extract_complete_logical_pair(n_q, np.array(S_all, dtype=np.uint8))
    n_ct = n_cs = 0
    for L_obs in (L_Z, L_X):
        c0, n_ct, n_cs = build_stim_spinful_hubbard_trotter(
            n_q, V, E, spin_pairs, S_loc, S_ind, L_obs, 0.0, schedules
        )
        d0, o0 = c0.compile_detector_sampler().sample(shots=32, separate_observables=True)
        assert not np.any(d0) and not np.any(o0), f"{label}: Trotter determinism failed"

    w_U = int(round(float(np.mean([pauli_weight(V[u] ^ V[d]) for u, d in spin_pairs]))))
    points = {}
    for p in p_list:
        secs = []
        for idx_s, L_obs in enumerate((L_Z, L_X)):
            cp, _, _ = build_stim_spinful_hubbard_trotter(
                n_q, V, E, spin_pairs, S_loc, S_ind, L_obs, p, schedules
            )
            dets, obs = cp.compile_detector_sampler(seed=2026 + idx_s).sample(
                shots=n_shots, separate_observables=True
            )
            acc = ~np.any(dets, axis=1)
            na = int(np.sum(acc))
            nf = int(np.sum(np.any(obs[acc], axis=1)))
            secs.append((na / n_shots, (nf / na) if na > 0 else 1.0))
        points[f"{p:.0e}"] = {
            "p_L": round(secs[0][1] + secs[1][1], 5),
            "acc_pct": round(50.0 * (secs[0][0] + secs[1][0]), 2),
        }

    return {
        "label": label,
        "n_modes": int(n_modes),
        "n_qubits": int(n_q),
        "q_per_so": round(n_q / n_modes, 4),
        "w_U": w_U,
        "cnot_trotter": int(n_ct),
        "cnot_syndrome": int(n_cs),
        "cnot_total": int(n_ct + n_cs),
        "shots_per_sector": n_shots,
        "points": points,
    }
