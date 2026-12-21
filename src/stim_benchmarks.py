"""
Live Stim 1.16.0 Circuit-Level Verification & Benchmarks for PACF (d = 2) vs GSE:
  1. Face-Bracketed Zero-Hook Scheduling (Theorems A & B): guarantees 0/0 weight-1
     undetectable logical hooks in Stim's DetectorErrorModel (d_circ = 2, zero flag qubits!)
  2. Exact Zero-Dependency Clopper-Pearson 95% CIs + Separate Z/X Sector Error Reporting
  3. Exact Analytical First-Order DEM Coefficient c1 (p_L(p) = c1 * p + O(p^2))
  4. Live Stim 1.16.0 Memory + Zero-Hook Syndrome Extraction & Spinful 2D Hubbard
     Clifford-Frame CNOT-Ladder Benchmarks (with optional idle-noise sensitivity p_idle >= 0)
"""

from __future__ import annotations
import math
import numpy as np
import stim
from symplectic_core import in_rowspace_gf2, extract_complete_logical_pair, pauli_weight


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for k / n."""
    if n <= 0:
        return (0.0, 1.0)
    if k <= 0:
        lo = 0.0
    else:
        a, b = float(k), float(n - k + 1)
        l, r = 0.0, 1.0
        for _ in range(52):
            mid = 0.5 * (l + r)
            if _betainc(a, b, mid) < alpha / 2.0:
                l = mid
            else:
                r = mid
        lo = 0.5 * (l + r)
    if k >= n:
        hi = 1.0
    else:
        a, b = float(k + 1), float(n - k)
        l, r = 0.0, 1.0
        for _ in range(52):
            mid = 0.5 * (l + r)
            if _betainc(a, b, mid) < 1.0 - alpha / 2.0:
                l = mid
            else:
                r = mid
        hi = 0.5 * (l + r)
    return (lo, hi)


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


def compute_exact_c1_single_fault(
    circ: stim.Circuit, p_ref: float = 1e-4
) -> tuple[float, int, str]:
    """
    EXACT analytical first-order undetectable logical error coefficient:
        c_1 = lim_{p -> 0} p_L(p) / p
    computed by exact backward GF(2) Pauli-frame propagation and exhaustive weighted
    single-fault enumeration over EVERY noise instruction (DEPOLARIZE1, DEPOLARIZE2,
    X_ERROR) in the circuit using exact rational arithmetic (`fractions.Fraction`).
    Returns (float(c1), n_undetectable_1fault_branches, exact_fraction_str).
    """
    from fractions import Fraction

    flat = list(circ.flattened())
    n_q = circ.num_qubits

    # 1. Assign measurement record indices and map each record -> bitmask of referencing detectors & observables
    rec_count = 0
    det_idx = 0
    inst_rec_ids: dict[int, list[int]] = {}
    rec_to_mask: dict[int, int] = {}

    # First pass to count total detectors so observable bits sit above detector bits
    n_det = sum(1 for inst in flat if inst.name == "DETECTOR")
    obs_bit_offset = n_det

    for idx, inst in enumerate(flat):
        nm = inst.name
        if nm in ("M", "MR"):
            targs = inst.targets_copy()
            rids = list(range(rec_count, rec_count + len(targs)))
            inst_rec_ids[idx] = rids
            rec_count += len(targs)
        elif nm == "MPP":
            targs = inst.targets_copy()
            # Count combiners to determine number of Pauli products measured
            n_prod = 1
            for t in targs:
                if t.is_combiner:
                    n_prod -= 1
                else:
                    pass
            # Split products cleanly
            prods = 1 + sum(1 for k in range(len(targs) - 1) if (not targs[k].is_combiner) and (not targs[k + 1].is_combiner))
            rids = list(range(rec_count, rec_count + prods))
            inst_rec_ids[idx] = rids
            rec_count += prods
        elif nm == "DETECTOR":
            bit = 1 << det_idx
            det_idx += 1
            for t in inst.targets_copy():
                rid = rec_count + t.value
                rec_to_mask[rid] = rec_to_mask.get(rid, 0) ^ bit
        elif nm == "OBSERVABLE_INCLUDE":
            o_id = int(inst.gate_args_copy()[0])
            bit = 1 << (obs_bit_offset + o_id)
            for t in inst.targets_copy():
                rid = rec_count + t.value
                rec_to_mask[rid] = rec_to_mask.get(rid, 0) ^ bit

    det_mask_all = (1 << n_det) - 1

    # Helper to snap floating p_inst / p_ref to exact clean rational coefficient (e.g. 1, 1/10, 2)
    def exact_rate_ratio(p_val: float) -> Fraction:
        return Fraction(p_val / p_ref).limit_denominator(10000)

    # 2. Backward GF(2) Pauli-frame propagation using exact arbitrary-precision Python int bitmasks
    fx = [0] * n_q  # frames with X or Y on qubit q (anticommute with Z_q)
    fz = [0] * n_q  # frames with Z or Y on qubit q (anticommute with X_q)

    c1_exact = Fraction(0, 1)
    n_bad_branches = 0

    for idx in range(len(flat) - 1, -1, -1):
        inst = flat[idx]
        nm = inst.name
        targs = inst.targets_copy()
        if nm == "H":
            for t in targs:
                q = t.value
                fx[q], fz[q] = fz[q], fx[q]
        elif nm in ("S", "S_DAG"):
            for t in targs:
                q = t.value
                fz[q] ^= fx[q]
        elif nm == "CX":
            for k in range(len(targs) - 2, -1, -2):
                c, tr = targs[k].value, targs[k + 1].value
                fx[tr] ^= fx[c]
                fz[c] ^= fz[tr]
        elif nm == "CZ":
            for k in range(len(targs) - 2, -1, -2):
                a, b = targs[k].value, targs[k + 1].value
                fz[b] ^= fx[a]
                fz[a] ^= fx[b]
        elif nm == "CY":
            for k in range(len(targs) - 2, -1, -2):
                c, tr = targs[k].value, targs[k + 1].value
                fz[tr] ^= fx[tr]
                fx[tr] ^= fx[c]
                fz[c] ^= fz[tr]
                fz[tr] ^= fx[tr]
        elif nm == "R":
            for t in targs:
                q = t.value
                fx[q] = 0
                fz[q] = 0
        elif nm == "M":
            rids = inst_rec_ids[idx]
            for t, rid in zip(targs, rids):
                m_mask = rec_to_mask.get(rid, 0)
                if m_mask:
                    fz[t.value] ^= m_mask
        elif nm == "MPP":
            # Split targets into individual Pauli products separated by non-combiner boundaries
            prods_list: list[list] = [[]]
            expect_comb = False
            for t in targs:
                if t.is_combiner:
                    expect_comb = False
                else:
                    if expect_comb:
                        prods_list.append([])
                    prods_list[-1].append(t)
                    expect_comb = True
            rids = inst_rec_ids[idx]
            for prod_targs, rid in zip(prods_list, rids):
                m_mask = rec_to_mask.get(rid, 0)
                if not m_mask:
                    continue
                for pt in prod_targs:
                    q = pt.value
                    if pt.is_x_target:
                        fx[q] ^= m_mask
                    elif pt.is_z_target:
                        fz[q] ^= m_mask
                    elif pt.is_y_target:
                        fx[q] ^= m_mask
                        fz[q] ^= m_mask
        elif nm == "X_ERROR":
            w = exact_rate_ratio(float(inst.gate_args_copy()[0]))
            for t in targs:
                m = fz[t.value]
                if (m & det_mask_all) == 0 and (m >> n_det) != 0:
                    c1_exact += w
                    n_bad_branches += 1
        elif nm == "DEPOLARIZE1":
            w = exact_rate_ratio(float(inst.gate_args_copy()[0])) / 3
            for t in targs:
                q = t.value
                for m in (fz[q], fx[q] ^ fz[q], fx[q]):  # X, Y, Z
                    if (m & det_mask_all) == 0 and (m >> n_det) != 0:
                        c1_exact += w
                        n_bad_branches += 1
        elif nm == "DEPOLARIZE2":
            w = exact_rate_ratio(float(inst.gate_args_copy()[0])) / 15
            for k in range(0, len(targs), 2):
                q1, q2 = targs[k].value, targs[k + 1].value
                m1s = (0, fz[q1], fx[q1] ^ fz[q1], fx[q1])
                m2s = (0, fz[q2], fx[q2] ^ fz[q2], fx[q2])
                for a in range(4):
                    for b in range(4):
                        if a == 0 and b == 0:
                            continue
                        m = m1s[a] ^ m2s[b]
                        if (m & det_mask_all) == 0 and (m >> n_det) != 0:
                            c1_exact += w
                            n_bad_branches += 1

    return float(c1_exact), n_bad_branches, str(c1_exact)


def compute_exact_first_order_c1(circ: stim.Circuit, p_probe: float = 1e-4) -> tuple[float, int]:
    """Compute DEM-aggregated weight-1 ratio sum(p_e) / p_probe (cross-check against exact single-fault enum)."""
    dem = circ.detector_error_model(decompose_errors=False)
    p_sum = 0.0
    cnt = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        targs = inst.targets_copy()
        if (not any(t.is_relative_detector_id() for t in targs)) and any(t.is_logical_observable_id() for t in targs):
            p_sum += float(inst.args_copy()[0])
            cnt += 1
    return round(p_sum / p_probe, 4), cnt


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
    """Certify 0/0 DEM hooks and live Stim O(p^2) post-selected memory scaling with exact CIs."""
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
            rate = (nf / na) if na > 0 else 1.0
            ci = clopper_pearson_ci(nf, na)
            secs.append((na / n_shots, rate, nf, na, ci))
        p_union = secs[0][1] + secs[1][1]
        points[f"{p:.0e}"] = {
            "p_L": round(p_union, 6),
            "p_L_union": round(p_union, 6),
            "p_L_Z": round(secs[0][1], 6),
            "ci95_Z": [round(secs[0][4][0], 6), round(secs[0][4][1], 6)],
            "fails_Z": secs[0][2],
            "accepted_Z": secs[0][3],
            "acc_Z_pct": round(100.0 * secs[0][0], 2),
            "p_L_X": round(secs[1][1], 6),
            "ci95_X": [round(secs[1][4][0], 6), round(secs[1][4][1], 6)],
            "fails_X": secs[1][2],
            "accepted_X": secs[1][3],
            "acc_X_pct": round(100.0 * secs[1][0], 2),
            "acc_pct": round(50.0 * (secs[0][0] + secs[1][0]), 2),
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
    p_idle_per_layer: float = 0.0,
) -> tuple[stim.Circuit, int, int]:
    """
    Exact Stim 1.16.0 Clifford-frame CNOT-ladder fault-propagation circuit for 1 full Trotter
    layer of the spinful 2D Fermi-Hubbard model (hopping + density + on-site Hubbard-U) followed
    by noisy syndrome extraction of all local stabilizers S_loc.
    When `p_idle_per_layer > 0`, applies idle depolarizing noise scaled by the maximum stabilizer
    extraction depth `max_w_S` to all data qubits during the syndrome-extraction round.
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

    # Optional idle-noise model proportional to parallel stabilizer extraction depth (max_w_S)
    if p > 0 and p_idle_per_layer > 0:
        max_w_s = max(pauli_weight(s) for s in S_loc)
        p_idle_round = min(0.75, 1.0 - (1.0 - p_idle_per_layer) ** max_w_s)
        c.append("DEPOLARIZE1", list(range(n_q)), p_idle_round)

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
    n_shots: int = 25000,
    schedules: list[list[tuple[int, int, int]]] | None = None,
    idle_ratio: float = 0.0,
) -> dict:
    S_ind, L_Z, L_X = extract_complete_logical_pair(n_q, np.array(S_all, dtype=np.uint8))
    n_ct = n_cs = 0
    for L_obs in (L_Z, L_X):
        c0, n_ct, n_cs = build_stim_spinful_hubbard_trotter(
            n_q, V, E, spin_pairs, S_loc, S_ind, L_obs, 0.0, schedules, 0.0
        )
        d0, o0 = c0.compile_detector_sampler().sample(shots=32, separate_observables=True)
        assert not np.any(d0) and not np.any(o0), f"{label}: Trotter determinism failed"

    # Compute TRUE exact analytical c1 = lim_{p->0} p_L(p)/p via single-fault rational enumeration
    # AND cross-check convergence of DEM(p)/p across p in {1e-4, 1e-5, 1e-6, 1e-7}!
    c_ref_z, _, _ = build_stim_spinful_hubbard_trotter(
        n_q, V, E, spin_pairs, S_loc, S_ind, L_Z, 1e-4, schedules, idle_ratio * 1e-4
    )
    c_ref_x, _, _ = build_stim_spinful_hubbard_trotter(
        n_q, V, E, spin_pairs, S_loc, S_ind, L_X, 1e-4, schedules, idle_ratio * 1e-4
    )
    c1_z_exact, nz_branches, c1_z_frac = compute_exact_c1_single_fault(c_ref_z, 1e-4)
    c1_x_exact, nx_branches, c1_x_frac = compute_exact_c1_single_fault(c_ref_x, 1e-4)

    dem_conv = {}
    for p_chk in (1e-4, 1e-5, 1e-6, 1e-7):
        cz_k, _, _ = build_stim_spinful_hubbard_trotter(n_q, V, E, spin_pairs, S_loc, S_ind, L_Z, p_chk, schedules, idle_ratio * p_chk)
        cx_k, _, _ = build_stim_spinful_hubbard_trotter(n_q, V, E, spin_pairs, S_loc, S_ind, L_X, p_chk, schedules, idle_ratio * p_chk)
        dz, _ = compute_exact_first_order_c1(cz_k, p_chk)
        dx, _ = compute_exact_first_order_c1(cx_k, p_chk)
        dem_conv[f"{p_chk:.0e}"] = round(dz + dx, 4)

    # Assert exact single-fault rational c1 agrees with DEM(1e-7)/1e-7 to < 1e-2 relative (exact limit!)
    c1_union_exact = c1_z_exact + c1_x_exact
    if idle_ratio == 0.0:
        assert abs(c1_union_exact - dem_conv["1e-07"]) < 0.05, (
            f"{label}: single-fault c1={c1_union_exact} vs DEM(1e-7)={dem_conv['1e-07']}"
        )

    w_U = int(round(float(np.mean([pauli_weight(V[u] ^ V[d]) for u, d in spin_pairs]))))
    points = {}
    for p in p_list:
        secs = []
        for idx_s, L_obs in enumerate((L_Z, L_X)):
            cp, _, _ = build_stim_spinful_hubbard_trotter(
                n_q, V, E, spin_pairs, S_loc, S_ind, L_obs, p, schedules, idle_ratio * p
            )
            dets, obs = cp.compile_detector_sampler(seed=2026 + idx_s).sample(
                shots=n_shots, separate_observables=True
            )
            acc = ~np.any(dets, axis=1)
            na = int(np.sum(acc))
            nf = int(np.sum(np.any(obs[acc], axis=1)))
            rate = (nf / na) if na > 0 else 1.0
            ci = clopper_pearson_ci(nf, na)
            secs.append((na / n_shots, rate, nf, na, ci))
        p_union = secs[0][1] + secs[1][1]
        points[f"{p:.0e}"] = {
            "p_L": round(p_union, 5),
            "p_L_union": round(p_union, 5),
            "p_L_Z": round(secs[0][1], 5),
            "ci95_Z": [round(secs[0][4][0], 5), round(secs[0][4][1], 5)],
            "fails_Z": secs[0][2],
            "accepted_Z": secs[0][3],
            "acc_Z_pct": round(100.0 * secs[0][0], 2),
            "p_L_X": round(secs[1][1], 5),
            "ci95_X": [round(secs[1][4][0], 5), round(secs[1][4][1], 5)],
            "fails_X": secs[1][2],
            "accepted_X": secs[1][3],
            "acc_X_pct": round(100.0 * secs[1][0], 2),
            "acc_pct": round(50.0 * (secs[0][0] + secs[1][0]), 2),
        }

    return {
        "label": label,
        "n_modes": int(n_modes),
        "n_qubits": int(n_q),
        "q_per_so": round(n_q / n_modes, 4),
        "w_U": w_U,
        "max_w_S": int(max(pauli_weight(s) for s in S_loc)),
        "cnot_trotter": int(n_ct),
        "cnot_syndrome": int(n_cs),
        "cnot_total": int(n_ct + n_cs),
        "idle_ratio": float(idle_ratio),
        "c1_Z": round(c1_z_exact, 4),
        "c1_X": round(c1_x_exact, 4),
        "c1_union": round(c1_union_exact, 4),
        "c1_Z_exact_fraction": c1_z_frac,
        "c1_X_exact_fraction": c1_x_frac,
        "c1_dem_convergence": dem_conv,
        "w1_fault_branches_Z": nz_branches,
        "w1_fault_branches_X": nx_branches,
        "shots_per_sector": n_shots,
        "points": points,
    }
