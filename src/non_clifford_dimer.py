"""
Exact Continuous Non-Clifford Fermi-Hubbard Evolution Benchmark (Statevector complex128).

Directly simulates TRUE continuous non-Clifford time evolution:
    U(dt) = prod_sigma exp(-i * theta_t * (c_{0,s}^dag c_{1,s} + h.c.))
            * prod_v   exp(-i * theta_U * n_{v,up} n_{v,dn})
on a 2-site spinful Hubbard dimer (4 spin-orbitals, theta_t = 0.37 rad, theta_U = 0.53 rad)
under full circuit-level depolarizing noise (DEPOLARIZE2(p) on every CNOT, DEPOLARIZE1(p/10)
on every 1Q & R_Z(theta) gate, X_ERROR(2p) on syndrome measurement) + noisy syndrome extraction
and post-selection.

Compares head-to-head on exact post-selected quantum state infidelity (1 - |<psi_ideal|psi_noisy>|^2):
  - Spin-Shared Bilayer PACF Dimer ([[6, 4, 2]], 1.500 q/so, w(U) = 2, w_hop = 2, 100% 1Q det.)
  - Bilayer GSE Dimer              ([[8, 4, 2]], 2.000 q/so, w(U) = 4, w_hop = 3, 100% 1Q det.)
"""

from __future__ import annotations
import math
import numpy as np

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
S2 = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
SDG2 = np.array([[1, 0], [0, -1j]], dtype=np.complex128)
PAULIS = [I2, X2, Y2, Z2]


def rz(angle: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=np.complex128)


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n)
    t = np.tensordot(U, t, axes=([1], [q]))
    return np.moveaxis(t, 0, q).reshape(-1)


def apply_cx(psi: np.ndarray, ctrl: int, targ: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n).copy()
    sl1 = [slice(None)] * n
    sl1[ctrl] = 1
    sub = t[tuple(sl1)]
    adj_t = targ - 1 if targ > ctrl else targ
    sub2 = np.tensordot(X2, sub, axes=([1], [adj_t]))
    t[tuple(sl1)] = np.moveaxis(sub2, 0, adj_t)
    return t.reshape(-1)


def apply_pauli_str(psi: np.ndarray, pmap: dict[int, str], n: int) -> np.ndarray:
    out = psi
    tbl = {"X": X2, "Y": Y2, "Z": Z2}
    for q, ch in pmap.items():
        out = apply_1q(out, tbl[ch], q, n)
    return out


def prepare_codespace_state(n_data: int, stabs: list[dict[int, str]], seed: int = 7) -> np.ndarray:
    """Prepare a deterministic, non-trivial entangled state inside the +1 stabilizer codespace."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1 << n_data) + 1j * rng.normal(size=1 << n_data)
    for st in stabs:
        v = 0.5 * (v + apply_pauli_str(v, st, n_data))
    nrm = float(np.linalg.norm(v))
    assert nrm > 1e-8
    return v / nrm


def build_dimer_encodings() -> dict[str, dict]:
    """
    Construct exact d = 2 Spin-Shared Bilayer PACF ([[6,4,2]]) and Bilayer GSE ([[8,4,2]])
    for the 2-site spinful Hubbard dimer (4 spin-orbitals: 0u, 1u, 0d, 1d).
    """
    # 1. Spin-Shared Bilayer PACF [[6, 4, 2]]:
    #    data qubits 0=0u, 1=1u, 2=0d, 3=1d; parity ancillas 4=a_X, 5=a_Z
    #    S_X = X0 X1 X2 X3 X4 X5, S_Z = Z0 Z1 Z2 Z3 Z4 Z5 -> 18/18 1Q errors detected (d=2 exact!)
    #    V_{j} = Z_j Z_4 -> U_0 = V_{0u} V_{0d} = Z_0 Z_2 (w=2!), U_1 = Z_1 Z_3 (w=2!)
    #    E_up = X_0 Y_1 Z_4 -> hopping: X_0 X_1 (w=2), Y_0 Y_1 (w=2); E_dn = X_2 Y_3 Z_4 -> X_2 X_3, Y_2 Y_3
    pacf_stabs = [
        {q: "X" for q in range(6)},
        {q: "Z" for q in range(6)},
    ]
    pacf_terms = [
        ("hop", {0: "X", 1: "X"}), ("hop", {0: "Y", 1: "Y"}),
        ("hop", {2: "X", 3: "X"}), ("hop", {2: "Y", 3: "Y"}),
        ("V",   {0: "Z", 4: "Z"}), ("V",   {1: "Z", 4: "Z"}),
        ("V",   {2: "Z", 4: "Z"}), ("V",   {3: "Z", 4: "Z"}),
        ("U",   {0: "Z", 2: "Z"}), ("U",   {1: "Z", 3: "Z"}),
    ]

    # 2. Bilayer GSE [[8, 4, 2]] (2 qubits per spin-orbital: 0u=(0,1), 1u=(2,3), 0d=(4,5), 1d=(6,7)):
    #    V_{0u}=Z0 Z1, V_{1u}=Z2 Z3, V_{0d}=Z4 Z5, V_{1d}=Z6 Z7
    #    U_0 = Z0 Z1 Z4 Z5 (w=4!), U_1 = Z2 Z3 Z6 Z7 (w=4!)
    #    E_up = X0 Y2 -> hopping: X0 X2 Z3 (w=3), Y0 Z1 Y2 (w=3)
    #    E_dn = X4 Y6 -> hopping: X4 X6 Z7 (w=3), Y4 Z5 Y6 (w=3)
    #    Exact d=2 loop stabilizers per plane: S1=Y0 X1 X2 Y3, S2=X0 Y1 Y2 X3 (24/24 1Q errors detected!)
    gse_stabs = [
        {0: "Y", 1: "X", 2: "X", 3: "Y"},
        {0: "X", 1: "Y", 2: "Y", 3: "X"},
        {4: "Y", 5: "X", 6: "X", 7: "Y"},
        {4: "X", 5: "Y", 6: "Y", 7: "X"},
    ]
    gse_terms = [
        ("hop", {0: "X", 2: "X", 3: "Z"}), ("hop", {0: "Y", 1: "Z", 2: "Y"}),
        ("hop", {4: "X", 6: "X", 7: "Z"}), ("hop", {4: "Y", 5: "Z", 6: "Y"}),
        ("V",   {0: "Z", 1: "Z"}),         ("V",   {2: "Z", 3: "Z"}),
        ("V",   {4: "Z", 5: "Z"}),         ("V",   {6: "Z", 7: "Z"}),
        ("U",   {0: "Z", 1: "Z", 4: "Z", 5: "Z"}),
        ("U",   {2: "Z", 3: "Z", 6: "Z", 7: "Z"}),
    ]

    # Verify 100% 1Q error detection & commutation for both encodings
    for tag, n_q, stabs, terms in [("PACF", 6, pacf_stabs, pacf_terms), ("GSE", 8, gse_stabs, gse_terms)]:
        def anticomm(a: dict[int, str], b: dict[int, str]) -> int:
            return sum(1 for q in set(a) & set(b) if a[q] != b[q]) & 1
        for i in range(len(stabs)):
            for j in range(i + 1, len(stabs)):
                assert anticomm(stabs[i], stabs[j]) == 0
        for _, tm in terms:
            for st in stabs:
                assert anticomm(tm, st) == 0, f"{tag}: term {tm} anticommutes with {st}"
        for q in range(n_q):
            for ch in ("X", "Y", "Z"):
                assert any(anticomm({q: ch}, st) == 1 for st in stabs), f"{tag}: {ch}_{q} undetected!"

    return {
        "PACF_Bilayer_Dimer": {"n_q": 6, "q_per_so": 1.5, "w_U": 2, "stabs": pacf_stabs, "terms": pacf_terms},
        "GSE_Bilayer_Dimer":  {"n_q": 8, "q_per_so": 2.0, "w_U": 4, "stabs": gse_stabs,  "terms": gse_terms},
    }


def _sample_shot_faults(
    n_1q: int, n_2q: int, n_syn_2q: int, n_meas: int, p: float, rng: np.random.Generator
) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[int, bool]] | None:
    """
    Exact unbiased pre-sampler of circuit Pauli faults for one shot.
    Returns None immediately if zero faults occur anywhere in the circuit (exact fast path!).
    """
    p1 = p / 10.0
    pm = 2.0 * p
    m1 = rng.random(n_1q) < p1
    m2 = rng.random(n_2q) < p
    ms = rng.random(n_syn_2q) < p
    mm = rng.random(n_meas) < pm
    if not (np.any(m1) or np.any(m2) or np.any(ms) or np.any(mm)):
        return None
    f1 = {int(i): int(rng.integers(1, 4)) for i in np.flatnonzero(m1)}
    f2 = {int(i): int(rng.integers(1, 16)) for i in np.flatnonzero(m2)}
    fs = {int(i): int(rng.integers(1, 16)) for i in np.flatnonzero(ms)}
    fm = {int(i): True for i in np.flatnonzero(mm)}
    return f1, f2, fs, fm


def apply_noisy_trotter_and_syndrome(
    psi0: np.ndarray,
    n_q: int,
    terms: list[tuple[str, dict[int, str]]],
    stabs: list[dict[int, str]],
    theta_t: float,
    theta_U: float,
    theta_V: float,
    faults: tuple[dict[int, int], dict[int, int], dict[int, int], dict[int, bool]] | None = None,
) -> tuple[np.ndarray, float, tuple[int, int, int, int]]:
    """
    Execute exact continuous non-Clifford evolution exp(-i * angle * P) compiled to physical
    1Q basis gates + CNOT ladders + physical R_Z(2*angle) + noisy syndrome extraction with
    post-selection onto +1 codespace. Returns (post_selected_state, accept_prob, gate_counts).
    """
    f1, f2, fs, fm = faults if faults is not None else ({}, {}, {}, {})
    psi = psi0.copy()
    i1 = i2 = isyn = im = 0

    def step_1q(state: np.ndarray, q: int) -> np.ndarray:
        nonlocal i1
        err = f1.get(i1, 0)
        i1 += 1
        return apply_1q(state, PAULIS[err], q, n_q) if err else state

    def step_2q(state: np.ndarray, q1: int, q2: int) -> np.ndarray:
        nonlocal i2
        err = f2.get(i2, 0)
        i2 += 1
        if err:
            a, b = err // 4, err % 4
            if a:
                state = apply_1q(state, PAULIS[a], q1, n_q)
            if b:
                state = apply_1q(state, PAULIS[b], q2, n_q)
        return state

    angle_map = {"hop": theta_t, "U": theta_U, "V": theta_V}
    for kind, pmap in terms:
        ang = 2.0 * angle_map[kind]
        qs = sorted(pmap.keys())
        for q in qs:
            ch = pmap[q]
            if ch == "X":
                psi = step_1q(apply_1q(psi, H2, q, n_q), q)
            elif ch == "Y":
                psi = apply_1q(psi, SDG2, q, n_q)
                psi = step_1q(apply_1q(psi, H2, q, n_q), q)
        for i in range(len(qs) - 1):
            psi = step_2q(apply_cx(psi, qs[i], qs[i + 1], n_q), qs[i], qs[i + 1])
        # TRUE CONTINUOUS NON-CLIFFORD R_Z(2 * angle) on pivot qs[-1]!
        psi = step_1q(apply_1q(psi, rz(ang), qs[-1], n_q), qs[-1])
        for i in range(len(qs) - 2, -1, -1):
            psi = step_2q(apply_cx(psi, qs[i], qs[i + 1], n_q), qs[i], qs[i + 1])
        for q in qs:
            ch = pmap[q]
            if ch == "X":
                psi = step_1q(apply_1q(psi, H2, q, n_q), q)
            elif ch == "Y":
                psi = apply_1q(psi, H2, q, n_q)
                psi = step_1q(apply_1q(psi, S2, q, n_q), q)

    p_acc = 1.0
    for st in stabs:
        for q in sorted(st.keys()):
            err = fs.get(isyn, 0)
            isyn += 1
            if err:
                d_err = err % 4
                if d_err:
                    psi = apply_1q(psi, PAULIS[d_err], q, n_q)
        sign = -1.0 if fm.get(im, False) else 1.0
        im += 1
        psi_proj = 0.5 * (psi + sign * apply_pauli_str(psi, st, n_q))
        pr = float(np.vdot(psi_proj, psi_proj).real)
        p_acc *= pr
        if p_acc < 1e-12:
            return np.zeros_like(psi), 0.0, (i1, i2, isyn, im)
        psi = psi_proj / math.sqrt(pr)
    return psi, p_acc, (i1, i2, isyn, im)


def run_non_clifford_dimer_benchmark(
    p_list: list[float] = (1e-4, 5e-4, 1e-3, 2e-3),
    shots: int = 5000,
    theta_t: float = 0.37,
    theta_U: float = 0.53,
    theta_V: float = 0.21,
    seed: int = 2026,
) -> dict:
    """Run exact continuous non-Clifford evolution comparison: PACF [[6,4,2]] vs GSE [[8,4,2]]."""
    encs = build_dimer_encodings()
    out = {
        "theta_t_rad": theta_t,
        "theta_U_rad": theta_U,
        "theta_V_rad": theta_V,
        "shots_per_point": shots,
        "models": {},
    }
    for name, cfg in encs.items():
        n_q = cfg["n_q"]
        psi0 = prepare_codespace_state(n_q, cfg["stabs"], seed=7)
        psi_ideal, acc0, (n1, n2, nsyn, nm) = apply_noisy_trotter_and_syndrome(
            psi0, n_q, cfg["terms"], cfg["stabs"], theta_t, theta_U, theta_V, None
        )
        assert abs(acc0 - 1.0) < 1e-12
        pts = {}
        for p in p_list:
            rng = np.random.default_rng(seed + int(round(p * 1e6)))
            acc_sum = 0.0
            infid_sum = 0.0
            for _ in range(shots):
                flts = _sample_shot_faults(n1, n2, nsyn, nm, p, rng)
                if flts is None:
                    acc_sum += 1.0
                    continue
                psi_out, pa, _ = apply_noisy_trotter_and_syndrome(
                    psi0, n_q, cfg["terms"], cfg["stabs"], theta_t, theta_U, theta_V, flts
                )
                if pa > 1e-12:
                    fid = float(abs(np.vdot(psi_ideal, psi_out)) ** 2)
                    acc_sum += pa
                    infid_sum += pa * max(0.0, 1.0 - fid)
            mean_infid = infid_sum / max(acc_sum, 1e-12)
            pts[f"{p:.0e}"] = {
                "state_infidelity": round(mean_infid, 6),
                "acc_pct": round(100.0 * acc_sum / shots, 2),
            }
        out["models"][name] = {
            "n_qubits": n_q,
            "q_per_so": cfg["q_per_so"],
            "w_U": cfg["w_U"],
            "total_cnots": n2 + nsyn,
            "points": pts,
        }
    return out


if __name__ == "__main__":
    res = run_non_clifford_dimer_benchmark()
    for nm, info in res["models"].items():
        pts = " | ".join(f"p={k}: 1-F={v['state_infidelity']:.5f} ({v['acc_pct']:.1f}%)" for k, v in info["points"].items())
        print(f"{nm:20s} | N={info['n_qubits']} ({info['q_per_so']:.3f} q/so) | wU={info['w_U']} | CNOT={info['total_cnots']:2d} | {pts}")
