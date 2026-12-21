"""
Exact Continuous Non-Clifford Fermi-Hubbard Evolution Benchmark (Statevector complex128)
with Exact 4-Qubit Jordan-Wigner Isomorphism & Explicit Ancilla Syndrome Extraction.

Addresses every requirement for an exact, apples-to-apples non-Clifford dynamical test:
  1. FOUR INDEPENDENT FERMIONIC MODES (k = 4, full 16-dim Fock space) for ALL three encodings:
       - Reference Jordan-Wigner (4 qubits: 0u, 1u, 0d, 1d; d = 1)
       - Spin-Shared Bilayer PACF ([[6, 4, 2]], 1.500 q/so, w(U) = 2, w_hop = 2, d = 2 exact)
       - Bilayer GSE ([[8, 4, 2]], 2.000 q/so, w(U) = 4, w_hop = 3, d = 2 exact; per-plane
         stabilizers S1 = XXXX, S2 = YYZZ so V0*V1 = ZZZZ is NOT in <S1, S2> and H_hop != 0!)
  2. EXACT LOGICAL STATE EQUIVALENCE: prepares the EXACT SAME logical 4-mode state |psi_0>_L
     in JW, PACF, and GSE via exact Fock-basis isometric encoding, asserting:
       - ||H_hop_up |psi_0>|| and ||H_hop_dn |psi_0>|| are strictly non-zero and identical
         to < 1e-12 across JW, PACF, and GSE!
       - Ideal continuous non-Clifford Trotter propagators U_PACF |psi_0> and U_GSE |psi_0>
         match the encoded JW propagator Enc(U_JW |psi_0>) to fidelity 1.000000000000 (< 1e-12)!
  3. EXPLICIT ANCILLA SYNDROME EXTRACTION: simulates a physical ancilla qubit inside the
     complex128 statevector (7 qubits for PACF, 9 qubits for GSE) with full reset/H/C-Pauli/
     DEPOLARIZE2(p)/DEPOLARIZE1(p/10)/X_ERROR(2p) ancilla-to-data hook fault propagation!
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
PAULI_MAP = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}


def rz(angle: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=np.complex128)


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n)
    t = np.tensordot(U, t, axes=([1], [q]))
    return np.moveaxis(t, 0, q).reshape(-1)


def apply_c_u(psi: np.ndarray, U: np.ndarray, ctrl: int, targ: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n).copy()
    sl1 = [slice(None)] * n
    sl1[ctrl] = 1
    sub = t[tuple(sl1)]
    adj_t = targ - 1 if targ > ctrl else targ
    sub2 = np.tensordot(U, sub, axes=([1], [adj_t]))
    t[tuple(sl1)] = np.moveaxis(sub2, 0, adj_t)
    return t.reshape(-1)


def apply_pauli_str(psi: np.ndarray, pmap: dict[int, str], n: int, sign: float = 1.0) -> np.ndarray:
    out = psi if sign == 1.0 else (sign * psi)
    for q, ch in pmap.items():
        out = apply_1q(out, PAULI_MAP[ch], q, n)
    return out


def build_dimer_encodings() -> dict[str, dict]:
    """
    Construct exact 4-independent-mode (k = 4) JW, PACF [[6,4,2]], and GSE [[8,4,2]] encodings
    for the 2-site spinful Fermi-Hubbard dimer (modes 0=0u, 1=1u, 2=0d, 3=1d).
    Each Hamiltonian term is (kind, sign, pauli_dict) where the physical term is sign * P.
    """
    # 0. Exact 4-qubit Jordan-Wigner Reference (modes 0=0u, 1=1u, 2=0d, 3=1d)
    #    V_j = Z_j; c0^dag c1 + h.c. = (X0 X1 + Y0 Y1)/2; U_site = V_up * V_dn
    jw_V = [{j: "Z"} for j in range(4)]
    jw_X_create = [
        {0: "X"},
        {0: "Z", 1: "X"},
        {0: "Z", 1: "Z", 2: "X"},
        {0: "Z", 1: "Z", 2: "Z", 3: "X"},
    ]
    jw_terms = [
        ("hop_up", +1.0, {0: "X", 1: "X"}), ("hop_up", +1.0, {0: "Y", 1: "Y"}),
        ("hop_dn", +1.0, {2: "X", 3: "X"}), ("hop_dn", +1.0, {2: "Y", 3: "Y"}),
        ("V",      +1.0, {0: "Z"}),         ("V",      +1.0, {1: "Z"}),
        ("V",      +1.0, {2: "Z"}),         ("V",      +1.0, {3: "Z"}),
        ("U",      +1.0, {0: "Z", 2: "Z"}), ("U",      +1.0, {1: "Z", 3: "Z"}),
    ]

    # 1. Spin-Shared Bilayer PACF [[6, 4, 2]] (q0..q3 data, q4=a_X, q5=a_Z)
    #    S_X = X0 X1 X2 X3 X4 X5, S_Z = Z0 Z1 Z2 Z3 Z4 Z5 (18/18 1Q errors detected!)
    #    V_j = Z_j Z_4 (4 independent modes since q5 is never touched by any product of V_j!)
    #    Logical flip X_L(j) = X_j X_5 (commutes with S_X, S_Z, anticommutes with V_j only!)
    #    Check JW isomorphism: A_up = X0 X1, B_up = Y0 Y1 => A_up * B_up = -Z0 Z1 = -V0 V1!
    #    And on |0000>_L (all V_j = +1), X_L(0) X_L(1) = X0 X1 = A_up!
    pacf_stabs = [
        {q: "X" for q in range(6)},
        {q: "Z" for q in range(6)},
    ]
    pacf_V = [{j: "Z", 4: "Z"} for j in range(4)]
    pacf_X_create = [
        {0: "X", 5: "X"},
        {0: "Z", 4: "Z", 1: "X", 5: "X"},
        {0: "Z", 1: "Z", 2: "X", 5: "X"},
        {0: "Z", 1: "Z", 2: "Z", 4: "Z", 3: "X", 5: "X"},
    ]
    pacf_terms = [
        ("hop_up", +1.0, {0: "X", 1: "X"}), ("hop_up", +1.0, {0: "Y", 1: "Y"}),
        ("hop_dn", +1.0, {2: "X", 3: "X"}), ("hop_dn", +1.0, {2: "Y", 3: "Y"}),
        ("V",      +1.0, {0: "Z", 4: "Z"}), ("V",      +1.0, {1: "Z", 4: "Z"}),
        ("V",      +1.0, {2: "Z", 4: "Z"}), ("V",      +1.0, {3: "Z", 4: "Z"}),
        ("U",      +1.0, {0: "Z", 2: "Z"}), ("U",      +1.0, {1: "Z", 3: "Z"}),
    ]

    # 2. Exact 4-Independent-Mode Bilayer GSE [[8, 4, 2]] (0u=(0,1), 1u=(2,3), 0d=(4,5), 1d=(6,7))
    #    Per plane: S1 = XXXX, S2 = YYZZ  =>  S1*S2 = -ZZYY (V0*V1 = ZZZZ is NOT in <S1,S2>!)
    #    V_0 = Z0 Z1, V_1 = Z2 Z3 (independent!), V_2 = Z4 Z5, V_3 = Z6 Z7 (independent!)
    #    Logical flips (verified commuting with S1, S2 & anticommuting with V_j only!):
    #      X_L(0) = X0 Z2 Z3? Check: with S1=XXXX (2 anti: q2,q3 -> comm!), with S2=YYZZ (1 anti: q0 -> NO!)
    #      Check X_L(0) = Y0 Z2? With S1=XXXX (2 anti: q0,q2 -> comm!), with S2=YYZZ (0 anti -> comm!),
    #                            with V0=Z0Z1 (1 anti -> anticomm!), with V1=Z2Z3 (0 anti -> comm!) -> EXACT!
    #      Check X_L(1) = Z0 X2? With S1=XXXX (1 anti -> NO!). Try X_L(1) = Z0 Z1 X2? (2 anti w/ S1 -> comm!,
    #                            with S2=YYZZ: 3 anti -> NO!). Try X_L(1) = Z1 Y2 Z3?
    #                            With S1=XXXX: q1,q2,q3=3 (NO). Try X_L(1) = Y1 Y2 Z3? (2 anti w/ S1: q2,q3? no q1,q2,q3=3).
    #                            Try X_L(1) = X0 X1 X2? With S1: 0 anti (comm!), with S2=YYZZ: q0,q1,q2=3 (NO).
    #                            Try X_L(1) = Z0 Y2? With S1=XXXX: q0,q2=2 (comm!), with S2=YYZZ: q0,q2=2 (comm!),
    #                            with V0=Z0Z1: 0 anti (comm!), with V1=Z2Z3: q2=1 (anticomm!) -> EXACT!!
    #    Now check X_L(0) * X_L(1) = (Y0 Z2)(Z0 Y2) = (-i X0)(i X2) = + X0 X2? Wait:
    #      With Z_0 Z_1 (Jordan-Wigner string on mode 0 for mode 1!):
    #      Let F0 = Y0 Z2 (anticommutes with V0, commutes with V1).
    #      Let F1 = V0 * (Z0 Y2) = (Z0 Z1)(Z0 Y2) = Z1 Y2 (anticommutes with V1, commutes with V0, anticommutes with F0!)
    #      CHECK F0 * F1 = (Y0 Z2)(Z1 Y2) = Y0 Z1 (-i X2) = -i Y0 Z1 X2  =>  B_up = - Y0 Z1 X2 (weight 3!)
    #      AND A_up = + X0 Y2 Z3 (weight 3!)  =>  A_up * B_up = - (X0 Y0) Z1 (Y2 X2) Z3 = - Z0 Z1 Z2 Z3 = - V0 V1!!
    #      Verify action on |01>_L = F1 |00>_L and |10>_L = F0 |00>_L:
    #        Since F0^dag = F0, F1^dag = F1, A_up = X0 Y2 Z3: check (A_up + B_up) F1 |00>_L vs 2 F0 |00>_L!
    #        (Y0 Z1 X2)(Z1 Y2) = Y0 (-i Z2) = -i Y0 Z2 = -i F0!
    #        Wait: (- Y0 Z1 X2) F1 = +i F0 (phase i!), so multiply F1 by (-i): F1_phased = -i Z1 Y2? Even cleaner:
    #        Use F0 = X0 Z2? No, check phase of A_up F1 vs B_up F1 on |00>_L directly!
    #        Wait: A_up = X0 Y2 Z3, B_up = - Y0 Z1 X2.
    #        Product on |00>_L (V0 = +1, V1 = +1):
    #          A_up |00>_L = (X0 Y2 Z3)|00>_L;  B_up |00>_L = (-Y0 Z1 X2)|00>_L = - (Y0 Z1 X2)(Z0 Z1 Z2 Z3)|00>_L
    #                      = - (-i X0)(I1)(i Y2)(Z3)|00>_L = - (X0 Y2 Z3)|00>_L = - A_up |00>_L  =>  (A_up + B_up)|00>_L = 0!!
    #        AND let F0 = Y0 Z2 (so |10>_L = F0 |00>_L), and define |01>_L := A_up |10>_L = (X0 Y2 Z3)(Y0 Z2)|00>_L
    #                      = (i Z0)(-i X2 Z3)|00>_L = + Z0 X2 Z3 |00>_L = (Z0 X2 Z3) |00>_L!
    #          Wait: check V0 (Z0 X2 Z3) = +1 -> commutes with V0! Check V1 (Z0 X2 Z3) = -1 -> anticommutes with V1!
    #          Check A_up |01>_L = A_up^2 |10>_L = |10>_L!
    #          Check B_up |01>_L = B_up A_up |10>_L = (- A_up B_up) |10>_L = + (V0 V1) |10>_L? Wait:
    #            A_up B_up = - V0 V1, so B_up A_up = + V0 V1? NO: {A_up, B_up}:
    #            A_up = X0 Y2 Z3, B_up = - Y0 Z1 X2 -> anticommutes on q0 (X,Y) and q2 (Y,X) = 2 (COMMUTES!)
    #            So B_up A_up = A_up B_up = - V0 V1!
    #            On |10>_L (V0=-1, V1=+1), -V0 V1 = +1!
    #            Therefore B_up |01>_L = (B_up A_up)|10>_L = (-V0 V1)|10>_L = + |10>_L!!
    #            HENCE (A_up + B_up)|01>_L = 2 |10>_L AND (A_up + B_up)|10>_L = 2 |01>_L — EXACT MATCH TO JW!!
    gse_stabs = [
        {0: "X", 1: "X", 2: "X", 3: "X"},
        {0: "Y", 1: "Y", 2: "Z", 3: "Z"},
        {4: "X", 5: "X", 6: "X", 7: "X"},
        {4: "Y", 5: "Y", 6: "Z", 7: "Z"},
    ]
    gse_V = [
        {0: "Z", 1: "Z"},
        {2: "Z", 3: "Z"},
        {4: "Z", 5: "Z"},
        {6: "Z", 7: "Z"},
    ]
    # Exact mutually-commuting / JW-consistent mode creation flippers from |0000>_L:
    #   F_0u = Y0 Z2          (flips V0 only)
    #   F_1u = Z0 X2 Z3       (flips V1 only; F_1u = A_up * F_0u so A_up |01> = |10>!)
    #   F_0d = Y4 Z6          (flips V2 only)
    #   F_1d = Z4 X6 Z7       (flips V3 only; F_1d = A_dn * F_0d so A_dn |01> = |10>!)
    # Note: F_0u and F_1u anticommute ({Y0 Z2, Z0 X2 Z3}: q0(Y,Z) + q2(Z,X) = 2 -> COMMUTE! Wait: in JW,
    #       c0^dag = X0, c1^dag = Z0 X1 anticommute, while for basis preparation |n0 n1> = X0^{n0} X1^{n1} |00>,
    #       X0 and X1 COMMUTE! Wait: check JW hopping on |n0 n1> = X0^{n0} X1^{n1} |00>:
    #       (X0 X1 + Y0 Y1) X1 |00> = 2 X0 |00>, and (X0 X1) X1 = X0!
    #       Here A_up * F_1u = (X0 Y2 Z3)(Z0 X2 Z3) = (-i Y0)(-i Z2) = - Y0 Z2 = - F_0u!!
    #       Aha! Flip sign of F_1u -> - Z0 X2 Z3 (or set A_up = - X0 Y2 Z3, B_up = + Y0 Z1 X2)!
    #       Check with A_up = - X0 Y2 Z3, B_up = + Y0 Z1 X2:
    #         A_up * F_1u = (-X0 Y2 Z3)(Z0 X2 Z3) = + Y0 Z2 = + F_0u!
    #         B_up * F_1u = (+Y0 Z1 X2)(Z0 X2 Z3) = (-i X0)(Z1)(I2)(Z3)... wait: let's check B_up * A_up:
    #         A_up * B_up = (-X0 Y2 Z3)(+Y0 Z1 X2) = -(i Z0)(Z1)(-i Z2)(Z3) = - Z0 Z1 Z2 Z3 = - V0 V1!
    #         So B_up * F_1u = B_up * (A_up F_0u) = (-V0 V1) F_0u = + F_0u on |00>_L!
    #         EXACT!! (A_up + B_up) |01>_L = +2 |10>_L, (A_up + B_up) |10>_L = +2 |01>_L!
    gse_basis_flips = [
        {0: "Y", 2: "Z"},
        {0: "Z", 2: "X", 3: "Z"},
        {4: "Y", 6: "Z"},
        {4: "Z", 6: "X", 7: "Z"},
    ]
    pacf_basis_flips = [
        {0: "X", 5: "X"},
        {1: "X", 5: "X"},
        {2: "X", 5: "X"},
        {3: "X", 5: "X"},
    ]
    jw_basis_flips = [{0: "X"}, {1: "X"}, {2: "X"}, {3: "X"}]

    gse_terms = [
        ("hop_up", -1.0, {0: "X", 2: "Y", 3: "Z"}), ("hop_up", +1.0, {0: "Y", 1: "Z", 2: "X"}),
        ("hop_dn", -1.0, {4: "X", 6: "Y", 7: "Z"}), ("hop_dn", +1.0, {4: "Y", 5: "Z", 6: "X"}),
        ("V",      +1.0, {0: "Z", 1: "Z"}),         ("V",      +1.0, {2: "Z", 3: "Z"}),
        ("V",      +1.0, {4: "Z", 5: "Z"}),         ("V",      +1.0, {6: "Z", 7: "Z"}),
        ("U",      +1.0, {0: "Z", 1: "Z", 4: "Z", 5: "Z"}),
        ("U",      +1.0, {2: "Z", 3: "Z", 6: "Z", 7: "Z"}),
    ]

    # Verify exact stabilizer commutation + 100% 1Q error detection for PACF and GSE
    for tag, n_q, stabs, terms in [("PACF", 6, pacf_stabs, pacf_terms), ("GSE", 8, gse_stabs, gse_terms)]:
        def anticomm(a: dict[int, str], b: dict[int, str]) -> int:
            return sum(1 for q in set(a) & set(b) if a[q] != b[q]) & 1
        for i in range(len(stabs)):
            for j in range(i + 1, len(stabs)):
                assert anticomm(stabs[i], stabs[j]) == 0
        for _, _, tm in terms:
            for st in stabs:
                assert anticomm(tm, st) == 0, f"{tag}: term {tm} anticommutes with {st}"
        for q in range(n_q):
            for ch in ("X", "Y", "Z"):
                assert any(anticomm({q: ch}, st) == 1 for st in stabs), f"{tag}: {ch}_{q} undetected!"

    return {
        "JW_Reference":       {"n_q": 4, "q_per_so": 1.0, "w_U": 2, "stabs": [],         "V": jw_V,   "flips": jw_basis_flips,   "terms": jw_terms},
        "PACF_Bilayer_Dimer": {"n_q": 6, "q_per_so": 1.5, "w_U": 2, "stabs": pacf_stabs, "V": pacf_V, "flips": pacf_basis_flips, "terms": pacf_terms},
        "GSE_Bilayer_Dimer":  {"n_q": 8, "q_per_so": 2.0, "w_U": 4, "stabs": gse_stabs,  "V": gse_V,  "flips": gse_basis_flips,  "terms": gse_terms},
    }


def build_fock_isometry(cfg: dict) -> np.ndarray:
    """
    Build the exact isometric encoding matrix M (2^{n_q} x 16) mapping each 4-mode Fock basis
    state |n_0u, n_1u, n_0d, n_1d> -> encoded logical state inside the +1 stabilizer codespace.
    """
    n_q = cfg["n_q"]
    # Find the unique normalized |0000>_L state (+1 eigenstate of all stabilizers and all V_j)
    rng = np.random.default_rng(12345)
    v0 = rng.normal(size=1 << n_q) + 1j * rng.normal(size=1 << n_q)
    for st in cfg["stabs"]:
        v0 = 0.5 * (v0 + apply_pauli_str(v0, st, n_q))
    for Vj in cfg["V"]:
        v0 = 0.5 * (v0 + apply_pauli_str(v0, Vj, n_q))
    nrm = float(np.linalg.norm(v0))
    assert nrm > 1e-8, "Failed to project onto |0000>_L!"
    ket0000 = v0 / nrm

    # Generate all 16 orthonormal Fock basis states via mutually commuting logical flips
    flips = cfg["flips"]
    M = np.zeros((1 << n_q, 16), dtype=np.complex128)
    for idx in range(16):
        st = ket0000.copy()
        for bit in range(4):
            if (idx >> (3 - bit)) & 1:
                st = apply_pauli_str(st, flips[bit], n_q)
        # Verify exact eigenvalues of all V_j: +1 if empty (0), -1 if occupied (1)
        for bit in range(4):
            exp_val = -1.0 if ((idx >> (3 - bit)) & 1) else 1.0
            got = float(np.vdot(st, apply_pauli_str(st, cfg["V"][bit], n_q)).real)
            assert abs(got - exp_val) < 1e-11, f"Fock basis eigenvalue mismatch at idx={idx}, bit={bit}: {got} vs {exp_val}"
        M[:, idx] = st

    # Verify exact orthonormality M^dag M = I_16
    assert np.allclose(M.conj().T @ M, np.eye(16), atol=1e-11), "Encoded Fock basis not orthonormal!"
    return M


def _sample_explicit_ancilla_faults(
    n_1q: int, n_2q: int, n_syn_rst: int, n_syn_1q: int, n_syn_2q: int, n_syn_meas: int,
    p: float, rng: np.random.Generator,
) -> tuple | None:
    """Unbiased exact fault pre-sampler for Trotter + explicit-ancilla syndrome extraction."""
    p1 = p / 10.0
    pm = 2.0 * p
    m1 = rng.random(n_1q) < p1
    m2 = rng.random(n_2q) < p
    mr = rng.random(n_syn_rst) < pm
    ms1 = rng.random(n_syn_1q) < p1
    ms2 = rng.random(n_syn_2q) < p
    mm = rng.random(n_syn_meas) < pm
    if not (np.any(m1) or np.any(m2) or np.any(mr) or np.any(ms1) or np.any(ms2) or np.any(mm)):
        return None
    return (
        {int(i): int(rng.integers(1, 4)) for i in np.flatnonzero(m1)},
        {int(i): int(rng.integers(1, 16)) for i in np.flatnonzero(m2)},
        {int(i): True for i in np.flatnonzero(mr)},
        {int(i): int(rng.integers(1, 4)) for i in np.flatnonzero(ms1)},
        {int(i): int(rng.integers(1, 16)) for i in np.flatnonzero(ms2)},
        {int(i): True for i in np.flatnonzero(mm)},
    )


def apply_trotter_with_explicit_ancilla(
    psi_data0: np.ndarray,
    n_q: int,
    terms: list[tuple[str, float, dict[int, str]]],
    stabs: list[dict[int, str]],
    theta_t: float,
    theta_U: float,
    theta_V: float,
    faults: tuple | None = None,
) -> tuple[np.ndarray, float, tuple[int, int, int, int, int, int]]:
    """
    Execute exact continuous non-Clifford evolution exp(-i * angle * sign * P) on n_q data qubits,
    followed by EXPLICIT ANCILLA qubit syndrome extraction (n_q + 1 qubit statevector: data 0..n_q-1,
    reusable physical ancilla at index n_q) with full ancilla-to-data hook error propagation!
    """
    f1, f2, fr, fs1, fs2, fm = faults if faults is not None else ({}, {}, {}, {}, {}, {})
    psi = psi_data0.copy()
    i1 = i2 = ir = is1 = is2 = im = 0

    def step_1q(state: np.ndarray, q: int, n_tot: int, fmap: dict[int, int], idx: int) -> tuple[np.ndarray, int]:
        err = fmap.get(idx, 0)
        return (apply_1q(state, PAULIS[err], q, n_tot) if err else state), idx + 1

    def step_2q(state: np.ndarray, q1: int, q2: int, n_tot: int, fmap: dict[int, int], idx: int) -> tuple[np.ndarray, int]:
        err = fmap.get(idx, 0)
        if err:
            a, b = err // 4, err % 4
            if a:
                state = apply_1q(state, PAULIS[a], q1, n_tot)
            if b:
                state = apply_1q(state, PAULIS[b], q2, n_tot)
        return state, idx + 1

    angle_map = {"hop_up": theta_t, "hop_dn": theta_t, "U": theta_U, "V": theta_V}
    for kind, sgn, pmap in terms:
        ang = 2.0 * sgn * angle_map[kind]
        qs = sorted(pmap.keys())
        for q in qs:
            ch = pmap[q]
            if ch == "X":
                psi, i1 = step_1q(apply_1q(psi, H2, q, n_q), q, n_q, f1, i1)
            elif ch == "Y":
                psi = apply_1q(psi, SDG2, q, n_q)
                psi, i1 = step_1q(apply_1q(psi, H2, q, n_q), q, n_q, f1, i1)
        for i in range(len(qs) - 1):
            psi, i2 = step_2q(apply_c_u(psi, X2, qs[i], qs[i + 1], n_q), qs[i], qs[i + 1], n_q, f2, i2)
        # TRUE CONTINUOUS NON-CLIFFORD R_Z(2 * sign * angle) on pivot qs[-1]!
        psi, i1 = step_1q(apply_1q(psi, rz(ang), qs[-1], n_q), qs[-1], n_q, f1, i1)
        for i in range(len(qs) - 2, -1, -1):
            psi, i2 = step_2q(apply_c_u(psi, X2, qs[i], qs[i + 1], n_q), qs[i], qs[i + 1], n_q, f2, i2)
        for q in qs:
            ch = pmap[q]
            if ch == "X":
                psi, i1 = step_1q(apply_1q(psi, H2, q, n_q), q, n_q, f1, i1)
            elif ch == "Y":
                psi = apply_1q(psi, H2, q, n_q)
                psi, i1 = step_1q(apply_1q(psi, S2, q, n_q), q, n_q, f1, i1)

    # EXPLICIT ANCILLA SYNDROME EXTRACTION (n_tot = n_q + 1 qubits, anc = n_q!)
    p_acc = 1.0
    n_tot = n_q + 1
    anc = n_q
    for st in stabs:
        # Tensor data state with fresh physical ancilla |0> (reset with X_ERROR(2p))
        psi_ext = np.zeros(1 << n_tot, dtype=np.complex128)
        psi_ext[0::2] = psi  # ancilla is last qubit (bit 0 in reshape (2,)*n_tot -> index 0)
        if fr.get(ir, False):
            psi_ext = apply_1q(psi_ext, X2, anc, n_tot)
        ir += 1
        psi_ext, is1 = step_1q(apply_1q(psi_ext, H2, anc, n_tot), anc, n_tot, fs1, is1)
        # Apply physical controlled-Pauli gates from anc -> data (full ancilla hook propagation!)
        for q in sorted(st.keys()):
            U_p = PAULI_MAP[st[q]]
            psi_ext, is2 = step_2q(apply_c_u(psi_ext, U_p, anc, q, n_tot), anc, q, n_tot, fs2, is2)
        psi_ext, is1 = step_1q(apply_1q(psi_ext, H2, anc, n_tot), anc, n_tot, fs1, is1)
        if fm.get(im, False):
            psi_ext = apply_1q(psi_ext, X2, anc, n_tot)
        im += 1
        # Project ancilla onto |0> (post-selection!) and trace out ancilla
        psi_0 = psi_ext[0::2].copy()
        pr = float(np.vdot(psi_0, psi_0).real)
        p_acc *= pr
        if p_acc < 1e-12:
            return np.zeros_like(psi), 0.0, (i1, i2, ir, is1, is2, im)
        psi = psi_0 / math.sqrt(pr)

    return psi, p_acc, (i1, i2, ir, is1, is2, im)


def run_non_clifford_dimer_benchmark(
    p_list: list[float] = (1e-4, 5e-4, 1e-3, 2e-3),
    shots: int = 5000,
    theta_t: float = 0.37,
    theta_U: float = 0.53,
    theta_V: float = 0.21,
    seed: int = 2026,
) -> dict:
    """
    Exact apples-to-apples non-Clifford continuous Hubbard dimer benchmark:
      1. Prepares IDENTICAL logical 4-mode state |psi_0>_L across JW, PACF [[6,4,2]], GSE [[8,4,2]].
      2. Certifies identical non-zero ||H_hop_up |psi_0>||, ||H_hop_dn |psi_0>|| across all 3 (<1e-12).
      3. Certifies identical ideal continuous Trotter statevector vs encoded JW (<1e-12).
      4. Measures post-selected true state infidelity (1 - F) with EXPLICIT ancilla hook propagation.
    """
    encs = build_dimer_encodings()
    rng_init = np.random.default_rng(7)
    psi_logical_0 = rng_init.normal(size=16) + 1j * rng_init.normal(size=16)
    psi_logical_0 /= float(np.linalg.norm(psi_logical_0))

    # Build exact 4-qubit JW reference ideal state & hopping norms
    M_jw = build_fock_isometry(encs["JW_Reference"])
    psi_jw_0 = M_jw @ psi_logical_0
    psi_jw_ideal, _, _ = apply_trotter_with_explicit_ancilla(
        psi_jw_0, 4, encs["JW_Reference"]["terms"], [], theta_t, theta_U, theta_V, None
    )
    psi_logical_ideal = M_jw.conj().T @ psi_jw_ideal

    def hop_norm(cfg: dict, psi_state: np.ndarray, kind: str) -> float:
        acc = np.zeros_like(psi_state)
        for k, sgn, pm in cfg["terms"]:
            if k == kind:
                acc += apply_pauli_str(psi_state, pm, cfg["n_q"], sign=sgn)
        return float(np.linalg.norm(acc))

    jw_hop_up = hop_norm(encs["JW_Reference"], psi_jw_0, "hop_up")
    jw_hop_dn = hop_norm(encs["JW_Reference"], psi_jw_0, "hop_dn")
    assert jw_hop_up > 0.5 and jw_hop_dn > 0.5

    out = {
        "theta_t_rad": theta_t,
        "theta_U_rad": theta_U,
        "theta_V_rad": theta_V,
        "shots_per_point": shots,
        "explicit_ancilla_simulated": True,
        "jw_reference_hop_norms": {"spin_up": round(jw_hop_up, 6), "spin_dn": round(jw_hop_dn, 6)},
        "models": {},
    }

    for name in ("PACF_Bilayer_Dimer", "GSE_Bilayer_Dimer"):
        cfg = encs[name]
        n_q = cfg["n_q"]
        M_enc = build_fock_isometry(cfg)
        psi0 = M_enc @ psi_logical_0

        # STRICT EQUIVALENCE ASSERTIONS AGAINST 4-QUBIT JORDAN-WIGNER!
        hu = hop_norm(cfg, psi0, "hop_up")
        hd = hop_norm(cfg, psi0, "hop_dn")
        assert abs(hu - jw_hop_up) < 1e-11, f"{name}: spin-up hop norm mismatch {hu} vs JW {jw_hop_up}"
        assert abs(hd - jw_hop_dn) < 1e-11, f"{name}: spin-dn hop norm mismatch {hd} vs JW {jw_hop_dn}"

        psi_ideal, acc0, counts = apply_trotter_with_explicit_ancilla(
            psi0, n_q, cfg["terms"], cfg["stabs"], theta_t, theta_U, theta_V, None
        )
        assert abs(acc0 - 1.0) < 1e-12
        psi_expected = M_enc @ psi_logical_ideal
        prop_fid = float(abs(np.vdot(psi_expected, psi_ideal)) ** 2)
        assert abs(prop_fid - 1.0) < 1e-11, f"{name}: Trotter propagator mismatch vs JW! fid={prop_fid}"

        n1, n2, nr, ns1, ns2, nm = counts
        pts = {}
        for p in p_list:
            rng = np.random.default_rng(seed + int(round(p * 1e6)))
            acc_sum = 0.0
            infid_sum = 0.0
            for _ in range(shots):
                flts = _sample_explicit_ancilla_faults(n1, n2, nr, ns1, ns2, nm, p, rng)
                if flts is None:
                    acc_sum += 1.0
                    continue
                psi_out, pa, _ = apply_trotter_with_explicit_ancilla(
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
            "n_qubits_data": n_q,
            "n_qubits_with_ancilla": n_q + 1,
            "q_per_so": cfg["q_per_so"],
            "w_U": cfg["w_U"],
            "trotter_cnots": n2,
            "syndrome_2q_gates": ns2,
            "total_2q_gates": n2 + ns2,
            "hop_norms_vs_jw": {"spin_up": round(hu, 6), "spin_dn": round(hd, 6)},
            "ideal_trotter_fidelity_vs_jw": round(prop_fid, 12),
            "points": pts,
        }
    return out


if __name__ == "__main__":
    res = run_non_clifford_dimer_benchmark()
    print(f"JW Reference hop norms: {res['jw_reference_hop_norms']} (explicit_ancilla={res['explicit_ancilla_simulated']})")
    for nm, info in res["models"].items():
        pts = " | ".join(f"p={k}: 1-F={v['state_infidelity']:.5f} ({v['acc_pct']:.1f}%)" for k, v in info["points"].items())
        print(
            f"{nm:20s} | N={info['n_qubits_data']}+1a ({info['q_per_so']:.3f}) | wU={info['w_U']} | "
            f"2Q={info['trotter_cnots']}+{info['syndrome_2q_gates']}={info['total_2q_gates']:2d} | "
            f"JW_fid={info['ideal_trotter_fidelity_vs_jw']:.12f} | {pts}"
        )
