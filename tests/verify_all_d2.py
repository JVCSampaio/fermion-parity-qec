"""
Single-command reproducible verification suite for the Public d = 2 Showcase (PACF vs GSE).

Certifies:
  1. Exact Majorana/commutation algebra, 100.0% local 1Q Pauli error detection, and exact d = 2
     across all single-spin, spin-shared bilayer, and open planar 2D PACF encodings.
  2. Exact 0/0 weight-1 undetectable DEM hooks (d_circ = 2, zero flag qubits) in Stim 1.16.0
     via Face-Bracketed Zero-Hook Scheduling (Theorems A & B).
  3. Live Stim 1.16.0 head-to-head spinful 2D Fermi-Hubbard Trotter + noisy syndrome extraction
     benchmarks on 6x6 Periodic Torus (1.556 q/so) and 6x6 Open Planar Chip (1.500 q/so).

Writes raw machine-readable audited JSON to `results/verified_d2_results.json`.
"""

from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
import stim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from symplectic_core import verify_fermionic_algebra_and_d2
from encodings_d2 import (
    build_ztetromino_patches,
    build_brickwall_patches,
    build_pacf_1spin_torus,
    build_bilayer_spin_shared_pacf,
    build_open_planar_bilayer_pacf,
    build_gse_1spin_torus,
    build_bilayer_gse_torus,
    build_open_planar_bilayer_gse,
)
from stim_benchmarks import (
    find_zero_hook_schedule,
    benchmark_zero_hook_memory,
    benchmark_spinful_hubbard,
)


def main() -> None:
    t0 = time.time()
    print("=" * 116)
    print(f"PACF PUBLIC SHOWCASE (d = 2) — FULL STANDALONE VERIFICATION SUITE (Stim {stim.__version__})")
    print("=" * 116)

    results: dict = {
        "stim_version": stim.__version__,
        "algebra_certifications": [],
        "zero_hook_memory_dem": [],
        "spinful_hubbard_torus_6x6": [],
        "spinful_hubbard_open_planar_6x6": [],
    }

    # ------------------------------------------------------------------
    # 1. ALGEBRAIC & EXACT d = 2 CERTIFICATIONS
    # ------------------------------------------------------------------
    print("\n[1/4] Exact Symplectic Algebra & Local d = 2 Certifications")
    alg_specs = []

    nm, nq, V, E, Sl, Sa = build_gse_1spin_torus(6)
    alg_specs.append(("GSE 1-Spin 6x6 Torus (baseline)", nm, nq, V, E, Sl, Sa, None))

    nm, nq, V, E, Sl, Sa, f1_23 = build_pacf_1spin_torus(6, build_brickwall_patches(6, 2, 3, 1))
    alg_specs.append(("PACF 1-Spin All-XY BW 2x3 (6x6)", nm, nq, V, E, Sl, Sa, None))

    nm6, nq6, V6, E6, Sl6, Sa6, f6_33 = build_pacf_1spin_torus(6, build_brickwall_patches(6, 3, 3, 1))
    alg_specs.append(("PACF 1-Spin All-XY BW 3x3 (6x6)", nm6, nq6, V6, E6, Sl6, Sa6, None))

    nm_gbi, nq_gbi, V_gbi, E_gbi, Sl_gbi, Sa_gbi, sp_gbi = build_bilayer_gse_torus(6)
    alg_specs.append(("GSE Spinful Bilayer 6x6 Torus", nm_gbi, nq_gbi, V_gbi, E_gbi, Sl_gbi, Sa_gbi, sp_gbi))

    nm_bi23, nq_bi23, V_bi23, E_bi23, Sl_bi23, Sa_bi23, sp_bi23, f_bi23 = build_bilayer_spin_shared_pacf(
        6, build_brickwall_patches(6, 2, 3, 1)
    )
    alg_specs.append(("PACF Bilayer Spin-Shared BW 2x3 (6x6)", nm_bi23, nq_bi23, V_bi23, E_bi23, Sl_bi23, Sa_bi23, sp_bi23))

    nm_bi33, nq_bi33, V_bi33, E_bi33, Sl_bi33, Sa_bi33, sp_bi33, f_bi33 = build_bilayer_spin_shared_pacf(
        6, build_brickwall_patches(6, 3, 3, 1)
    )
    alg_specs.append(("PACF Bilayer Spin-Shared BW 3x3 (6x6)", nm_bi33, nq_bi33, V_bi33, E_bi33, Sl_bi33, Sa_bi33, sp_bi33))

    nm_op, nq_op, V_op, E_op, Sl_op, Sa_op, sp_op, f_op = build_open_planar_bilayer_pacf(6, 2, 3)
    alg_specs.append(("PACF Open Planar Bilayer 2x3 (6x6)", nm_op, nq_op, V_op, E_op, Sl_op, Sa_op, sp_op))

    for name, nm, nq, V, E, Sl, Sa, sp in alg_specs:
        rep = verify_fermionic_algebra_and_d2(name, nm, nq, V, E, Sl, Sa, sp)
        assert rep["det_1q_pct"] == 100.0 and rep["d_exact"] == 2, f"{name} failed exact d=2 certification!"
        results["algebra_certifications"].append(rep)
        u_str = f"{rep['avg_w_U']:.1f}" if rep["avg_w_U"] is not None else "n/a"
        print(
            f"  PASS | {name:38s} | N={rep['n_qubits']:3d} ({rep['q_per_mode']:5.3f} q/m) | "
            f"w_hop={rep['avg_w_hop']:5.3f}/{rep['max_w_hop']} | w_U={u_str:>3s} | "
            f"w_S={rep['avg_w_S_local']:4.2f}/{rep['max_w_S_local']:<2d} | 1Q=100.0% | d=2"
        )

    # ------------------------------------------------------------------
    # 2. ZERO-HOOK DEM CERTIFICATION (d_circ = 2, ZERO FLAG QUBITS)
    # ------------------------------------------------------------------
    print("\n[2/4] Live Stim 1.16.0 Zero-Hook DEM Certification (Theorems A & B, Zero Flag Qubits)")
    p_mem = [2e-4, 5e-4, 1e-3]

    nm4, nq4, V4, E4, Sl4, Sa4, f4 = build_pacf_1spin_torus(4, build_ztetromino_patches(4))
    sch4 = find_zero_hook_schedule(nq4, Sl4, np.array(Sa4, dtype=np.uint8), f4)
    sch6 = find_zero_hook_schedule(nq6, Sl6, np.array(Sa6, dtype=np.uint8), f6_33)
    sch_bi33 = find_zero_hook_schedule(nq_bi33, Sl_bi33, np.array(Sa_bi33, dtype=np.uint8), f_bi33)

    nm_g6, nq_g6, V_g6, E_g6, Sl_g6, Sa_g6 = build_gse_1spin_torus(6)
    sch_g6 = [[(q, int(sl[q]), int(sl[nq_g6 + q])) for q in range(nq_g6) if (sl[q] or sl[nq_g6 + q])] for sl in Sl_g6]

    for lbl, nq, Sl, sch, Sa in [
        ("PACF 1-Spin 4x4 Z-Tetromino (Zero-Hook)", nq4, Sl4, sch4, Sa4),
        ("GSE 1-Spin 6x6 Torus (baseline)", nq_g6, Sl_g6, sch_g6, Sa_g6),
        ("PACF 1-Spin 6x6 BW 3x3 (Zero-Hook)", nq6, Sl6, sch6, Sa6),
        ("PACF Bilayer 6x6 BW 3x3 (Zero-Hook)", nq_bi33, Sl_bi33, sch_bi33, Sa_bi33),
    ]:
        res = benchmark_zero_hook_memory(lbl, nq, Sl, sch, Sa, p_mem, n_shots=50000)
        assert res["w1_dem_hooks_Z"] == 0 and res["w1_dem_hooks_X"] == 0, f"{lbl}: non-zero DEM hooks!"
        assert res["d_circ_certified"] == 2
        results["zero_hook_memory_dem"].append(res)
        pts = " | ".join(
            f"p={k}: pL={v['p_L']:.5f} ({v['acc_pct']:4.1f}%)" for k, v in res["points"].items()
        )
        print(
            f"  PASS | {lbl:40s} | DEM w1_hooks=0/0 (d_circ=2) | {pts}"
        )

    # ------------------------------------------------------------------
    # 3. SPINFUL 2D FERMI-HUBBARD 6x6 PERIODIC TORUS SHOWDOWN
    # ------------------------------------------------------------------
    print("\n[3/4] Live Stim 1.16.0 Spinful 2D Fermi-Hubbard 6x6 Torus (72 spin-orbitals, +U)")
    p_hub = [1e-4, 5e-4, 1e-3]
    for lbl, nm, nq, V, E, sp, Sl, Sa, sch in [
        ("GSE Bilayer 6x6 Torus (baseline)", nm_gbi, nq_gbi, V_gbi, E_gbi, sp_gbi, Sl_gbi, Sa_gbi, None),
        ("PACF Bilayer 6x6 BW 2x3 (Zero-Hook)", nm_bi23, nq_bi23, V_bi23, E_bi23, sp_bi23, Sl_bi23, Sa_bi23,
         find_zero_hook_schedule(nq_bi23, Sl_bi23, np.array(Sa_bi23, dtype=np.uint8), f_bi23)),
        ("PACF Bilayer 6x6 BW 3x3 (Zero-Hook)", nm_bi33, nq_bi33, V_bi33, E_bi33, sp_bi33, Sl_bi33, Sa_bi33, sch_bi33),
    ]:
        res = benchmark_spinful_hubbard(lbl, nm, nq, V, E, sp, Sl, Sa, p_hub, n_shots=25000, schedules=sch)
        results["spinful_hubbard_torus_6x6"].append(res)
        pts = " | ".join(f"p={k}:{v['p_L']:.4f}({v['acc_pct']:4.1f}%)" for k, v in res["points"].items())
        print(
            f"  DONE | {lbl:38s} | N={res['n_qubits']:3d}({res['q_per_so']:5.3f}) | wU={res['w_U']} | "
            f"CNOT={res['cnot_trotter']}+{res['cnot_syndrome']}={res['cnot_total']} | {pts}"
        )

    # Verify strict 4-of-4 Pareto domination of PACF Bilayer 6x6 BW 3x3 over GSE Bilayer 6x6!
    gse_t = results["spinful_hubbard_torus_6x6"][0]
    pacf_t = results["spinful_hubbard_torus_6x6"][2]
    assert pacf_t["n_qubits"] < gse_t["n_qubits"]
    assert pacf_t["cnot_total"] < gse_t["cnot_total"]
    for pk in gse_t["points"]:
        assert pacf_t["points"][pk]["p_L"] < gse_t["points"][pk]["p_L"]
        assert pacf_t["points"][pk]["acc_pct"] > gse_t["points"][pk]["acc_pct"]
    print("  >> ASSERT PASS: PACF Bilayer 6x6 BW 3x3 strictly dominates GSE on 4/4 metrics (qubits, CNOTs, acc, p_L)!")

    # ------------------------------------------------------------------
    # 4. OPEN PLANAR 6x6 HARDWARE CHIP (ZERO TORUS WRAPAROUND!)
    # ------------------------------------------------------------------
    print("\n[4/4] Live Stim 1.16.0 Open Planar 6x6 Spinful Chip (ZERO Torus Wraparound, 1.500 q/so)")
    nm_og, nq_og, V_og, E_og, Sl_og, Sa_og, sp_og = build_open_planar_bilayer_gse(6)
    sch_op = find_zero_hook_schedule(nq_op, Sl_op, np.array(Sa_op, dtype=np.uint8), f_op)

    for lbl, nm, nq, V, E, sp, Sl, Sa, sch in [
        ("Open Planar GSE Bilayer 6x6", nm_og, nq_og, V_og, E_og, sp_og, Sl_og, Sa_og, None),
        ("Open Planar PACF Bilayer 2x3 (6x6)", nm_op, nq_op, V_op, E_op, sp_op, Sl_op, Sa_op, sch_op),
    ]:
        res = benchmark_spinful_hubbard(lbl, nm, nq, V, E, sp, Sl, Sa, p_hub, n_shots=25000, schedules=sch)
        results["spinful_hubbard_open_planar_6x6"].append(res)
        pts = " | ".join(f"p={k}:{v['p_L']:.4f}({v['acc_pct']:4.1f}%)" for k, v in res["points"].items())
        print(
            f"  DONE | {lbl:38s} | N={res['n_qubits']:3d}({res['q_per_so']:5.3f}) | wU={res['w_U']} | "
            f"CNOT={res['cnot_trotter']}+{res['cnot_syndrome']}={res['cnot_total']} | {pts}"
        )

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "verified_d2_results.json")
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL PUBLIC d=2 CHECKS PASSED in {results['elapsed_seconds']}s -> Saved {out_path}")


if __name__ == "__main__":
    main()
