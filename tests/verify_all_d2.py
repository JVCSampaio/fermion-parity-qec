"""
Single-command reproducible verification suite for the Public d = 2 Showcase (PACF vs GSE).

Certifies:
  1. Exact Majorana/commutation algebra, 100.0% local 1Q Pauli error detection, and explicit
     weight-2 logical witness (exact d = 2) across all 7 single-spin, bilayer, and open planar
     PACF/GSE encodings + Open Planar finite-size scaling (L = 6, 12 -> r_inf = 19/12).
  2. Exact 0/0 weight-1 undetectable DEM hooks (d_circ = 2, zero flag qubits) in Stim 1.16.0
     across ALL 7 Table-1 configurations (plus 4x4 Z-tetromino).
  3. Live Stim 1.16.0 spinful 2D Fermi-Hubbard 6x6 Periodic Torus (Clifford-frame CNOT-ladder
     benchmark) with separate Z/X sector rates, exact Clopper-Pearson 95% CIs, and exact
     analytical first-order DEM coefficients c1_Z, c1_X, c1_union.
  4. Live Stim 1.16.0 Open Planar 6x6 Chip (zero torus wraparound, 1.500 q/so) with separate
     Z/X rates, exact 95% CIs, and c1.
  5. Idle-noise sensitivity audit (p_idle = p/10 per stabilizer extraction depth layer) comparing
     GSE (max_w_S=8) vs PACF BW 2x3 (max_w_S=13) vs PACF BW 3x3 (max_w_S=19).
  6. Exact complex128 statevector continuous NON-CLIFFORD evolution exp(-i theta H) on a 2-site
     spinful Hubbard dimer (theta_t=0.37, theta_U=0.53 rad): PACF [[6,4,2]] vs GSE [[8,4,2]].

Writes complete machine-readable audited JSON to `results/verified_d2_results.json`.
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

from symplectic_core import verify_fermionic_algebra_and_d2, pauli_weight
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
    build_scheduled_memory_circuit,
    count_weight1_undetectable_dem_errors,
)
from symplectic_core import extract_complete_logical_pair
from non_clifford_dimer import run_non_clifford_dimer_benchmark


def main() -> None:
    t0 = time.time()
    print("=" * 120)
    print(f"PACF PUBLIC SHOWCASE (d = 2) — FULL STANDALONE VERIFICATION SUITE (Stim {stim.__version__})")
    print("=" * 120)

    results: dict = {
        "stim_version": stim.__version__,
        "algebra_certifications": [],
        "open_planar_scaling": [],
        "zero_hook_memory_dem": [],
        "spinful_hubbard_torus_6x6": [],
        "spinful_hubbard_open_planar_6x6": [],
        "idle_noise_sensitivity_6x6": [],
        "non_clifford_dimer_statevector": {},
    }

    # ------------------------------------------------------------------
    # 1. ALGEBRAIC & EXACT d = 2 CERTIFICATIONS (+ OPEN PLANAR SCALING)
    # ------------------------------------------------------------------
    print("\n[1/6] Exact Symplectic Algebra, Explicit w=2 Witness & Local d = 2 Certifications")
    alg_specs = []

    nm_g6, nq_g6, V_g6, E_g6, Sl_g6, Sa_g6 = build_gse_1spin_torus(6)
    alg_specs.append(("GSE 1-Spin 6x6 Torus (baseline)", nm_g6, nq_g6, V_g6, E_g6, Sl_g6, Sa_g6, None))

    nm1_23, nq1_23, V1_23, E1_23, Sl1_23, Sa1_23, f1_23 = build_pacf_1spin_torus(6, build_brickwall_patches(6, 2, 3, 1))
    alg_specs.append(("PACF 1-Spin All-XY BW 2x3 (6x6)", nm1_23, nq1_23, V1_23, E1_23, Sl1_23, Sa1_23, None))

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
        assert rep["det_1q_pct"] == 100.0 and rep["w2_logical_witness_found"] and rep["d_exact"] == 2
        results["algebra_certifications"].append(rep)
        u_str = f"{rep['avg_w_U']:.1f}" if rep["avg_w_U"] is not None else "n/a"
        print(
            f"  PASS | {name:38s} | N={rep['n_qubits']:3d} ({rep['q_per_mode']:5.3f} q/m) | "
            f"w_hop={rep['avg_w_hop']:5.3f}/{rep['max_w_hop']} | w_U={u_str:>3s} | "
            f"w_S={rep['avg_w_S_local']:4.2f}/{rep['max_w_S_local']:<2d} | w2_wit=YES | d=2"
        )

    # Open planar scaling audit (L=6, 12 constructive + asymptotic formula r_inf = 19/12 = 1.5833)
    for L_sc in (6, 12):
        nm_s, nq_s, _, _, Sl_s, _, _, _ = build_open_planar_bilayer_pacf(L_sc, 2, 3)
        row_sc = {
            "L": L_sc, "n_modes": nm_s, "n_qubits": nq_s, "q_per_so": round(nq_s / nm_s, 4),
            "r_asymptotic": round(19.0 / 12.0, 4), "max_w_S_incl_perimeter": int(max(pauli_weight(s) for s in Sl_s)),
        }
        results["open_planar_scaling"].append(row_sc)
        print(f"  SCALE| Open Planar 2x3 L={L_sc:2d}: {nm_s:3d} so -> {nq_s:3d} q ({row_sc['q_per_so']:.4f} q/so -> r_inf=1.5833, max_w_S={row_sc['max_w_S_incl_perimeter']})")

    # ------------------------------------------------------------------
    # 2. COMPLETE ZERO-HOOK DEM CERTIFICATION FOR ALL TABLE-1 CONFIGS
    # ------------------------------------------------------------------
    print("\n[2/6] Live Stim 1.16.0 Zero-Hook DEM Certification (ALL 7 Table-1 Configs + 4x4 Z-Tetromino)")
    p_mem = [2e-4, 5e-4, 1e-3]

    nm4, nq4, V4, E4, Sl4, Sa4, f4 = build_pacf_1spin_torus(4, build_ztetromino_patches(4))
    sch4 = find_zero_hook_schedule(nq4, Sl4, np.array(Sa4, dtype=np.uint8), f4)
    sch1_23 = find_zero_hook_schedule(nq1_23, Sl1_23, np.array(Sa1_23, dtype=np.uint8), f1_23)
    sch6 = find_zero_hook_schedule(nq6, Sl6, np.array(Sa6, dtype=np.uint8), f6_33)
    sch_bi23 = find_zero_hook_schedule(nq_bi23, Sl_bi23, np.array(Sa_bi23, dtype=np.uint8), f_bi23)
    sch_bi33 = find_zero_hook_schedule(nq_bi33, Sl_bi33, np.array(Sa_bi33, dtype=np.uint8), f_bi33)
    sch_op = find_zero_hook_schedule(nq_op, Sl_op, np.array(Sa_op, dtype=np.uint8), f_op)

    sch_g6 = [[(q, int(sl[q]), int(sl[nq_g6 + q])) for q in range(nq_g6) if (sl[q] or sl[nq_g6 + q])] for sl in Sl_g6]
    sch_gbi = [[(q, int(sl[q]), int(sl[nq_gbi + q])) for q in range(nq_gbi) if (sl[q] or sl[nq_gbi + q])] for sl in Sl_gbi]

    # Full Monte Carlo memory sweep on the 4 core configs + exact DEM 0/0 certification on the remaining 4!
    for lbl, nq, Sl, sch, Sa in [
        ("PACF 1-Spin 4x4 Z-Tetromino (Zero-Hook)", nq4, Sl4, sch4, Sa4),
        ("GSE 1-Spin 6x6 Torus (baseline)", nq_g6, Sl_g6, sch_g6, Sa_g6),
        ("PACF 1-Spin 6x6 BW 3x3 (Zero-Hook)", nq6, Sl6, sch6, Sa6),
        ("PACF Bilayer 6x6 BW 3x3 (Zero-Hook)", nq_bi33, Sl_bi33, sch_bi33, Sa_bi33),
    ]:
        res = benchmark_zero_hook_memory(lbl, nq, Sl, sch, Sa, p_mem, n_shots=50000)
        assert res["w1_dem_hooks_Z"] == 0 and res["w1_dem_hooks_X"] == 0 and res["d_circ_certified"] == 2
        results["zero_hook_memory_dem"].append(res)
        pts = " | ".join(
            f"p={k}: pZ={v['p_L_Z']:.5f}+pX={v['p_L_X']:.5f}={v['p_L_union']:.5f} ({v['acc_pct']:4.1f}%)"
            for k, v in res["points"].items()
        )
        print(f"  PASS | {lbl:40s} | DEM=0/0 (d_circ=2) | {pts}")

    # Certify the remaining 4 Table-1 configurations directly in Stim's exact DEM (0/0 hooks!)
    for lbl, nq, Sl, sch, Sa in [
        ("PACF 1-Spin 6x6 BW 2x3 (Zero-Hook)", nq1_23, Sl1_23, sch1_23, Sa1_23),
        ("GSE Spinful Bilayer 6x6 Torus", nq_gbi, Sl_gbi, sch_gbi, Sa_gbi),
        ("PACF Bilayer 6x6 BW 2x3 (Zero-Hook)", nq_bi23, Sl_bi23, sch_bi23, Sa_bi23),
        ("PACF Open Planar Bilayer 2x3 (6x6)", nq_op, Sl_op, sch_op, Sa_op),
    ]:
        S_ind, L_Z, L_X = extract_complete_logical_pair(nq, np.array(Sa, dtype=np.uint8))
        w1_z = count_weight1_undetectable_dem_errors(build_scheduled_memory_circuit(nq, Sl, sch, S_ind, L_Z, 1e-3))
        w1_x = count_weight1_undetectable_dem_errors(build_scheduled_memory_circuit(nq, Sl, sch, S_ind, L_X, 1e-3))
        assert w1_z == 0 and w1_x == 0, f"{lbl}: non-zero DEM hooks ({w1_z}/{w1_x})!"
        results["zero_hook_memory_dem"].append({
            "label": lbl, "n_qubits": int(nq), "w1_dem_hooks_Z": w1_z, "w1_dem_hooks_X": w1_x, "d_circ_certified": 2,
        })
        print(f"  PASS | {lbl:40s} | DEM=0/0 (d_circ=2, exact DEM certified)")

    # ------------------------------------------------------------------
    # 3. SPINFUL 2D FERMI-HUBBARD 6x6 PERIODIC TORUS SHOWDOWN (+ EXACT c1)
    # ------------------------------------------------------------------
    print("\n[3/6] Live Stim 1.16.0 Spinful 6x6 Torus (Clifford-Frame CNOT-Ladder Benchmark, Exact c1 + 95% CIs)")
    p_hub = [1e-4, 5e-4, 1e-3]
    for lbl, nm, nq, V, E, sp, Sl, Sa, sch in [
        ("GSE Bilayer 6x6 Torus (baseline)", nm_gbi, nq_gbi, V_gbi, E_gbi, sp_gbi, Sl_gbi, Sa_gbi, None),
        ("PACF Bilayer 6x6 BW 2x3 (Zero-Hook)", nm_bi23, nq_bi23, V_bi23, E_bi23, sp_bi23, Sl_bi23, Sa_bi23, sch_bi23),
        ("PACF Bilayer 6x6 BW 3x3 (Zero-Hook)", nm_bi33, nq_bi33, V_bi33, E_bi33, sp_bi33, Sl_bi33, Sa_bi33, sch_bi33),
    ]:
        res = benchmark_spinful_hubbard(lbl, nm, nq, V, E, sp, Sl, Sa, p_hub, n_shots=25000, schedules=sch)
        results["spinful_hubbard_torus_6x6"].append(res)
        pts = " | ".join(
            f"p={k}: Z={v['p_L_Z']:.4f}+X={v['p_L_X']:.4f} (U={v['p_L_union']:.4f}, acc={v['acc_pct']:4.1f}%)"
            for k, v in res["points"].items()
        )
        print(
            f"  DONE | {lbl:36s} | N={res['n_qubits']:3d} | CNOT={res['cnot_total']} | "
            f"c1={res['c1_union']:5.1f} (Z:{res['c1_Z']:.1f}/X:{res['c1_X']:.1f}) | {pts}"
        )

    # Non-flaky deterministic structural + exact DEM c1 assertions (immune to MC sampling noise!)
    gse_t, p23_t, p33_t = results["spinful_hubbard_torus_6x6"]
    assert p33_t["n_qubits"] < gse_t["n_qubits"] and p33_t["cnot_total"] < gse_t["cnot_total"]
    assert p23_t["c1_union"] < p33_t["c1_union"] < gse_t["c1_union"]
    print(f"  >> ASSERT PASS (Deterministic DEM): c1(PACF 2x3)={p23_t['c1_union']} < c1(PACF 3x3)={p33_t['c1_union']} < c1(GSE)={gse_t['c1_union']}!")

    # ------------------------------------------------------------------
    # 4. OPEN PLANAR 6x6 HARDWARE CHIP (ZERO TORUS WRAPAROUND!)
    # ------------------------------------------------------------------
    print("\n[4/6] Live Stim 1.16.0 Open Planar 6x6 Chip (ZERO Torus Wraparound, 1.500 q/so, Exact c1 + 95% CIs)")
    nm_og, nq_og, V_og, E_og, Sl_og, Sa_og, sp_og = build_open_planar_bilayer_gse(6)
    for lbl, nm, nq, V, E, sp, Sl, Sa, sch in [
        ("Open Planar GSE Bilayer 6x6", nm_og, nq_og, V_og, E_og, sp_og, Sl_og, Sa_og, None),
        ("Open Planar PACF Bilayer 2x3 (6x6)", nm_op, nq_op, V_op, E_op, sp_op, Sl_op, Sa_op, sch_op),
    ]:
        res = benchmark_spinful_hubbard(lbl, nm, nq, V, E, sp, Sl, Sa, p_hub, n_shots=25000, schedules=sch)
        results["spinful_hubbard_open_planar_6x6"].append(res)
        pts = " | ".join(
            f"p={k}: Z={v['p_L_Z']:.4f}+X={v['p_L_X']:.4f} (U={v['p_L_union']:.4f}, acc={v['acc_pct']:4.1f}%)"
            for k, v in res["points"].items()
        )
        print(
            f"  DONE | {lbl:36s} | N={res['n_qubits']:3d} | CNOT={res['cnot_total']} | "
            f"c1={res['c1_union']:5.1f} (Z:{res['c1_Z']:.1f}/X:{res['c1_X']:.1f}) | {pts}"
        )

    # ------------------------------------------------------------------
    # 5. IDLE-NOISE SENSITIVITY AUDIT (p_idle = p/10 PER max_w_S LAYER!)
    # ------------------------------------------------------------------
    print("\n[5/6] Honest Idle-Noise Sensitivity Audit (p_idle = p/10 per max_w_S depth layer during extraction)")
    for lbl, nm, nq, V, E, sp, Sl, Sa, sch in [
        ("GSE Torus (max_w_S=8, idle=p/10)", nm_gbi, nq_gbi, V_gbi, E_gbi, sp_gbi, Sl_gbi, Sa_gbi, None),
        ("PACF BW 2x3 (max_w_S=13, idle=p/10)", nm_bi23, nq_bi23, V_bi23, E_bi23, sp_bi23, Sl_bi23, Sa_bi23, sch_bi23),
        ("PACF BW 3x3 (max_w_S=19, idle=p/10)", nm_bi33, nq_bi33, V_bi33, E_bi33, sp_bi33, Sl_bi33, Sa_bi33, sch_bi33),
    ]:
        res = benchmark_spinful_hubbard(lbl, nm, nq, V, E, sp, Sl, Sa, [5e-4], n_shots=15000, schedules=sch, idle_ratio=0.1)
        results["idle_noise_sensitivity_6x6"].append(res)
        v = res["points"]["5e-04"]
        print(
            f"  IDLE | {lbl:36s} | max_w_S={res['max_w_S']:2d} | c1={res['c1_union']:5.1f} | "
            f"p=5e-4: pL_union={v['p_L_union']:.4f} (Z:{v['p_L_Z']:.4f}, X:{v['p_L_X']:.4f}), acc={v['acc_pct']:4.1f}%"
        )

    # ------------------------------------------------------------------
    # 6. EXACT CONTINUOUS NON-CLIFFORD STATEVECTOR HUBBARD DIMER (JW-ISOMORPHIC + EXPLICIT ANCILLA)
    # ------------------------------------------------------------------
    print("\n[6/6] Exact Complex128 Non-Clifford Continuous Evolution exp(-i theta H) (JW-Isomorphic + Explicit Ancilla)")
    nc_res = run_non_clifford_dimer_benchmark(p_list=[1e-4, 5e-4, 1e-3, 2e-3], shots=5000, theta_t=0.37, theta_U=0.53)
    results["non_clifford_dimer_statevector"] = nc_res
    print(f"  REF  | JW 4q hop norms: spin_up={nc_res['jw_reference_hop_norms']['spin_up']}, spin_dn={nc_res['jw_reference_hop_norms']['spin_dn']} (explicit_ancilla=True)")
    for nm, info in nc_res["models"].items():
        pts = " | ".join(f"p={k}: 1-F={v['state_infidelity']:.5f} ({v['acc_pct']:.1f}%)" for k, v in info["points"].items())
        print(
            f"  DONE | {nm:20s} | N={info['n_qubits_data']}+1a ({info['q_per_so']:.3f}) | wU={info['w_U']} | "
            f"2Q={info['total_2q_gates']:2d} | JW_fid={info['ideal_trotter_fidelity_vs_jw']:.12f} | {pts}"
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
