#!/usr/bin/env python3
"""
Fast end-to-end verification runner for both companion papers.

Runs the core standalone compilers and exact algebraic/rational certificates
(total runtime ~2-3 minutes on a modern laptop). Pass --full to also run the
two heavy outward-rounded interval branch-and-bound certificates (the 128-orthant
hardware FE_UPWARD C proof for Paper I Theorem 5 and the 928-box 50-digit
mpmath.iv proof for Paper II Theorem 7(i), ~10-15 minutes combined on 8+ cores).
"""

import os
import subprocess
import sys
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

QUICK_SUITE = [
    ("Paper I: Fixed-skeleton compilers (20 modes, n=3..5)",
     "paper1_synthesis/verify_compilers_blackbox.py", []),
    ("Paper I: 10-CNOT SO(8), 80-CNOT SO(16), downstream, SymPy 6-CNOT, Jarlskog",
     "paper1_synthesis/verify_paper1_theorems.py", []),
    ("Paper I: Three-reflection 8-CNOT multiplexor (adversarial degenerate tests)",
     "paper1_synthesis/verify_three_reflections.py", []),
    ("Paper II: Exact SO(8) Jacobian determinant & rank 28/28 (all 29 deletions)",
     "paper2_reachability/verify_so8_rank_exact.py", []),
    ("Paper II: SO(8) triality ring, balance law, and V_* Clifford target",
     "paper2_reachability/verify_so8_ring_structure.py", []),
    ("Paper II: Exact SU(4) 1/348 & 1/900 wall certificate (Theorem 4)",
     "paper2_reachability/verify_su4_1_348_bound.py", []),
    ("Paper II: Exact SU(4) global image Phi>=0, Dickson, rigidity, CP^3, F_flag",
     "paper2_reachability/verify_paper2_global_walls.py", []),
    ("Paper II: Flag-manifold degree zero Pfaffian base case (Theorem 2)",
     "paper2_reachability/verify_flag_degree_zero.py", []),
    ("Paper II: Exact Gr(4,8) 2744-box Bernstein wall certificate (Theorem 6)",
     "paper2_reachability/verify_gr48_bernstein.py", []),
    ("Paper II: Exact Gr(4,8) rank 32/32 across all 16 pinched layouts",
     "paper2_reachability/verify_gr48_rank_exact.py", []),
    ("Paper II: Exact Q/F_p fold certificates for WKK SU(8) & SU(16)",
     "paper2_reachability/verify_folds_exact.py", []),
]


def main():
    full_mode = "--full" in sys.argv
    suite = list(QUICK_SUITE)
    if full_mode:
        for i, (label, rel, args) in enumerate(suite):
            if rel in ("paper1_synthesis/verify_paper1_theorems.py",
                       "paper2_reachability/verify_paper2_global_walls.py"):
                suite[i] = (label + " [--full]", rel, ["--full"])

    print(f"Running {len(suite)} verification scripts ({'FULL' if full_mode else 'QUICK'} mode)...\n")
    t_start = time.time()
    results = []
    for label, rel, args in suite:
        script_path = os.path.join(REPO_DIR, rel)
        print(f"==> {label}")
        print(f"    python3 {rel} {' '.join(args)}".rstrip())
        t0 = time.time()
        proc = subprocess.run([sys.executable, script_path] + args, cwd=REPO_DIR)
        dt = time.time() - t0
        ok = proc.returncode == 0
        results.append((label, ok, dt))
        print(f"    [{'PASS' if ok else 'FAIL'}] ({dt:.1f}s)\n")
        if not ok:
            print(f"Stopped on failure in {rel}.")
            sys.exit(proc.returncode)

    print("=" * 72)
    if full_mode:
        print(f"Passed {len(results)}/{len(results)} full checks (including both interval BnB proofs) in {time.time() - t_start:.1f}s.")
    else:
        print(f"Passed {len(results)}/{len(results)} quick checks in {time.time() - t_start:.1f}s (2 interval BnB proofs skipped; pass --full to include them).")
    print("=" * 72)


if __name__ == "__main__":
    main()
