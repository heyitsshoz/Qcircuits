# Optimal Multi-Qubit Unitary Synthesis & Global Reachability Walls

Standalone compilers and exact verification code accompanying two companion manuscripts by Yusuf Tahir (Krea University):

1. **Paper I:** *Thirteen CNOTs for every real three-qubit gate, and exact unitary synthesis with $(5/12)\,4^n$ CNOTs*
2. **Paper II:** *Full Jacobian rank does not make a parameter-optimal quantum circuit universal*

All synthesis constructions, the $(5/12)\,4^n$ bound, the 13- and 10-CNOT $\mathrm{SO}(8)$ compilers, the degree-zero and Dickson quotient theorems, and the $\mathrm{SO}(8)$ ring winding-number wall are analytic proofs. The scripts here provide:

- Standalone fixed-skeleton compilers for every mode in Paper I, independently audited gate by gate.
- Exact symbolic, rational ($\mathbb{Q}$, $\mathbb{Q}(i)$, $\mathbb{Z}[w,u]$), finite-field ($\mathbb{F}_p[i]$), and outward-rounded interval certificates backing the computer-assisted algebraic walls and fold proofs in Papers I and II.

## Quick Start

```bash
pip install -r requirements.txt
python3 run_quick_checks.py
```

`run_quick_checks.py` runs the core compiler audits and exact algebraic/rational certificates in roughly 5 to 10 minutes. To also execute the two additional outward-rounded interval branch-and-bound certificates (Paper I Theorem 5 and Paper II Theorem 7(i), requiring `gcc` with OpenMP), run:

```bash
python3 run_quick_checks.py --full
```

---

## Repository Map

### Paper I: Constructive Compilers & Bounds (`paper1_synthesis/`)

| File | Paper I Result | What It Verifies |
|---|---|---|
| `compilers.py` | Theorems 1, 3, 4, 6; Cor. 2 | Standalone fixed-skeleton compilers for all 20 modes: 13-CNOT real $\mathrm{SO}(8)$, 16/17-CNOT $\mathrm{U}(8)$, 84/85-CNOT $\mathrm{U}(16)$, 380/381-CNOT $\mathrm{U}(32)$, 7/8-CNOT multiplexors, 9-CNOT $\mathrm{Gr}(4,8)$, and 82/83-CNOT generalized multiplexors. |
| `so8_10cnot_compiler.py` | Theorem 2 | Closed-form exact 10-CNOT compiler for $\mathrm{SO}(8)$ with $\mathrm{SU}(2)$ single-qubit gates on one fixed skeleton. |
| `so16_80cnot_compiler.py` | Theorem 7 | Block-level factorization and literal gate-level 80-CNOT (up to diagonal) / 81-CNOT (exact) $\mathrm{SO}(16)$ compiler (calling `compilers.py`), plus $\det U = -1$ obstruction and diagonal repair. |
| `verify_compilers_blackbox.py` | Table II | Independent gate-by-gate matrix rebuild auditing declared CNOT skeletons and Frobenius errors ($\le 10^{-12}$) on Haar-random and degenerate targets. |
| `verify_paper1_theorems.py` | Theorems 2, 5, 7; Cor. 1; Sec. VI | Checks 10-CNOT $\mathrm{SO}(8)$ (211 targets), block-level and literal gate-level 80/81-CNOT $\mathrm{SO}(16)$, Corollary 1 recurrence formulas plus literal $n=3$ 9-CNOT block-encoding and 13-CNOT isometry gate builds, 6-CNOT SymPy checks (Case 2, $V_{\star,\mathrm{mux}}$, $S_C$, Orbits 0, 3..5), the obstruction to balancing a single block by a diagonal alone (based on a Jarlskog invariant, $e_1e_2/e_3 = 8425/45289 + \frac{103680}{588757}i$), the $(5,5,8)$ walk, and the pin-budget lemma. Pass `--full` to also compile and run the 128-orthant C interval BnB. |
| `verify_three_reflections.py` | Theorem 4(i), App. C | Adversarial tests of the three-reflection 8-CNOT exact multiplexor factorization on degenerate spectra. |
| `verify_s82_newton_kantorovich.py` | Sec. VI | Exact rational Newton–Kantorovich certificates for 82-CNOT synthesis of the CKM target and two random Gaussian-rational targets. |
| `mux6_impossibility/` | Theorem 5, App. D (Paper II Thm. 7(ii)) | Symbolic and interval checks for the 6-CNOT multiplexor impossibility theorem: `verify_case2_and_sc.py` (symbolic identities for the 704 Case 2 layouts and Orbit 1 $S_C$), `verify_sympy_witness.py` (Sylvester minors and $V_{\mathrm{perm}}$ cubic), `verify_sympy_five_orbits.py` (Orbits 0, 3a, 3b, 4, 5), and `prove_sd_wall_bnb.c` (hardware IEEE-754 `FE_UPWARD`, zero-FMA interval branch-and-bound over all 128 orthants of $\mathcal{I}_1/\{\pm 1\}$ for $S_D$). |

To compile and run the C interval prover directly (verifies 0 FMA instructions):
```bash
gcc -O2 -frounding-math -ffp-contract=off -mno-fma -fopenmp \
    paper1_synthesis/mux6_impossibility/prove_sd_wall_bnb.c -lm -o bnb_sd
./bnb_sd
```

---

### Paper II: Global Reachability Walls, Topology & Folds (`paper2_reachability/`)

| File | Paper II Result | What It Verifies |
|---|---|---|
| `verify_so8_rank_exact.py` | Theorem 3, Cor. 2 | Exact rational Jacobian rank $28/28$ for all 29 single-rotation deletions of the $\mathrm{SO}(8)$ brick wall, and the exact determinant $\pm 2^{113}3^{36}7^{15}\cdot 1201\cdot 1459\cdot 637321/5^{118}$. |
| `verify_so8_ring_structure.py` | Theorem 3, App. A | Verifies the Clifford relations, all 784 brackets of the triality isomorphism $\varphi$, ring edge assignments, light cones, and the winding balance law. |
| `verify_su4_1_348_bound.py` | Theorem 4, Cor. 3, App. B | Exact rational verification of the two-CZ identities, closed forms, $1/348$ bound (all four central phases), and $1/900$ phase-invariant bound on $F_2$. |
| `verify_paper2_global_walls.py` | Theorems 5, 7(i,iii); Props. 1, 2, 3 | Exact $\mathbb{Z}[w,u]$ sum-of-squares and Lagrange identities for $\operatorname{im}(F_2)=\{U\in\mathrm{SU}(4):\Phi(U)\ge0\}$, exact $\Phi(V) = -46867573735686144/5^{28}$, Haar volume estimate (200,000 samples), Dickson bound $D_{\max}(n)=2n(2^n-1)$, $\mathrm{SU}(2)/\mathrm{SO}(4)$ rigidity, $\mathbb{CP}^3$ exact QFIM determinants & exact SymPy $9/16$ fidelity attainment, $F_{\mathrm{flag}}$ exact $\mathbb{Q}$ rank 12/12 & identities, and symmetry-forced critical value on 13-CZ brick Pure-D. Pass `--full` to also run all 928 50-digit `mpmath.iv` boxes. |
| `verify_flag_degree_zero.py` | Theorem 2, App. C | Checks the Pfaffian adjugate base case ($N=3$) for topological degree zero on complete flag manifolds. |
| `verify_gr48_bernstein.py` | Theorem 6, App. E | Exact rational Bernstein branch-and-bound over 2,744 boxes certifying $\mathcal{E}_{U_\star}(Q) \ge 14/25$ (chordal wall radius $0.07$). |
| `verify_gr48_rank_exact.py` | Theorem 6, App. E | Exact Gaussian-rational Jacobian rank $32/32$ across all 16 pinched 8-CNOT Grassmannian layouts. |
| `verify_gr48_reach_exact.py` | Sec. VII, App. E | Exact rational Newton–Kantorovich reachability of $[U_\star]$ on the 9-CNOT layout $S_{\mathrm{Gr}}$, and exact chordal distances $< 3\times 10^{-15}$ on unpinched `10221022` and `01010022`. |
| `verify_folds_exact.py` | Sec. VI, Table I, App. D | Exact rational and $\mathbb{F}_p[i]$ ($p=536870879$) Whitney fold certificates for WKK $\mathrm{SU}(8)$, $\mathrm{SU}(16)$, and $\mathrm{SU}(16)'$. |
| `verify_fold_interior_exact.py` | Sec. VI, Table I, App. D | Exact rational Newton–Kantorovich interiority balls ($\rho = 10^{-6}$ for $\mathrm{SU}(8)$, $10^{-9}$ for $\mathrm{SU}(16)$) around the certified fold values. |
| `verify_nonbrick_folds_and_bell_ricochet.py` | Sec. VI, Prop. 5; Paper I Props. 3–6 | Exact finite-field fold certificates on `wc14`, `lin14`, `star14`; exact $\mathbb{Q}$ Bell-ricochet ranks ($\operatorname{rank}_{\mathbb{Q}} dG_{22} = 22$, $\operatorname{rank}_{\mathbb{Q}} d\Phi = 62$); `zcut58` Levi rank collapse; linear-chain bounds across all 7,932 sequences; and closed-form $\mathcal{O}_{\mathrm{tor}}$ checks. |
| `flag_wall_2q/` | Theorem 7(i), App. F | Standalone 50-digit outward-rounded `mpmath.iv` certificate (`verify_flag_wall_mpmath_iv.py`) verifying all 928 exact $\mathbb{Z}$-dyadic boxes in `part1_Vx_star_boxes.txt` ($\inf \|\Delta F_{\mathrm{flag}} - V_{\star,\mathrm{X}}\|_F \ge 1/100$). |

---

## License

MIT License. See [LICENSE](LICENSE).
