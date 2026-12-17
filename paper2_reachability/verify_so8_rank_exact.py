#!/usr/bin/env python3
"""
verify_so8_rank_exact.py -- exact characteristic-0 QQ Jacobian rank (28/28) across
all 29 single-rotation deletions F^{(j)} of the WKK Table-III SO(8) brick wall
(evaluated literally at theta_j = 0), plus exact determinant at t_Pyth.
"""
from fractions import Fraction
import sys
import time
sys.dont_write_bytecode = True
from sympy.polys.domains import QQ
from sympy.polys.matrices import DomainMatrix

t0 = time.time()
I2 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
X2 = [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]]
Z2 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(-1)]]
K2 = [[Fraction(0), Fraction(-1)], [Fraction(1), Fraction(0)]]  # -i Y
P1 = [I2, X2, Z2, K2]

def kron(A, B):
    ra, ca, rb, cb = len(A), len(A[0]), len(B), len(B[0])
    out = [[Fraction(0)] * (ca * cb) for _ in range(ra * rb)]
    for i in range(ra):
        for j in range(ca):
            a = A[i][j]
            if a == 0:
                continue
            for r in range(rb):
                for c in range(cb):
                    b = B[r][c]
                    if b != 0:
                        out[i * rb + r][j * cb + c] = a * b
    return out

def mm(A, B):
    n = len(A)
    out = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = A[i][k]
            if aik == 0:
                continue
            for j in range(n):
                out[i][j] += aik * B[k][j]
    return out

def trp(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]

so8_basis = [
    kron(kron(P1[a0], P1[a1]), P1[a2])
    for a0 in range(4) for a1 in range(4) for a2 in range(4)
    if ((a0 == 3) + (a1 == 3) + (a2 == 3)) % 2 == 1
]
assert len(so8_basis) == 28

def cz8(q0, q1):
    M = [[Fraction(0)] * 8 for _ in range(8)]
    for x in range(8):
        M[x][x] = Fraction(-1) if (((x >> (2 - q0)) & 1) and ((x >> (2 - q1)) & 1)) else Fraction(1)
    return M

CZ01, CZ12 = cz8(0, 1), cz8(1, 2)
Kq = [kron(kron(K2, I2), I2), kron(kron(I2, K2), I2), kron(kron(I2, I2), K2)]

ops = [("ry", 0, 0), ("ry", 1, 1), ("ry", 2, 2)]
idx = 3
for m in range(13):
    a, b = (0, 1) if m % 2 == 0 else (1, 2)
    ops.extend([("cz", a, b), ("ry", a, idx), ("ry", b, idx + 1)])
    idx += 2
assert idx == 29

def ry8(q, tv):
    if tv == 0:
        c, s = Fraction(1), Fraction(0)
    else:
        d = 1 + tv * tv
        c, s = (1 - tv * tv) / d, (2 * tv) / d
    g = [[c, -s], [s, c]]
    return kron(kron(g if q == 0 else I2, g if q == 1 else I2), g if q == 2 else I2)

def eval_qq(t_vals, drop_j):
    mats = []
    for op in ops:
        if op[0] == "cz":
            mats.append(("cz", CZ01 if (op[1], op[2]) == (0, 1) else CZ12))
        else:
            _, q, ki = op
            mats.append(("ry", q, ki, ry8(q, Fraction(0) if ki == drop_j else t_vals[ki])))
    L = len(mats)
    pre = [[[Fraction(1 if i == j else 0) for j in range(8)] for i in range(8)]]
    for op in mats:
        pre.append(mm(op[1] if op[0] == "cz" else op[3], pre[-1]))
    C = pre[L]
    CT = trp(C)
    assert mm(CT, C) == pre[0]
    suf = [[Fraction(1 if i == j else 0) for j in range(8)] for i in range(8)]
    cols = {}
    for k in range(L - 1, -1, -1):
        op = mats[k]
        if op[0] == "cz":
            suf = mm(suf, op[1])
        else:
            _, q, ki, G8 = op
            if ki != drop_j:
                X2_m = mm(CT, mm(suf, mm(Kq[q], pre[k + 1])))
                cols[ki] = [
                    QQ(*((sum(P[r][c] * X2_m[r][c] for r in range(8) for c in range(8)) * Fraction(1, 8)).as_integer_ratio()))
                    for P in so8_basis
                ]
            suf = mm(suf, G8)
    keys = sorted(cols.keys())
    return DomainMatrix([[cols[k][r] for k in keys] for r in range(28)], (28, 28), QQ)

print("=== Exact QQ Jacobian rank for all 29 SO(8) Table-III deletions ===", flush=True)
t0_29 = [Fraction((k % 7) + 1, (k // 7) + 8) for k in range(29)]
for j in range(29):
    rk = int(eval_qq(t0_29, j).rank())
    assert rk == 28, f"deletion j={j} rank {rk} != 28"
print(f"All 29/29 single-gate deletions (theta_j = 0): exact QQ rank 28/28 ({time.time() - t0:.2f}s)", flush=True)

t_pyth = [
    Fraction(1, 2), Fraction(1, 3), Fraction(1, 3), Fraction(1, 2), Fraction(-1, 3), Fraction(1, 2), Fraction(-1, 2),
    Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 3), Fraction(-1, 2), Fraction(-1, 3),
    Fraction(-1, 2), Fraction(-1, 2), Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3), Fraction(1, 2),
    Fraction(1, 3), Fraction(-1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(-1, 3), Fraction(-1, 3), Fraction(1, 2),
    Fraction(0, 1),
]
det_val = eval_qq(t_pyth, 28).det()
det_frac = abs(Fraction(int(det_val.numerator), int(det_val.denominator)))
expected = Fraction((2**113) * (3**36) * (7**15) * 1201 * 1459 * 637321, 5**118)
assert det_frac == expected
print(f"Literal Table-III (j=28) at t_Pyth: |det J_left| == 2^113 * 3^36 * 7^15 * 1201 * 1459 * 637321 / 5^118 (exact)", flush=True)
print(f"PASS ({time.time() - t0:.2f}s)", flush=True)
