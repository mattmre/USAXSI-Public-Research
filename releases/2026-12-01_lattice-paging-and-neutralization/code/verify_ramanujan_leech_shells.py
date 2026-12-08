"""Exact verification of the Leech lattice theta series via Eisenstein E_4^3 - 720 * Delta (n = 0..32)."""
from __future__ import annotations
import json

def sigma3(n: int) -> int:
    return sum(d ** 3 for d in range(1, n + 1) if n % d == 0)

def poly_mul_trunc(a: list[int], b: list[int], max_n: int) -> list[int]:
    out = [0] * (max_n + 1)
    for i, ai in enumerate(a):
        if ai:
            for j in range(max_n - i + 1):
                out[i + j] += ai * b[j]
    return out

def leech_shell_counts(max_n: int = 32) -> dict[int, int]:
    e4 = [1] + [240 * sigma3(n) for n in range(1, max_n + 1)]
    e4_3 = poly_mul_trunc(poly_mul_trunc(e4, e4, max_n), e4, max_n)
    prod = [1] + [0] * max_n
    for m in range(1, max_n + 1):
        fac = [0] * (max_n + 1); fac[0] = 1; fac[m] = -1
        for _ in range(24): prod = poly_mul_trunc(prod, fac, max_n)
    delta = [0] + prod[:max_n]
    return {n: e4_3[n] - 720 * delta[n] for n in range(max_n + 1)}

if __name__ == '__main__':
    s = leech_shell_counts(32)
    assert s[0] == 1 and s[1] == 0 and s[2] == 196560 and s[3] == 16773120
    print(json.dumps({'verified_shells_n0_to_32': s}, indent=2))
