#!/usr/bin/env python3
"""Standalone verifier for 8-layer Legendre x RM(1,3) wrong-type shells & FFT tie symmetry breaking.

Verifies for primes p in {11, 19, 31} (p > 7, p == 3 mod 4):
  1. All 7 exact wrong-type Hamming distance shells & multiplicities (56 at (7p-1)/2, 8 at (7p+7)/2, etc., sum = 16p).
  2. Exact 2,016 leading-pair overlap distribution across the 64 leading competitors (Shells 1 & 2).
  3. 336 constructed leading midpoint observations: exact integer Hamming / dot-product preserves 336/336 ties,
     whereas float64 cyclic FFT correlation breaks ties due to IEEE-754 roundoff.
"""
import numpy as np

def legendre_carrier(p: int) -> np.ndarray:
    """Ideal bipolar length-p Legendre sequence (+1 at 0 and quadratic residues, -1 at non-residues -> <c, R_a c> = -1 for a != 0)."""
    qr = set((k * k) % p for k in range(1, p))
    c = np.array([1 if (i == 0 or i in qr) else -1 for i in range(p)], dtype=np.int64)
    # Check two-valued cyclic autocorrelation: p at 0, -1 at a != 0 (using c[0] = +1 convention gives +1 or -1? Let's check!)
    # Note: for p == 3 (mod 4), sum_{i=1}^{p-1} (i/p) = 0; with c[0]=+1, <c, R_a c> = -1 for all a != 0!
    for a in range(1, p):
        corr = int(np.dot(c, np.roll(c, a)))
        assert corr == -1, f"Expected -1 autocorrelation at shift {a} for p={p}, got {corr}"
    return c

def rm13_masks() -> np.ndarray:
    """16 masks of RM(1,3) over V = {0..7}: m_{u,b}(x) = (-1)^{popcount(u & x) + b}."""
    masks = []
    for u in range(8):
        for b in range(2):
            row = [(-1) ** (bin(u & x).count("1") + b) for x in range(8)]
            masks.append(row)
    return np.array(masks, dtype=np.int64)  # (16, 8)

def build_bank(p: int):
    c = legendre_carrier(p)
    masks = rm13_masks()
    bank = {0: [], 1: []}
    for t in (0, 1):
        for s in range(p):
            for m_idx in range(16):
                m = masks[m_idx]
                layers = []
                for x in range(8):
                    shift = (s if t == 0 else (x + s)) % p
                    layers.append(m[x] * np.roll(c, shift))
                bank[t].append(np.concatenate(layers))
        bank[t] = np.array(bank[t], dtype=np.int64)  # (16p, 8p)
    return c, masks, bank

def verify_all():
    exact_ties = 0
    fft_ties = 0
    max_fft_spurious = 0.0
    total_midpoints = 0

    for p in (11, 19, 31):
        c, masks, bank = build_bank(p)
        h_star = bank[0][0]  # t=0, s=0, m=(u=0,b=0)=+1
        wrong = bank[1]      # (16p, 8p)
        dists = np.sum(wrong != h_star, axis=1)

        expected = {
            (7 * p - 1) // 2: 56,
            (7 * p + 7) // 2: 8,
            4 * p - 4: p - 8,
            4 * p: 14 * (p - 8),
            4 * p + 4: p - 8,
            (9 * p - 7) // 2: 8,
            (9 * p + 1) // 2: 56,
        }
        unique, counts = np.unique(dists, return_counts=True)
        observed = {int(k): int(v) for k, v in zip(unique, counts)}
        assert observed == expected, f"Shell mismatch at p={p}: {observed} != {expected}"

        # Leading 64 competitors (Shells 1 & 2) -> exact 5-orbit partition across all 2,016 pairs
        d1 = (7 * p - 1) // 2
        d2 = (7 * p + 7) // 2
        diff_mask = wrong != h_star
        lead_idx = np.where((dists == d1) | (dists == d2))[0]
        assert len(lead_idx) == 64
        orbit_counts = {}
        for a_pos in range(len(lead_idx)):
            ia = lead_idx[a_pos]
            for b_pos in range(a_pos + 1, len(lead_idx)):
                ib = lead_idx[b_pos]
                da, db = sorted((int(dists[ia]), int(dists[ib])))
                inter = int(np.sum(diff_mask[ia] & diff_mask[ib]))
                key = (da, db, inter)
                orbit_counts[key] = orbit_counts.get(key, 0) + 1
        expected_orbits = {
            (d1, d1, (3 * p - 5) // 2): 84,
            (d1, d1, (3 * p - 1) // 2): 1344,
            (d1, d1, (3 * p + 3) // 2): 112,
            (d1, d2, (3 * p + 3) // 2): 448,
            (d2, d2, (3 * p + 3) // 2): 28,
        }
        assert orbit_counts == expected_orbits, f"Pair orbit mismatch at p={p}: {orbit_counts} != {expected_orbits}"
        assert sum(orbit_counts.values()) == 2016

        # Construct all 56 Shell-1 midpoint observations for both truth types t in {0, 1}
        # Note: d1 = (7p-1)/2; for p = 11 (d1=38, even!), flipping d1/2 = 19 disagreeing bits creates an exact tie!
        # Wait: when d1 is odd (e.g. p=19 -> d1=66 even! Wait: 7*(4m+3)-1 = 28m+20 -> (7p-1)/2 = 14m+10, ALWAYS EVEN for p == 3 mod 4!!)
        assert d1 % 2 == 0, "d1 is always even for p == 3 (mod 4)!"
        half_d1 = d1 // 2

        c_fft_conj = np.conj(np.fft.fft(c.astype(np.float64)))

        for t_true in (0, 1):
            truth_word = bank[t_true][0]
            comp_bank = bank[1 - t_true]
            comp_dists = np.sum(comp_bank != truth_word, axis=1)
            shell1_indices = np.where(comp_dists == d1)[0]
            assert len(shell1_indices) == 56

            for comp_i in shell1_indices:
                comp_word = comp_bank[comp_i]
                diff_pos = np.where(comp_word != truth_word)[0]
                y = truth_word.copy()
                y[diff_pos[:half_d1]] *= -1  # Exact midpoint between truth_word and comp_word!

                # 1. Exact integer dot-product max per type
                best_int_0 = int(np.max(bank[0] @ y))
                best_int_1 = int(np.max(bank[1] @ y))
                if best_int_0 == best_int_1:
                    exact_ties += 1

                # 2. Float64 cyclic FFT correlation across layers, shifts, and 16 masks
                y_layers = y.reshape(8, p).astype(np.float64)
                # R_shift(c)[j] = c[(j - shift) % p] -> sum_j y[j] c[(j - s) % p] = ifft(fft(y) * conj(fft(c)))[s]
                layer_corrs = np.fft.ifft(np.fft.fft(y_layers, axis=1) * c_fft_conj[None, :], axis=1).real  # (8, p)

                # Type 0: shift_x = s -> corr(s) = masks @ layer_corrs[:, s]
                scores_t0 = masks.astype(np.float64) @ layer_corrs  # (16, p)
                best_fft_0 = float(np.max(scores_t0))

                # Type 1: shift_x = (x + s) % p
                shifted = np.array([np.roll(layer_corrs[x], -x) for x in range(8)])  # (8, p)
                scores_t1 = masks.astype(np.float64) @ shifted  # (16, p)
                best_fft_1 = float(np.max(scores_t1))

                if best_fft_0 == best_fft_1:
                    fft_ties += 1
                else:
                    max_fft_spurious = max(max_fft_spurious, abs(best_fft_0 - best_fft_1))
                total_midpoints += 1

        print(f"[PASS] p={p:2d}: all 7 wrong-type shells ({sum(observed.values())} words) & 2,016 leading pairs verified.")

    assert exact_ties == 336 and total_midpoints == 336
    assert fft_ties < 336, "Expected float64 FFT roundoff to break midpoint ties!"
    print(f"[PASS] Midpoint tie audit ({total_midpoints} cases): integer dot-product = {exact_ties}/336 exact ties; "
          f"float64 FFT = {fft_ties}/336 bit-exact ties (max spurious margin = {max_fft_spurious:.3e}).")

if __name__ == "__main__":
    verify_all()
