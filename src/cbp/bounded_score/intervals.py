"""Exact finite-population count bounds for uniform sampling without replacement."""
from fractions import Fraction
from functools import lru_cache
from math import comb


@lru_cache(maxsize=100000)
def exact_count_interval(N, n, s, alpha):
    """Invert both hypergeometric tails at the supplied per-tail risk."""
    alpha = Fraction(alpha)
    if not 0 < alpha < 1 or not 0 <= s <= n <= N:
        raise ValueError("Invalid exact interval arguments")
    if n == N:
        return s, s
    denominator = comb(N, n)

    def retained(K, upper):
        low = max(0, n + K - N, s if upper else 0)
        high = min(n, K, n if upper else s)
        numerator = sum(comb(K, x) * comb(N - K, n - x) for x in range(low, high + 1))
        return numerator * alpha.denominator > denominator * alpha.numerator

    lo, hi = 0, N
    while lo < hi:
        mid = (lo + hi) // 2
        if retained(mid, True):
            hi = mid
        else:
            lo = mid + 1
    lower = lo
    lo, hi = 0, N
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if retained(mid, False):
            lo = mid
        else:
            hi = mid - 1
    return lower, lo
