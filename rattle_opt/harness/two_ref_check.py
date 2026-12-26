#!/usr/bin/env python3
"""Two-reference accuracy & compatibility checker:
Compares unmodified upstream vs optimized native C vs 50-digit exact Decimal arithmetic."""
import decimal
import math
import struct
import subprocess
import sys
from pathlib import Path

decimal.getcontext().prec = 60

def f2u(d: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", d))[0]

def ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if math.isnan(a) or math.isnan(b):
        return (1 << 64) - 1
    if a == 0.0 and b == 0.0:
        return 0
    ia = f2u(a)
    ib = f2u(b)
    if ia >= (1 << 63):
        ia = (1 << 63) - (ia - (1 << 63))
    else:
        ia += (1 << 63)
    if ib >= (1 << 63):
        ib = (1 << 63) - (ib - (1 << 63))
    else:
        ib += (1 << 63)
    return abs(ia - ib)

def exact_exp(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return float("inf") if x > 0 else 0.0
    if x > 710.0:
        return float("inf")
    if x < -746.0:
        return 0.0
    dx = decimal.Decimal(x)
    val = dx.exp()
    try:
        return float(val)
    except OverflowError:
        return float("inf")

def exact_tanh(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if x == 0.0:
        return x
    if abs(x) >= 25.0:
        return 1.0 if x > 0 else -1.0
    dx = decimal.Decimal(x)
    e2 = (dx * 2).exp()
    val = (e2 - 1) / (e2 + 1)
    return float(val)

def exact_sigmoid(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    if x > 40.0:
        return 1.0
    if x < -746.0:
        return 0.0
    dx = decimal.Decimal(x)
    if x >= 0:
        val = decimal.Decimal(1) / (decimal.Decimal(1) + (-dx).exp())
    else:
        ex = dx.exp()
        val = ex / (decimal.Decimal(1) + ex)
    return float(val)

def eval_bin(exe: Path, xs: list[float]) -> list[tuple[float, float, float]]:
    inp = "".join(f"{x.hex()}\n" for x in xs)
    out = subprocess.check_output([str(exe)], input=inp, text=True)
    res = []
    for line in out.splitlines():
        a, b, c = line.split()
        res.append((float.fromhex(a), float.fromhex(b), float.fromhex(c)))
    return res

def main():
    up_exe = Path(sys.argv[1])
    opt_exe = Path(sys.argv[2])

    edges = [
        0.0, -0.0, 1e-16, -1e-16, 1e-8, -1e-8, 2e-4, -2e-4,
        0.25, -0.25, 0.5625, -0.5625, 1.0, -1.0, 5.0, -5.0,
        10.0, -10.0, 19.0, 20.0, -20.0, 50.0, -50.0,
        700.0, -700.0, 709.78271289338397, 710.0, -710.0,
        -745.0, -746.0, 1000.0, -1000.0, 1e300, -1e300,
        float("inf"), float("-inf"), float("nan"),
    ]
    xs = list(edges)
    # 1000 points in [-1, 1], 2000 in [-25, 25], 2000 in [-745, 709.78]
    for i in range(1001):
        xs.append(-1.0 + 2.0 * i / 1000.0)
    for i in range(2001):
        xs.append(-25.0 + 50.0 * i / 2000.0)
    for i in range(2001):
        xs.append(-745.0 + 1454.78 * i / 2000.0)

    up_vals = eval_bin(up_exe, xs)
    opt_vals = eval_bin(opt_exe, xs)
    exact_vals = [(exact_exp(x), exact_tanh(x), exact_sigmoid(x)) for x in xs]

    names = ("PX_exp", "PX_tanh", "PX_sigmoid")
    for idx, name in enumerate(names):
        changed = 0
        closer = 0
        farther = 0
        tie_diff = 0
        max_up = 0
        max_opt = 0
        worst_opt = None
        worst_compat = (0, None, None, None, None)
        for x, u, o, ex in zip(xs, up_vals, opt_vals, exact_vals):
            uv, ov, ev = u[idx], o[idx], ex[idx]
            du = ulp_diff(uv, ev)
            do = ulp_diff(ov, ev)
            dc = ulp_diff(uv, ov)
            if du > max_up:
                max_up = du
            if do > max_opt:
                max_opt = do
                worst_opt = (x, uv, ov, ev, du, do)
            if dc > 0:
                changed += 1
                if do < du:
                    closer += 1
                elif do > du:
                    farther += 1
                else:
                    tie_diff += 1
                if dc > worst_compat[0]:
                    worst_compat = (dc, x, uv, ov, ev)
        print(f"=== {name} ({len(xs)} pts vs 60-digit Decimal) ===")
        print(f"  upstream max_ulp={max_up} | candidate max_ulp={max_opt}")
        print(f"  differing outputs: {changed}/{len(xs)} (closer={closer}, farther={farther}, equal_err_tie={tie_diff})")
        if worst_opt:
            x, uv, ov, ev, du, do = worst_opt
            print(f"  worst candidate error: x={x:.17g} up={uv:.17g} cand={ov:.17g} exact={ev:.17g} (up_ulp={du}, cand_ulp={do})")
        if worst_compat[1] is not None:
            dc, x, uv, ov, ev = worst_compat
            print(f"  largest compat diff: x={x:.17g} up={uv:.17g} cand={ov:.17g} exact={ev:.17g} (compat_ulp={dc})")

if __name__ == "__main__":
    main()
