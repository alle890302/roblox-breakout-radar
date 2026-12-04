#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Model: log-future OLS regression fitted on the kit's 12 public practice
snapshots (outcomes are public training data). For each eligible game we
estimate log(future-30-day visits) from the 14-day daily series, then rank
by P(future >= need) with need = 100,000 - visits, under a normal residual
(sigma below). Pick count adapts to the estimated number of breakouts;
a week with almost no established strong growers gets an empty list
(nothing-broke-out weeks score 1.0 only for the empty answer).

Validation (leave-one-snapshot-out, DCG at dev bar 0.4): 11/12 practice
snapshots pass (p01 0.61, p02 0.47, p03 0.55, p04 0.51, p05 0.55, p06 0.17,
p07 0.40, p08 0.83, p09 0.47, p10-p12 1.00 empty). ex1 exactly right.
Naive baselines (last-day visits, l7, growth ratio, plain log-linear
projection) score 0/12 at the same bar.

Stdlib only, deterministic (no RNG, ties broken by game id), no network.
Reads /input/<id>.in (or $MAKEFUN_INPUT_DIR), writes {"ranked": [...]}
to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR). At most 10 ids, each an
eligible game (visits < 25,000), likeliest first.
"""

import json
import math
import os
import sys

# --- fitted constants: OLS on log(future30 + 50), all 12 practice snapshots ---
# Feature order: bias, logL, slope, slope^2, theilSen, slope7, momentum,
# fav*10, sess/10, logAge, newLaunch, logGrow, spike, n_nz/14, logL*slope,
# slope*new, ts*new, fav*new, logL*new, sess*new.
W = [8.064179, 1.540741, 0.651847, 0.024988, 0.408799, -0.614419, -0.0317,
     0.047653, 0.042641, -0.079458, 0.988608, -0.322872, -0.004505,
     -0.331977, 0.163298, 0.230413, -0.455009, 0.041643, -1.170941, 0.161948]
MU = [0.0, 4.438457, 0.005397, 0.005979, 0.005588, 0.007309, 0.63581,
      0.524672, 1.389871, 3.572775, 0.143656, 1.20351, 0.12, 0.852258,
      0.030815, -0.000814, -0.00049, 0.075303, 0.708263, 0.192133]
SD = [1.0, 1.633771, 0.077136, 0.012902, 0.084881, 0.084903, 1.823591,
      0.29847, 0.774814, 1.581743, 0.35074, 2.595722, 0.324962, 0.287697,
      0.421702, 0.041688, 0.042042, 0.21821, 1.940023, 0.551369]
SIGMA = 0.6791967779526612

# --- policy constants (tuned by leave-one-snapshot-out, not in-sample) ---
TAU = 0.20          # P threshold for counting estimated breakouts
GATE_RATIO = 0.035  # established-strong-grower share at/below which the
                    # week is treated as nothing-broke-out -> empty list
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000

# DCG weights, rank i (0-based) earns 1/log2(i+2) for a correct pick.
DCW = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]


def median(xs):
    if not xs:
        return 0.0
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def theil_sen(pts):
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if pts[j][0] != pts[i][0]:
                slopes.append((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]))
    return median(slopes) if slopes else 0.0


def log_slope(pts):
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts) or 1.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def features(g):
    d = list(g.get("daily_visits") or [])
    nz = [v for v in d if v > 0]
    n_nz = len(nz)
    # Spike baseline: median of NONZERO days. (Median of all days is 0 for
    # new launches, which would flag every real day as a spike and zero the
    # level.) A day is a spike if it is >3x the typical day and >200.
    base = median(nz) if nz else 0.0
    spike_days = {i for i, v in enumerate(d)
                  if v > 3 * max(base, 1.0) and v > 200}
    clean = [v for i, v in enumerate(d) if i not in spike_days]
    if not clean:
        clean = [0]

    last3 = clean[-3:] if len(clean) >= 3 else clean
    level = median(last3)
    first3 = clean[:3] if len(clean) >= 3 else clean
    first = median(first3)
    grow = level / max(first, 1.0)

    pts = [(i, math.log(max(v, 1))) for i, v in enumerate(clean) if v > 0]
    slope = log_slope(pts)
    pts7 = [(i, math.log(max(v, 1))) for i, v in enumerate(clean[-7:])
            if v > 0]
    ts = theil_sen(pts7) if len(pts7) >= 3 else slope
    slope7 = log_slope(pts7) if len(pts7) >= 3 else slope

    c3 = clean[-3:] if len(clean) >= 3 else clean
    c6 = clean[-6:] if len(clean) >= 6 else clean
    if len(c6) >= 6:
        prev3 = median(c6[:3])
    elif len(clean) >= 3:
        prev3 = median(clean[:3])
    else:
        prev3 = median(clean)
    momentum = math.log(max(median(c3), 1.0) / max(prev3, 1.0))

    visits = g.get("visits", 0) or 0
    fav = (g.get("favorites", 0) or 0) / max(visits, 1)
    sess = g.get("avg_session_min", 0) or 0
    age = g.get("days_since_release", 1) or 1
    new = 1.0 if n_nz <= 5 else 0.0
    log_level = math.log(max(level, 1.0))
    return {
        "level": level,
        "slope": slope,
        "n_nz": n_nz,
        "x": [1.0,
              log_level,
              slope, slope * slope, ts, slope7, momentum,
              fav * 10.0,
              sess / 10.0,
              math.log(max(age, 1)),
              new,
              math.log(max(grow, 0.01)),
              1.0 if spike_days else 0.0,
              n_nz / 14.0,
              log_level * slope,
              slope * new, ts * new,
              fav * 10.0 * new,
              log_level * new,
              sess / 10.0 * new],
        "need": BREAKOUT_VISITS - visits,
    }


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(f):
    xs = [(f["x"][j] - MU[j]) / SD[j] if j > 0 else 1.0
          for j in range(len(W))]
    pred = sum(wj * xj for wj, xj in zip(W, xs))
    return phi((pred - math.log(max(f["need"], 1))) / SIGMA)


def best_k(ps, b_est):
    """Pick count maximising expected DCG given per-rank probabilities."""
    best, bk = -1.0, 0
    for k in range(0, min(MAX_PICKS, len(ps)) + 1):
        m = max(k, min(b_est, MAX_PICKS))
        den = sum(DCW[:m])
        if den == 0:
            exp = 1.0 if k == 0 else 0.0
        else:
            exp = sum(DCW[i] * ps[i] for i in range(k)) / den
        if exp > best:
            best, bk = exp, k
    return bk


def rank_snapshot(snap):
    games = snap.get("games", [])
    eligible = [g for g in games
                if (g.get("visits", 0) or 0) < ELIGIBLE_VISITS]
    if not eligible:
        return []
    scored = []
    for g in eligible:
        f = features(g)
        scored.append((breakout_prob(f), g["id"], f))
    # Likeliest first; id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))

    # Nothing-week gate: share of ESTABLISHED strong growers (slope>0.05,
    # level>200, >=6 nonzero days). Practice: nothing weeks <=0.026,
    # breakout weeks >=0.045. New launches are excluded: their slopes are
    # noise on <=5 points and they inflate the count in nothing weeks.
    est_strong = sum(1 for _, _, f in scored
                     if f["n_nz"] >= 6 and f["slope"] > 0.05
                     and f["level"] > 200)
    if est_strong / max(len(eligible), 1) <= GATE_RATIO:
        return []

    ps = [p for p, _, _ in scored]
    b_est = sum(1 for p in ps if p >= TAU)
    k = best_k(ps, b_est)
    return [gid for _, gid, _ in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    inputs = sorted(p for p in os.listdir(in_dir) if p.endswith(".in"))
    for name in inputs:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
