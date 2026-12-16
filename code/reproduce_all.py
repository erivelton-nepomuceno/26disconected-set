#!/usr/bin/env python3
"""
reproduce_all.py
================
Reproduces every figure and every numerical result of

    E. G. Nepomuceno, E. M. A. M. Mendes, D. C. R. Oliveira,
    A. S. L. O. Campanharo, D. Butusov,
    "On computable convergence of nonlinear maps in finite precision",
    submitted to Nonlinear Science (Elsevier).

The original study used Maple 2017, MATLAB (Symbolic Math Toolbox, vpa),
R (ks.test) and GNU Octave. This script replaces all of them with a single,
free, open-source Python pipeline:

    * mpmath   -> arbitrary-precision arithmetic (replaces Maple / MATLAB vpa)
    * numpy    -> IEEE-754 binary64 and binary32 arithmetic (replaces Octave
                  and MATLAB single())
    * scipy    -> one-sample Kolmogorov-Smirnov test (replaces R ks.test)
    * matplotlib -> figures

Usage
-----
    pip install numpy scipy mpmath matplotlib
    python reproduce_all.py            # writes ./figures/*.pdf and ./results.txt

Everything is deterministic: no random numbers are used anywhere.
Tested with Python 3.12, numpy 1.26, scipy 1.11, mpmath 1.3, matplotlib 3.8.
"""

import os
import sys
import platform
from decimal import Decimal, getcontext

import numpy as np
import mpmath as mpm
from mpmath import mp, mpf
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_FIG = "figures"
OUT_TXT = "results.txt"
os.makedirs(OUT_FIG, exist_ok=True)
_log = open(OUT_TXT, "w")


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    _log.write(msg + "\n")


def save(fig, name):
    path = os.path.join(OUT_FIG, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f"  -> saved {path}")


plt.rcParams.update({"font.size": 11, "figure.figsize": (6.0, 4.0)})

# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------
def logistic(x, r=4):
    """Logistic map x -> r x (1 - x) (works for float, numpy and mpmath)."""
    return r * x * (1 - x)


def inv_logistic(x, sign):
    """Inverse branch of the logistic map with r = 4:
    f^{-1}(x) = (1 +/- sqrt(1 - x)) / 2   (Eq. (11) of the paper)."""
    return (1 + sign * mpm.sqrt(1 - x)) / 2


def backward_tree(x0, levels, exclude_first=None, dps=50):
    """All pre-images of x0 up to `levels` backward iterations.

    exclude_first : value whose pre-image branch must be discarded at the first
                    backward step (the fixed point itself for x* = 3/4, or the
                    partner point of a period-2 orbit). Returns a list of levels,
                    level[k] containing the points of time -k.
    """
    mp.dps = dps
    tree = [[mpf(x0)]]
    current = [mpf(x0)]
    for k in range(1, levels + 1):
        nxt = []
        for x in current:
            for s in (+1, -1):
                y = inv_logistic(x, s)
                if k == 1 and exclude_first is not None and \
                        abs(y - exclude_first) < mpf(10) ** (-dps + 5):
                    continue
                nxt.append(y)
        tree.append(nxt)
        current = nxt
    return tree


log("=" * 72)
log("Reproduction log")
log(f"Python {sys.version.split()[0]} | numpy {np.__version__} | "
    f"mpmath {mpm.__version__} | scipy {__import__('scipy').__version__} | "
    f"{platform.platform()}")
log("=" * 72)

# ---------------------------------------------------------------------------
# Figure 1: finite-precision vs exact orbit from x0 = 1/8
# ---------------------------------------------------------------------------
log("\n[Fig. 1] Logistic map from x0 = 1/8: finite precision vs exact orbit")
N1 = 60
mp.dps = 300                        # reference: far beyond the digits lost
getcontext().prec = 10              # Maple default: Digits = 10 (decimal)
x_exact = mpf(1) / 8
x_dbl = 1.0 / 8.0                   # 1/8 is exact in binary64 and in decimal
x_dec = Decimal(1) / Decimal(8)
err64, err10 = [], []
for k in range(N1 + 1):
    err64.append(float(abs(mpf(x_dbl) - x_exact)))
    err10.append(float(abs(mpf(str(x_dec)) - x_exact)))
    x_exact = logistic(x_exact)
    x_dbl = 4.0 * x_dbl * (1.0 - x_dbl)
    x_dec = Decimal(4) * x_dec * (Decimal(1) - x_dec)
err64, err10 = np.array(err64), np.array(err10)
for lab, e in (("binary64", err64), ("10 decimal digits", err10)):
    log(f"  {lab:18s}: error at k = 30: {e[30]:.2e}; "
        f"first k with error > 1e-3: {int(np.argmax(e > 1e-3))}")
fig, ax = plt.subplots()
ax.semilogy(range(N1 + 1), np.maximum(err10, 1e-18), "rs-", ms=3,
            label="10 significant decimal digits")
ax.semilogy(range(N1 + 1), np.maximum(err64, 1e-18), "k.-",
            label="IEEE 754 binary64")
ax.axhline(1e-3, color="gray", ls=":")
ax.set_xlabel("iteration $k$")
ax.set_ylabel(r"$|\hat{y}(k) - y(k)|$")
ax.legend()
save(fig, "fig01.pdf")

# ---------------------------------------------------------------------------
# Figure 2: first backward iterations from x* = 3/4
# ---------------------------------------------------------------------------
log("\n[Fig. 2] Backward iterations from the unstable fixed point x* = 3/4")
tree = backward_tree(mpf(3) / 4, 3, exclude_first=mpf(3) / 4)
fig, ax = plt.subplots()
for k, lev in enumerate(tree):
    ax.plot([-k] * len(lev), [float(v) for v in lev], "ko")
    log(f"  n = {-k}: " + ", ".join(mpm.nstr(v, 6) for v in lev))
ax.set_xlabel("backward time $n$")
ax.set_ylabel(r"$\hat{x}_n$")
ax.set_xticks([0, -1, -2, -3])
ax.set_ylim(-0.05, 1.05)
save(fig, "fig02.pdf")

# ---------------------------------------------------------------------------
# Figure 3: backward iterations from a period-4 point
# ---------------------------------------------------------------------------
log("\n[Fig. 3] Backward iterations from a period-4 point")
mp.dps = 50
p4 = mpf(7) / 16 - mpm.sqrt(5) / 16 - mpm.sqrt(30 - 6 * mpm.sqrt(5)) / 16
orbit4 = [p4]
for _ in range(4):
    orbit4.append(logistic(orbit4[-1]))
log("  period-4 orbit: " + ", ".join(mpm.nstr(v, 10) for v in orbit4[:4]))
log(f"  |f^4(p4) - p4| = {mpm.nstr(abs(orbit4[4] - p4), 3)}")
# discard the pre-image that lies on the periodic orbit itself
tree4 = backward_tree(p4, 8, exclude_first=orbit4[3])
fig, ax = plt.subplots()
for k, lev in enumerate(tree4):
    ax.plot([-k] * len(lev), [float(v) for v in lev], "k.", ms=3)
ax.set_xlabel("backward time $n$")
ax.set_ylabel(r"$\hat{x}_n$")
save(fig, "fig03.pdf")

# ---------------------------------------------------------------------------
# Figures 4 and 5: histogram + Kolmogorov-Smirnov test vs Beta(1/2, 1/2)
# ---------------------------------------------------------------------------
def ks_beta(x0, partner, label, fname):
    tree = backward_tree(x0, 10, exclude_first=partner, dps=50)
    pts = np.array([float(v) for lev in tree[1:] for v in lev])
    ks = stats.kstest(pts, stats.beta(0.5, 0.5).cdf)
    log(f"  {label}: {pts.size} points, KS D = {ks.statistic:.4e}, "
        f"p-value = {ks.pvalue:.6f}")
    fig, ax = plt.subplots()
    ax.hist(pts, bins=20, density=True, color="0.75", edgecolor="k")
    xs = np.linspace(0.002, 0.998, 400)
    ax.plot(xs, stats.beta(0.5, 0.5).pdf(xs), "k:", lw=2,
            label=r"Beta($\alpha=\beta=0.5$)")
    ax.set_xlabel("$x$")
    ax.set_ylabel("density")
    ax.set_ylim(0, 6)
    ax.legend()
    save(fig, fname)
    return ks


log("\n[Figs. 4-5] Statistical distribution of the disconnected stability sets")
ks1 = ks_beta(mpf(3) / 4, mpf(3) / 4, "S_{3/4}", "fig04.pdf")
mp.dps = 50
x2p = (5 + mpm.sqrt(5)) / 8
x2m = (5 - mpm.sqrt(5)) / 8
ks2 = ks_beta(x2p, x2m, "S_{x2*}, x2* = (5+sqrt5)/8", "fig05.pdf")

# ---------------------------------------------------------------------------
# Figure 6: two algebraically identical implementations in binary64
# ---------------------------------------------------------------------------
log("\n[Fig. 6] x(k+1)=4x(1-x) vs y(k+1)=4y-4y^2 in binary64")
x = [0.25 - np.spacing(0.25)]      # Octave: 0.25 - eps(0.25)
y = [x[0]]
for k in range(100):
    x.append(4.0 * x[k] * (1.0 - x[k]))
    y.append(4.0 * y[k] - 4.0 * y[k] * y[k])
log(f"  x(0) = y(0) = {x[0]!r}")
log(f"  x(100) = {x[-1]!r},  y(100) = {y[-1]!r}")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(x, "b.-", lw=0.8, label="Eq. (17): $4x(1-x)$")
ax.plot(y, "r.-", lw=0.8, label="Eq. (18): $4y-4y^2$")
ax.set_xlabel("$k$")
ax.set_ylabel("state")
ax.legend(loc="lower right")
save(fig, "fig06.pdf")

# ---------------------------------------------------------------------------
# Figures 7, 8 and 9: an orbit starting in the disconnected stability set of
# the period-4 orbit, iterated with finite precision
# ---------------------------------------------------------------------------
# Starting point: 11 backward steps from p4 using the branch sequence
# (-,-,-,-,-,-,-,-,+,+,+). The first step uses the "-" branch, i.e. it leaves
# the periodic orbit (whose predecessor of p4 is on the "+" branch), so in
# exact arithmetic x(-11) reaches p4 at k = 0 and stays on the cycle forever.
log("\n[Figs. 7-9] Orbit from the stability set of the period-4 cycle")
K0, K1 = 11, 105
mp.dps = 100
x_start = mpf(7) / 16 - mpm.sqrt(5) / 16 - mpm.sqrt(30 - 6 * mpm.sqrt(5)) / 16
for sgn in [-1] * 8 + [+1] * 3:
    x_start = inv_logistic(x_start, sgn)
log(f"  x(-11) = {mpm.nstr(x_start, 20)}")
cycle = [float(v) for v in orbit4[:4]]
ks = np.arange(-K0, K1 + 1)


def departure(traj):
    """First k >= 0 at which the orbit is farther than 1e-2 from the cycle."""
    for k in range(0, K1 + 1):
        if abs(traj[k + K0] - cycle[k % 4]) > 1e-2:
            return k
    return None


def plot_orbit(traj, title, name):
    fig, ax = plt.subplots()
    ax.plot(ks, traj, "--", color="darkred", lw=0.6)
    ax.plot(ks, traj, "o", color="darkred", ms=3)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel("$k$")
    ax.set_ylabel("$x(k)$")
    ax.set_title(title)
    save(fig, name)


# Figs. 7-8: forward iteration in decimal floating point (as Maple's Digits)
for digits, name in ((10, "fig07.pdf"), (35, "fig08.pdf")):
    getcontext().prec = digits
    xd = +Decimal(mpm.nstr(x_start, digits + 10))   # rounded to `digits`
    traj = []
    for _ in ks:
        traj.append(float(xd))
        xd = Decimal(4) * xd * (Decimal(1) - xd)
    traj = np.array(traj)
    log(f"  iteration, {digits:2d} digits: reaches the cycle at k = 0 and "
        f"leaves it at k = {departure(traj)}")
    plot_orbit(traj, f"iteration, {digits} significant digits", name)

# Fig. 9: closed-form solution x(k) = 1/2 - 1/2 cosh(2^m arccosh(1 - 2 x0)),
# m = k + 11, evaluated with 20 significant digits (no iteration at all).
mp.dps = 20
x0 = +x_start
acs = mpm.acosh(1 - 2 * x0)          # complex, since 0 < x0 < 1
traj = np.array([float(mpm.re(mpf(1) / 2 - mpm.cosh(mpf(2) ** (k + K0) * acs) / 2))
                 for k in ks])
log(f"  closed form, 20 digits: leaves the cycle at k = {departure(traj)}")
plot_orbit(traj, "closed-form solution, 20 significant digits", "fig09.pdf")

# ---------------------------------------------------------------------------
# Section 4.5 / Figure 10: two points rounded to the same binary32 number
# ---------------------------------------------------------------------------
log("\n[Sec. 4.5, Fig. 10] x_p1 and x_p2 in single precision")
mp.dps = 60


def chain(x0, first_sign, n):
    """n backward steps: first branch `first_sign`, then the '+' branch
    (attracted backward to 3/4), and finally the '-' branch (towards 1/4)."""
    v = inv_logistic(x0, first_sign)
    for _ in range(n - 2):
        v = inv_logistic(v, +1)
    return inv_logistic(v, -1)


xp1 = chain(mpf(3) / 4, -1, 28)      # pre-image of x* = 3/4 (28 steps)
xp2 = chain(x2m, +1, 26)             # pre-image of (5-sqrt5)/8 (26 steps)


def f32hex(v):
    return format(np.float32(v).view(np.uint32), "08x")


ym = np.uint32(0x3E7FFFFF).view(np.float32)
yp = np.uint32(0x3E800001).view(np.float32)
log(f"  x_p1 = {mpm.nstr(xp1, 12)} -> binary32 0x{f32hex(float(xp1))}")
log(f"  x_p2 = {mpm.nstr(xp2, 12)} -> binary32 0x{f32hex(float(xp2))}")
log(f"  y_-  = {float(ym):.9f} (0x3e7fffff), y_+ = {float(yp):.9f} (0x3e800001)")
log(f"  y_- < x_p1 < 0.25 < x_p2 < y_+ : "
    f"{float(ym) < xp1 < 0.25 < xp2 < float(yp)}")

# forward check in high precision: where do they settle?
for name, v0, n in (("x_p1", xp1, 28), ("x_p2", xp2, 26)):
    mp.dps = 60
    v = +v0
    for _ in range(n + 4):
        v = logistic(v)
    log(f"  {name} after {n + 4} forward steps (60 digits): {mpm.nstr(v, 10)}")

fig, ax = plt.subplots(figsize=(7, 3.0))
ax.axvspan(float(ym), float(yp), color="0.88",
           label=r"binary32 rounding interval $[y_-, y_+]$")
ax.axvline(0.25, color="gray", ls="--", lw=1, label="0.25 = 0x3e800000")
ax.axvline(float(xp1), color="b", lw=2,
           label=r"$x_{p1}$: converges to $x^*=3/4$")
ax.axvline(float(xp2), color="r", lw=2,
           label=r"$x_{p2}$: converges to the period-2 orbit")
ax.set_yticks([])
ax.ticklabel_format(useOffset=False)
ax.set_xlim(float(ym) - 4e-9, float(yp) + 4e-9)
ax.set_xticks([float(ym), 0.25, float(yp)])
ax.set_xticklabels([r"$y_-\approx 0.249999985$", "0.25",
                    r"$y_+\approx 0.250000030$"])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=9)
save(fig, "fig10.pdf")

# ---------------------------------------------------------------------------
# Section 5: a second, non-conjugate example -- the sine map f(x)=sin(pi x)
# (no closed-form solution, no smooth conjugacy to the logistic map,
#  transcendental rather than polynomial)
# ---------------------------------------------------------------------------
log("\n[Section 5] Sine map f(x) = sin(pi x)")
mp.dps = 60


def sine(x):
    return mpm.sin(mpm.pi * x)


xs_sine = mpm.findroot(lambda x: sine(x) - x, mpf("0.73"))
dfs = mpm.pi * mpm.cos(mpm.pi * xs_sine)
log(f"  fixed point x* = {mpm.nstr(xs_sine, 20)}, f'(x*) = {mpm.nstr(dfs, 10)}"
    " (unstable)")

# binary64 orbit -> natural invariant measure and Lyapunov exponent
N_nat = 10**6
orb = np.empty(N_nat)
xv, lyap = 0.3, 0.0
for i in range(N_nat):
    xv = np.sin(np.pi * xv)
    orb[i] = xv
    lyap += np.log(abs(np.pi * np.cos(np.pi * xv)))
lyap_sine = lyap / N_nat
nat = orb[1000:]
log(f"  Lyapunov exponent (binary64, 1e6 steps): {lyap_sine:.6f} "
    f"(logistic: ln 2 = {np.log(2):.6f})")

# disconnected stability set: 10 backward levels, 1023 points, 50 digits
mp.dps = 50
front = [1 - xs_sine]
S_sine = list(front)
for _ in range(9):
    nf = []
    for y in front:
        a = mpm.asin(y) / mpm.pi
        nf += [a, 1 - a]
    front = nf
    S_sine += front
S_sine_f = np.array([float(v) for v in S_sine])
ks2 = stats.ks_2samp(S_sine_f, nat)
log(f"  |S_x*| = {len(S_sine_f)}; two-sample KS vs natural measure: "
    f"D = {ks2.statistic:.4f}, p = {ks2.pvalue:.4g}")

# same comparison for the logistic map (here both measures coincide)
logi_nat = np.empty(N_nat)
xv = 0.3
for i in range(N_nat):
    xv = 4.0 * xv * (1.0 - xv)
    logi_nat[i] = xv
mp.dps = 50
front = [mpf(1) / 4]
S_log = list(front)
for _ in range(9):
    nf = []
    for y in front:
        sq = mpm.sqrt(1 - y)
        nf += [(1 - sq) / 2, (1 + sq) / 2]
    front = nf
    S_log += front
S_log_f = np.array([float(v) for v in S_log])
ks2l = stats.ks_2samp(S_log_f, logi_nat[1000:])
log(f"  logistic, same test: D = {ks2l.statistic:.4f}, p = {ks2l.pvalue:.4g}")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
bins = np.linspace(0, 1, 41)
for ax, Sv, natv, ttl in ((axs[0], S_log_f, logi_nat[1000:], "logistic map"),
                          (axs[1], S_sine_f, nat, "sine map")):
    ax.hist(Sv, bins=bins, density=True, color="0.75",
            label="stability set (1023 pts)")
    ax.hist(natv, bins=bins, density=True, histtype="step", color="k", lw=1.5,
            label="long binary64 orbit")
    ax.set_title(ttl)
    ax.set_xlabel("$x$")
axs[0].set_ylabel("density")
axs[0].set_ylim(0, 5)
axs[1].legend(fontsize=8, loc="upper center")
save(fig, "fig11.pdf")

# how many stability-set points actually reach x* in IEEE arithmetic?
for dt, nm in ((np.float64, "binary64"), (np.float32, "binary32")):
    hl = hs = 0
    fx = dt(float(xs_sine))
    for v0 in S_log_f:
        v = dt(v0)
        for _ in range(14):
            v = dt(4) * v * (dt(1) - v)
        hl += bool(v == dt(0.75))
    for v0 in S_sine_f:
        v = dt(v0)
        for _ in range(14):
            v = dt(np.sin(dt(np.pi) * v))
        hs += bool(v == fx)
    log(f"  {nm}: points of S reaching x* exactly -- logistic {hl}/1023, "
        f"sine {hs}/1023")

# departure step from x* versus working precision (decimal digits)
mp.dps = 120
a = 1 - xs_sine
for _ in range(9):
    a = mpm.asin(a) / mpm.pi
start_sine = +a
b = mpf(1) / 4
for _ in range(9):
    b = (1 - mpm.sqrt(1 - b)) / 2
start_log = +b


def departure_digits(fun, x0, target, d, maxk=500, tol=1e-3):
    mp.dps = d
    v = +x0
    for k in range(maxk):
        v = fun(v)
        if k > 12 and abs(v - target) > tol:
            return k
    return None   # stayed on x*: rounding happened to land on x*


digits = np.arange(8, 61, 2)
dep_s = [departure_digits(sine, start_sine, xs_sine, int(d)) for d in digits]
dep_l = [departure_digits(logistic, start_log, mpf(3) / 4, int(d))
         for d in digits]
fig, ax = plt.subplots()
# prediction: near x* errors grow by |f'(x*)| per step, so each extra decimal
# digit buys ln(10)/ln|f'(x*)| extra steps on the fixed point
for dep, lam, mk, nm in ((dep_l, np.log(2.0), "o", "logistic"),
                         (dep_s, float(mpm.log(abs(dfs))), "s", "sine")):
    dd = np.array([d for d, k in zip(digits, dep) if k is not None])
    kk = np.array([k for k in dep if k is not None])
    slope, icpt = np.polyfit(dd, kk, 1)
    log(f"  {nm}: departure step k ~ {slope:.3f} d + {icpt:.2f}; "
        f"prediction ln10/ln|f'(x*)| = {np.log(10)/lam:.3f}; "
        f"never departs for d in {[int(d) for d, k in zip(digits, dep) if k is None]}")
    ax.plot(dd, kk, mk, mfc="none", label=f"{nm} (slope {slope:.2f})")
    ax.plot(digits, np.log(10) / lam * digits + icpt, "--", lw=0.8,
            color="0.4")
ax.set_xlabel("working precision $d$ (decimal digits)")
ax.set_ylabel("departure step $k$")
ax.legend()
save(fig, "fig12.pdf")

# ---------------------------------------------------------------------------
# Section 7: other chaotic parameter values
#   logistic  f(x) = r x (1-x),        r  in {3.6, 3.7, 3.8, 3.9, 4}
#   sine      f(x) = mu sin(pi x),     mu in {0.9, 0.95, 1}
# r = 3.6 is a two-band chaotic attractor: it violates the hypothesis of
# Proposition 2 and is included as a counter-example.
# ---------------------------------------------------------------------------
log("\n[Section 6] Other chaotic parameter values")


def family(kind, a):
    """Return f (mpmath), f (float), f', inverse branches, x*, critical value."""
    if kind == "logistic":
        fm = lambda x: a * x * (1 - x)
        ff = lambda x: a * x * (1.0 - x)
        df = lambda x: a * (1 - 2 * x)
        inv = lambda y, sq=mpm.sqrt: ((1 - sq(1 - 4 * y / a)) / 2,
                                      (1 + sq(1 - 4 * y / a)) / 2)
        invf = lambda y: ((1 - np.sqrt(1 - 4 * y / a)) / 2,
                          (1 + np.sqrt(1 - 4 * y / a)) / 2)
        xstar = lambda: 1 - 1 / mpf(a)
        cv = a / 4
    else:
        fm = lambda x: a * mpm.sin(mpm.pi * x)
        ff = lambda x: a * np.sin(np.pi * x)
        df = lambda x: a * mpm.pi * mpm.cos(mpm.pi * x)
        inv = lambda y: (mpm.asin(y / a) / mpm.pi, 1 - mpm.asin(y / a) / mpm.pi)
        invf = lambda y: (np.arcsin(y / a) / np.pi,
                          1 - np.arcsin(y / a) / np.pi)
        xstar = lambda: mpm.findroot(lambda x: fm(x) - x, mpf("0.72"))
        cv = a
    return fm, ff, df, inv, invf, xstar, cv


cases = [("logistic", 3.6), ("logistic", 3.7), ("logistic", 3.8),
         ("logistic", 3.9), ("logistic", 4.0),
         ("sine", 0.9), ("sine", 0.95), ("sine", 1.0)]
levels = np.arange(4, 23, 2)
gap_curves, slopes = {}, []
for kind, a in cases:
    fm, ff, df, inv, invf, xstar, cv = family(kind, a)
    mp.dps = 60
    xs_ = xstar()
    mult = df(xs_)
    # Lyapunov exponent and attractor (binary64)
    xv, L, orbv = 0.3, 0.0, np.empty(200000)
    for i in range(201000):
        xv = ff(xv)
        if i >= 1000:
            orbv[i - 1000] = xv
            L += np.log(abs(a * (1 - 2 * xv)) if kind == "logistic"
                        else abs(a * np.pi * np.cos(np.pi * xv)))
    lam = L / 200000
    srt = np.sort(orbv)
    bands = 1 + int(np.sum(np.diff(srt) > 1e-2))
    # stability set in binary64 (backward iteration contracts, so it is
    # accurate); first step takes the non-trivial pre-image of x*
    xsf = float(xs_)
    front = np.array([b for b in invf(xsf) if abs(b - xsf) > 1e-9])
    pts = [front]
    for _ in range(levels[-1] - 1):
        front = front[front <= cv]
        lo, hi = invf(front)
        front = np.concatenate([lo, hi])
        pts.append(front)
    gaps, gap_at = [], None
    for n in levels:
        S = np.sort(np.concatenate([[0.0, 1.0]] + pts[:n]))
        dS = np.diff(S)
        gaps.append(dS.max())
        gap_at = 0.5 * (S[dS.argmax()] + S[dS.argmax() + 1])
    gap_curves[(kind, a)] = gaps
    # number of points of S (22 levels) inside the attractor
    Sall = np.concatenate(pts)
    inside = Sall[(Sall >= srt[0]) & (Sall <= srt[-1])]
    # IEEE hits: 50-digit level-10 tree, rounded to binary64, iterated
    mp.dps = 50
    fr = [b for b in inv(xs_) if abs(b - xs_) > mpf(10) ** -30]
    tree = list(fr)
    for _ in range(9):
        nf = []
        for y in fr:
            if y <= cv:
                nf += list(inv(y))
        fr = nf
        tree += fr
    hits = 0
    for v0 in tree:
        v = float(v0)
        for _ in range(14):
            v = ff(v)
        hits += (v == xsf)
    # departure step versus precision
    mp.dps = 140
    xs_hp = xstar()
    st = [b for b in inv(xs_hp) if abs(b - xs_hp) > mpf(10) ** -30][0]
    for _ in range(9):
        st = inv(st)[0]
    deps = []
    for d in range(10, 61, 5):
        k = departure_digits(fm, st, xs_hp, d)
        if k is not None:
            deps.append((d, k))
    dd, kk = np.array(deps).T
    sl = np.polyfit(dd, kk, 1)[0]
    pred = float(np.log(10) / mpm.log(abs(mult)))
    if bands == 1:
        slopes.append((kind, a, pred, sl))
    log(f"  {kind:8s} a={a:<5} x*={mpm.nstr(xs_, 10)} f'(x*)={mpm.nstr(mult, 6)}"
        f" lambda={lam:.3f} bands={bands} |S|(10 lv)={len(tree)}"
        f" hits64={hits}/{len(tree)} max gap n=10: {gaps[3]:.2e}, n=22: {gaps[-1]:.2e}"
        f" (centred at x={gap_at:.4f}),"
        f" S-points in attractor={len(inside)}"
        f" slope={sl:.3f} pred={pred:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for (kind, a), g in gap_curves.items():
    ls = "-" if kind == "logistic" else "--"
    lab = (f"logistic r={a:g}" if kind == "logistic" else f"sine $\\mu$={a:g}")
    if (kind, a) == ("logistic", 3.6):
        lab += " (2 bands)"
    axs[0].semilogy(levels, g, ls, marker=".", label=lab)
axs[0].set_xlabel("backward levels $n$")
axs[0].set_ylabel("largest gap of $S_{x^*}$ in $[0,1]$")
axs[0].legend(fontsize=7, ncol=2)
axs[0].set_title("(a)")
pr = np.array([p for _, _, p, _ in slopes])
me = np.array([m for _, _, _, m in slopes])
for (kind, a, p_, m_) in slopes:
    axs[1].plot(p_, m_, "o" if kind == "logistic" else "s", mfc="none",
                color="C0" if kind == "logistic" else "C1")
    axs[1].annotate(f"{a:g}", (p_, m_), textcoords="offset points",
                    xytext=(4, -10), fontsize=7)
lim = [pr.min() - 0.3, pr.max() + 0.3]
axs[1].plot(lim, lim, "k:", lw=1)
axs[1].set_xlabel(r"predicted $\ln 10/\ln|f'(x^*)|$")
axs[1].set_ylabel("measured slope (steps per digit)")
axs[1].set_title("(b)")
save(fig, "fig13.pdf")

# ---------------------------------------------------------------------------
# Section 7 / Figure 14: a two-dimensional example -- the Lozi map
#   x' = 1 - a|x| + y,  y' = b x,  a = 1.7, b = 0.3 (inside the parameter
#   region where Misiurewicz 1980 proved a hyperbolic strange attractor:
#   b > 0, a*sqrt(2) - b > 2, 2a + b < 4)
# The stability set of the saddle fixed point is its stable manifold W^s,
# grown here by iterating the (explicit) inverse map on a fundamental domain.
# ---------------------------------------------------------------------------
from scipy.spatial import cKDTree
log("\n[Section 7, Fig. 14] Lozi map x'=1-a|x|+y, y'=bx, a=1.7, b=0.3")
LA, LB = 1.7, 0.3
def lozi_inv(X, Y):
    x = Y / LB
    return x, X - 1 + LA * np.abs(x)
lz_xs = 1 / (1 + LA - LB)
lz_p = np.array([lz_xs, LB * lz_xs])
lz_lu = (-LA - np.sqrt(LA**2 + 4 * LB)) / 2
lz_ls = (-LA + np.sqrt(LA**2 + 4 * LB)) / 2
lz_vs = np.array([lz_ls, LB]) / np.hypot(lz_ls, LB)
log(f"  fixed point = ({lz_p[0]:.10f}, {lz_p[1]:.10f}), "
    f"eigenvalues {lz_lu:.6f}, {lz_ls:.6f}")
lz_box = lambda X, Y: (np.abs(X) <= 1.5) & (np.abs(Y) <= 0.75)

def lz_back(eps, n):
    X = lz_p[0] + eps * lz_vs[0]; Y = lz_p[1] + eps * lz_vs[1]
    with np.errstate(all="ignore"):
        for _ in range(n):
            X, Y = lozi_inv(X, Y)
    return X, Y

def lz_stable_manifold(N=28, h=3e-3, eps0=1e-9, cap=1_500_000):
    """Pieces of W^s reached after n = 1..N backward steps (inside the box),
    refined adaptively so that consecutive points are at most h apart
    (refinement stops once a branch holds `cap` points; deeper levels are then
    sampled more coarsely, which can only overestimate distances to W^s)."""
    out = {}
    for s in (1, -1):
        u = np.linspace(0, 1, 2000)
        for n in range(1, N + 1):
            for _ in range(80):
                X, Y = lz_back(s * eps0 * (1 / abs(lz_ls))**u, n)
                big = (np.abs(X) < 3) & (np.abs(Y) < 3)
                L = np.hypot(np.diff(X), np.diff(Y))
                need = big[:-1] & big[1:] & (L > h)
                if not need.any() or len(u) > cap:
                    break
                u = np.sort(np.concatenate([u, 0.5 * (u[:-1][need] + u[1:][need])]))
            X, Y = lz_back(s * eps0 * (1 / abs(lz_ls))**u, n)
            big = (np.abs(X) < 3) & (np.abs(Y) < 3)
            keep = big.copy(); keep[1:] |= big[:-1]; keep[:-1] |= big[1:]
            u, X, Y = u[keep], X[keep], Y[keep]
            m = lz_box(X, Y)
            out.setdefault(n, []).append(np.c_[X[m], Y[m]])
    return {n: np.vstack(v) for n, v in out.items()}

lz_W = lz_stable_manifold()
x_, y_ = 0.0, 0.0
for _ in range(1000):
    x_, y_ = 1 - LA * abs(x_) + y_, LB * x_
lz_A = []
for k in range(40000):
    x_, y_ = 1 - LA * abs(x_) + y_, LB * x_
    if k % 20 == 0:
        lz_A.append((x_, y_))
lz_A = np.array(lz_A)
lz_depths, lz_max, lz_med = [], [], []
for n in sorted(lz_W):
    P = np.vstack([lz_W[j] for j in lz_W if j <= n])
    d, _ = cKDTree(P).query(lz_A)
    lz_depths.append(n); lz_max.append(d.max()); lz_med.append(np.median(d))
for n, mx, md in zip(lz_depths, lz_max, lz_med):
    if n in (5, 10, 15, 20, 24, 28):
        log(f"  W^s up to n={n:2d}: max distance to attractor points {mx:.2e}, "
            f"median {md:.2e}")
log("  (beyond n = 20 the distances are limited by the curve sampling step h = 3e-3)")

# departure versus precision
mpm.mp.dps = 600
LAm, LBm = mpm.mpf(17) / 10, mpm.mpf(3) / 10
xsm = 1 / (1 + LAm - LBm); ysm = LBm * xsm
lsm = (-LAm + mpm.sqrt(LAm**2 + 4 * LBm)) / 2
def lz_qpoint(eps):
    """Follow W^s backwards from p + eps*v_s until the last pre-image inside
    the attractor box that is at least 0.05 away from p (about 420 steps)."""
    X = xsm + eps * lsm; Y = ysm + eps * LBm; best = None
    for n in range(1, 500):
        x1 = Y / LBm; Y = X - 1 + LAm * abs(x1); X = x1
        if abs(X) < 1.5 and abs(Y) < 0.75:
            if mpm.sqrt((X - xsm)**2 + (Y - ysm)**2) > 0.05:
                best = (X, Y, n)
        elif best is not None:
            break
    return best
def lz_depart(X0, Y0, d, kmax=3000):
    with mpm.workdps(d):
        a_, b_ = mpm.mpf(17) / 10, mpm.mpf(3) / 10
        X, Y, reach = +X0, +Y0, None
        for k in range(1, kmax):
            X, Y = 1 - a_ * abs(X) + Y, b_ * X
            dist = float(mpm.sqrt((X - xsm)**2 + (Y - ysm)**2))
            if reach is None and dist < 1e-6:
                reach = k
            if reach is not None and dist > 1e-3:
                return k - reach
    return None
lz_pred = float(np.log(10) / np.log(abs(lz_lu)))
lz_digits = list(range(16, 121, 8))
lz_curves = []
for ee in ("1e-250", "3e-251", "-2e-250", "7e-251", "-5e-251"):
    X0, Y0, n = lz_qpoint(mpm.mpf(ee))
    ks = [lz_depart(X0, Y0, d) for d in lz_digits]
    sl = np.polyfit(lz_digits, ks, 1)[0]
    lz_curves.append(ks)
    log(f"  start ({float(X0):+.6f}, {float(Y0):+.6f}) [{n} backward steps]: "
        f"slope {sl:.3f} steps/digit; 580 digits: departs after "
        f"{lz_depart(X0, Y0, 580)} steps")
log(f"  predicted slope ln10/ln|lambda_u| = {lz_pred:.3f}")
mpm.mp.dps = 50

# capture test in binary64 / binary32
pts = np.vstack([lz_W[n] for n in lz_W if 8 <= n <= 14])
pts = pts[np.linspace(0, len(pts) - 1, 2000).astype(int)]
for dt in (np.float64, np.float32):
    X = pts[:, 0].astype(dt); Y = pts[:, 1].astype(dt)
    A_, B_, one = dt(LA), dt(LB), dt(1)
    with np.errstate(all="ignore"):
        for _ in range(400):
            X, Y = one - A_ * np.abs(X) + Y, B_ * X
        X2, Y2 = one - A_ * np.abs(X) + Y, B_ * X
    cap = int(((X2 == X) & (Y2 == Y)).sum())
    xf, yf = dt(lz_p[0]), dt(lz_p[1])
    isfix = bool((one - A_ * abs(xf) + yf == xf) and (B_ * xf == yf))
    log(f"  {dt.__name__}: {cap}/{len(pts)} points captured exactly; "
        f"rounded fixed point is a fixed point of the floating-point map: {isfix}")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].plot(lz_A[:, 0], lz_A[:, 1], ",", color="0.6")
W16 = np.vstack([lz_W[j] for j in lz_W if j <= 16])
axs[0].plot(W16[:, 0], W16[:, 1], ".", ms=0.4, color="C0")
axs[0].plot(*lz_p, "r*", ms=9)
axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$y$")
axs[0].set_title("(a) attractor (grey) and $W^s$, $n\\leq 16$ (blue)")
axs[1].semilogy(lz_depths, lz_max, "o-", ms=3, label="largest distance")
axs[1].semilogy(lz_depths, lz_med, "s--", ms=3, label="median distance")
axs[1].axhline(3e-3, color="k", ls=":", lw=1, label="sampling step $h$")
axs[1].set_xlabel("backward levels $n$")
axs[1].set_ylabel("distance from attractor to $W^s$")
axs[1].legend(fontsize=8); axs[1].set_title("(b)")
for ks in lz_curves:
    axs[2].plot(lz_digits, ks, "o", mfc="none", ms=4)
dd = np.array(lz_digits)
axs[2].plot(dd, lz_pred * (dd - dd[0]) + np.mean([k[0] for k in lz_curves]),
            "k:", label=f"slope {lz_pred:.3f} (predicted)")
axs[2].set_xlabel("significant digits"); axs[2].set_ylabel("steps on the fixed point")
axs[2].legend(fontsize=8); axs[2].set_title("(c)")
save(fig, "fig14.pdf")

log("\nAll results reproduced.")
_log.close()
