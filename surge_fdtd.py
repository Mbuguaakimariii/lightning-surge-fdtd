"""
1D FDTD solver for lightning surges on an overhead transmission line.

The line is the usual lossy telegrapher's model,

    dV/dx = -L' dI/dt - R' I
    dI/dx = -C' dV/dt

solved on a staggered grid: voltages live on the nodes, currents live on the
half-cells in between, and the two are leapfrogged in time.

    I[k] <- ci * I[k] - cv  * (V[k+1] - V[k])
    V[k] <- V[k]      - cvv * (I[k]   - I[k-1])

The ends of the line (and an optional surge arrester somewhere along it) are
half-cell nodes with a shunt element attached. Those are advanced with a
theta-method update: theta = 0.5 is Crank-Nicolson (second order, the default),
theta = 1 is backward Euler (first order, what I used in my first version).

Stability needs the Courant condition S = v*dt/dx <= 1. At S = 1 the lossless
scheme has no numerical dispersion in the interior of the line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

C0 = 299_792_458.0  # speed of light, m/s

# np.trapz was renamed in numpy 2.0
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Line:
    """Single-conductor equivalent of an overhead line."""
    length: float = 3000.0      # m
    z0: float = 400.0           # characteristic impedance, ohm
    velocity: float = C0        # propagation velocity, m/s
    r_per_m: float = 0.0        # series resistance, ohm/m (0 = lossless)

    @property
    def l_per_m(self) -> float:
        return self.z0 / self.velocity

    @property
    def c_per_m(self) -> float:
        return 1.0 / (self.z0 * self.velocity)

    @property
    def delay(self) -> float:
        """One-way travel time in seconds."""
        return self.length / self.velocity


@dataclass(frozen=True)
class Source:
    """Thevenin source (Vs in series with r_s) producing a 1.2/50 us impulse."""
    peak: float = 1.0e6         # open-circuit peak voltage, V
    r_s: float = 400.0          # source resistance, ohm
    tau_front: float = 0.405e-6  # s
    tau_tail: float = 68.2e-6    # s
    onset: float = 0.0           # s, optional smooth start (0 = off, see below)

    def waveform(self, t):
        """
        Double exponential, scaled so that its maximum is exactly `peak`.

        The real thing has a kink at t = 0, which limits how fast the error
        drops when the grid is refined at S < 1. `onset` > 0 rounds that corner
        off (it only exists for the convergence study; leave it at 0 otherwise,
        since it nudges the peak slightly).
        """
        t = np.maximum(np.asarray(t, dtype=float), 0.0)
        t1, t2 = self.tau_front, self.tau_tail
        t_peak = math.log(t2 / t1) * t1 * t2 / (t2 - t1)
        norm = math.exp(-t_peak / t2) - math.exp(-t_peak / t1)
        w = self.peak * (np.exp(-t / t2) - np.exp(-t / t1)) / norm
        if self.onset > 0.0:
            w = w * (1.0 - np.exp(-(t / self.onset) ** 2))
        return w

    def impulse_times(self):
        """
        Front time T1 and time to half value T2, measured the way IEC 60060-1
        does it (T1 from the 30%/90% points, T2 from the virtual origin).
        Handy for checking that the two time constants really give 1.2/50.
        """
        t = np.linspace(0.0, 5.0 * self.tau_tail, 400_001)
        v = self.waveform(t) / self.peak
        k_pk = int(np.argmax(v))

        t30 = np.interp(0.3, v[:k_pk + 1], t[:k_pk + 1])
        t90 = np.interp(0.9, v[:k_pk + 1], t[:k_pk + 1])
        t_half = np.interp(0.5, v[k_pk:][::-1], t[k_pk:][::-1])

        t1 = (t90 - t30) / 0.6
        origin = t30 - 0.3 * t1
        return t1, t_half - origin


@dataclass(frozen=True)
class Arrester:
    """Non-linear ZnO arrester: i = i_ref * (|v| / v_ref)^alpha, odd in v."""
    v_ref: float = 600e3        # V at the reference current
    i_ref: float = 1e3          # A
    alpha: float = 25.0
    position: float = 1.0       # fraction of the line length (1.0 = far end)

    def current(self, v):
        """Vectorised version, used for post-processing."""
        v = np.asarray(v, dtype=float)
        return np.copysign(self.i_ref * (np.abs(v) / self.v_ref) ** self.alpha, v)


@dataclass
class SimResult:
    t: np.ndarray
    x: np.ndarray
    v: dict                      # probe name -> V(t)
    snap_t: np.ndarray
    snap_v: np.ndarray           # shape (n_snapshots, n_nodes)
    arrester_current: np.ndarray | None
    arrester_energy: float       # J
    stable: bool
    dt: float
    dx: float

    def peak(self, probe: str = "load") -> float:
        return float(self.v[probe].max())


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
def _solve_node(v_old, c, i_in, g, v_src, arrester, theta, v_lim):
    """
    Advance one boundary / shunt node by one time step.

    The node obeys   c * (v_new - v_old) = i_in + g * (v_src - v_th) - Ia(v_th)
    with v_th = theta * v_new + (1 - theta) * v_old,

    where c is the node capacitance over dt, i_in the net current the line
    pushes into it, g a linear shunt conductance (tied to v_src) and Ia the
    arrester current. No arrester: closed form. With one, the residual is
    monotonic in v_new, so plain bisection is guaranteed to converge.
    """
    if arrester is None:
        return ((c - g * (1.0 - theta)) * v_old + i_in + g * v_src) / (c + g * theta)

    i_ref, v_ref, alpha = arrester.i_ref, arrester.v_ref, arrester.alpha
    lo, hi = -v_lim, v_lim
    while hi - lo > 1e-3:
        mid = 0.5 * (lo + hi)
        v_th = theta * mid + (1.0 - theta) * v_old
        # plain-float math beats numpy scalars here, this is the hot loop
        ia = math.copysign(i_ref * (abs(v_th) / v_ref) ** alpha, v_th)
        if c * (mid - v_old) - i_in - g * (v_src - v_th) + ia > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def simulate(line: Line, src: Source, r_load: float, arrester: Arrester | None = None,
             courant: float = 1.0, t_end: float = 150e-6, dx: float = 5.0,
             snap_every: int = 0, theta: float = 0.5) -> SimResult:
    """
    Run the simulation.

    r_load      load resistance; np.inf = open circuit, 0 = short circuit
    courant     S = v*dt/dx, the scheme is stable for S <= 1
    snap_every  store a full voltage profile every this many steps (0 = never)
    theta       0.5 = Crank-Nicolson boundaries, 1.0 = backward Euler
    """
    n_cells = max(2, round(line.length / dx))
    dx = line.length / n_cells              # make the grid fit the line exactly
    dt = courant * dx / line.velocity
    n_steps = round(t_end / dt)

    lp, cp, rp = line.l_per_m, line.c_per_m, line.r_per_m
    a = rp * dt / (2.0 * lp)                # series loss, averaged over the step
    ci = (1.0 - a) / (1.0 + a)
    cv = dt / (lp * dx) / (1.0 + a)
    cvv = dt / (cp * dx)
    c_end = cp * dx / (2.0 * dt)            # end nodes only own half a cell
    c_mid = cp * dx / dt

    v = np.zeros(n_cells + 1)
    i = np.zeros(n_cells)
    t = np.arange(n_steps + 1) * dt
    vs = src.waveform(t)
    g_src = 1.0 / src.r_s
    g_load = 0.0 if math.isinf(r_load) else (np.inf if r_load == 0 else 1.0 / r_load)
    v_lim = 4.0 * src.peak                  # search bracket for the bisection

    k_arr = None
    if arrester is not None:
        k_arr = min(n_cells, max(1, round(arrester.position * n_cells)))

    probes = {"source": 0, "mid": n_cells // 2, "load": n_cells}
    if k_arr is not None:
        probes["arrester"] = k_arr
    names = list(probes)
    idx = np.array([probes[name] for name in names])
    rec = np.zeros((len(names), n_steps + 1))

    snaps, snap_t = [], []

    with np.errstate(all="ignore"):         # let unstable runs overflow quietly
        for n in range(n_steps):
            v_src_old, v_load_old = v[0], v[-1]
            v_arr_old = v[k_arr] if k_arr is not None else 0.0

            # interior leapfrog
            i[:] = ci * i - cv * (v[1:] - v[:-1])
            v[1:-1] -= cvv * (i[1:] - i[:-1])

            # source end
            vs_th = theta * vs[n + 1] + (1.0 - theta) * vs[n]
            v[0] = _solve_node(v_src_old, c_end, -i[0], g_src, vs_th, None, theta, v_lim)

            # arrester sitting on an interior node
            if k_arr is not None and k_arr < n_cells:
                v[k_arr] = _solve_node(v_arr_old, c_mid, i[k_arr - 1] - i[k_arr],
                                       0.0, 0.0, arrester, theta, v_lim)

            # far end (short circuit is just a fixed node)
            if g_load == np.inf:
                v[-1] = 0.0
            else:
                arr_here = arrester if k_arr == n_cells else None
                v[-1] = _solve_node(v_load_old, c_end, i[-1], g_load, 0.0,
                                    arr_here, theta, v_lim)

            rec[:, n + 1] = v[idx]
            if snap_every and (n + 1) % snap_every == 0:
                snaps.append(v.copy())
                snap_t.append((n + 1) * dt)

    volts = {name: rec[j] for j, name in enumerate(names)}

    i_arr, energy = None, 0.0
    if arrester is not None:
        i_arr = arrester.current(volts["arrester"])
        energy = float(_trapezoid(volts["arrester"] * i_arr, t))

    finite = bool(np.isfinite(rec).all())
    stable = finite and float(np.abs(rec).max()) < 20.0 * src.peak

    return SimResult(
        t=t, x=np.linspace(0.0, line.length, n_cells + 1), v=volts,
        snap_t=np.array(snap_t), snap_v=np.array(snaps),
        arrester_current=i_arr, arrester_energy=energy,
        stable=stable, dt=dt, dx=dx)


# ---------------------------------------------------------------------------
# Analytical reference (lattice / bounce diagram, lossless line)
# ---------------------------------------------------------------------------
def lattice_load_voltage(t, line: Line, src: Source, r_load: float, n_bounce: int = 80):
    """
    Exact far-end voltage for resistive terminations.

        V_inc(t) = Vs(t) * Z0 / (Z0 + Rs)
        Gs = (Rs - Z0) / (Rs + Z0),   Gl = (Rl - Z0) / (Rl + Z0)
        V_load(t) = (1 + Gl) * sum_n (Gs * Gl)^n * V_inc(t - T - 2nT)
    """
    z0, rs = line.z0, src.r_s
    g_s = (rs - z0) / (rs + z0)
    g_l = 1.0 if math.isinf(r_load) else (r_load - z0) / (r_load + z0)
    big_t = line.delay

    t = np.asarray(t, dtype=float)
    total = np.zeros_like(t)
    for n in range(n_bounce):
        td = t - big_t - 2.0 * n * big_t
        total += (g_s * g_l) ** n * np.where(td >= 0, src.waveform(td), 0.0) * z0 / (z0 + rs)
    return (1.0 + g_l) * total


def rms_error(num, ref) -> float:
    """RMS difference as a fraction of the reference peak."""
    return float(np.sqrt(np.mean((num - ref) ** 2)) / np.max(np.abs(ref)))
