"""
Sanity checks for the solver. Run with:  pytest -q
Everything uses the default 3 km / 400 ohm line and a 1 MV surge.
"""
from dataclasses import replace

import numpy as np
import pytest

from surge_fdtd import (Arrester, Line, Source, lattice_load_voltage, rms_error,
                        simulate)

LINE = Line()


def err_vs_lattice(r_load, src, **kw):
    res = simulate(LINE, src, r_load, **kw)
    return rms_error(res.v["load"], lattice_load_voltage(res.t, LINE, src, r_load))


def test_surge_is_1p2_50():
    t1, t2 = Source().impulse_times()
    assert t1 == pytest.approx(1.2e-6, rel=0.01)
    assert t2 == pytest.approx(50e-6, rel=0.01)


def test_waveform_peak_equals_requested_peak():
    src = Source(peak=750e3)
    t = np.linspace(0, 100e-6, 200_001)
    assert src.waveform(t).max() == pytest.approx(750e3, rel=1e-6)


@pytest.mark.parametrize("r_load", [np.inf, 1600.0, 100.0, 400.0])
def test_magic_time_step_matches_lattice(r_load):
    # At S = 1 with Crank-Nicolson ends the scheme should reproduce the
    # bounce-diagram solution to rounding error.
    assert err_vs_lattice(r_load, Source(r_s=100.0), dx=10.0, courant=1.0) < 1e-9


def test_backward_euler_is_less_accurate_at_magic_step():
    src = Source(r_s=100.0)
    be = err_vs_lattice(np.inf, src, dx=10.0, theta=1.0)
    cn = err_vs_lattice(np.inf, src, dx=10.0, theta=0.5)
    assert be > 1e-4 > cn


def test_error_shrinks_with_grid_refinement():
    src = Source(r_s=100.0)
    coarse = err_vs_lattice(np.inf, src, dx=20.0, courant=0.9, t_end=100e-6)
    fine = err_vs_lattice(np.inf, src, dx=5.0, courant=0.9, t_end=100e-6)
    assert fine < coarse / 3


def test_crank_nicolson_is_second_order_for_smooth_surge():
    src = replace(Source(r_s=100.0), onset=0.3e-6)
    e10 = err_vs_lattice(np.inf, src, dx=10.0, courant=0.9, t_end=100e-6)
    e5 = err_vs_lattice(np.inf, src, dx=5.0, courant=0.9, t_end=100e-6)
    e25 = err_vs_lattice(np.inf, src, dx=2.5, courant=0.9, t_end=100e-6)
    assert np.log2(e5 / e25) > 1.7           # settles towards 2
    assert e5 / e25 > e10 / e5 * 0.9         # and the rate isn't getting worse


def test_open_end_doubles_the_incident_wave():
    res = simulate(LINE, Source(r_s=LINE.z0), np.inf, dx=10.0, t_end=60e-6)
    assert res.peak() == pytest.approx(1.0e6, rel=0.005)


def test_short_circuit_holds_far_end_at_zero():
    res = simulate(LINE, Source(r_s=LINE.z0), 0.0, dx=10.0, t_end=60e-6)
    assert np.all(res.v["load"] == 0.0)


def test_courant_above_one_blows_up_and_below_one_does_not():
    src = Source(r_s=100.0)
    assert simulate(LINE, src, np.inf, dx=10.0, courant=1.0, t_end=60e-6).stable
    assert not simulate(LINE, src, np.inf, dx=10.0, courant=1.02, t_end=60e-6).stable


def test_arrester_at_far_end_clamps_to_v_ref():
    arr = Arrester(v_ref=600e3)
    res = simulate(LINE, Source(r_s=LINE.z0), np.inf, arr, dx=10.0, t_end=60e-6)
    assert res.peak() < 1.01 * arr.v_ref
    assert res.arrester_energy > 0.0


def test_arrester_far_from_equipment_protects_less():
    src = Source(r_s=LINE.z0)
    at_load = simulate(LINE, src, np.inf, Arrester(position=1.0), dx=10.0, t_end=60e-6)
    halfway = simulate(LINE, src, np.inf, Arrester(position=0.5), dx=10.0, t_end=60e-6)
    assert halfway.peak() > 1.5 * at_load.peak()


def test_lossy_line_attenuates_like_exp_minus_rl_over_2z0():
    r_per_m = 0.02
    src = Source(r_s=LINE.z0)
    ref = simulate(LINE, src, LINE.z0, dx=10.0, t_end=40e-6).peak()
    lossy = simulate(replace(LINE, r_per_m=r_per_m), src, LINE.z0, dx=10.0, t_end=40e-6).peak()
    expected = np.exp(-r_per_m * LINE.length / (2 * LINE.z0))
    assert lossy / ref == pytest.approx(expected, rel=0.01)
