# Lightning surge on a transmission line (1D FDTD)

A small Python simulation of a lightning surge travelling along an overhead
line, bouncing off the far end, and (optionally) getting clamped by a surge
arrester. It started as a project for a programming and simulation unit in my
electrical engineering degree, and I've since cleaned it up and added tests.

![surge hitting an arrester](docs/surge_animation.gif)

The animation shows a 1.2/50 µs surge reaching the open end of a 3 km line
with an arrester installed there. Without the arrester the voltage would
double to 1000 kV at the open end. With it, the end is held at about 600 kV.

## What it does

- Solves the telegrapher's equations on a staggered grid (leapfrog FDTD), with
  optional series resistance for a lossy line.
- Drives the line from a Thevenin source (voltage source plus source resistance)
  using a standard 1.2/50 µs double-exponential impulse.
- Handles open, short and resistive far-end terminations.
- Includes a non-linear ZnO arrester (power-law V-I curve) that can sit at any
  point along the line. Its node is solved implicitly each time step.
- Compares the simulation to the analytical bounce (lattice) diagram.

## Running it

```bash
pip install -r requirements.txt

python run_studies.py                  # all studies, 5 m grid (a few seconds)
python run_studies.py --fast           # 10 m grid, fewer sweep points
python run_studies.py --only arrester sweeps
python run_studies.py --animate        # also writes the GIF
```

Figures go to `results/` (change it with `--outdir`). To run the tests:

```bash
pip install pytest
pytest -q
```

You can also use the solver directly:

```python
import numpy as np
from surge_fdtd import Line, Source, Arrester, simulate

res = simulate(Line(), Source(r_s=400.0), r_load=np.inf,
               arrester=Arrester(v_ref=600e3, position=1.0))

print(res.peak("load") / 1e3, "kV at the far end")
print(res.arrester_energy / 1e3, "kJ absorbed")
```

## Results

All of these use a 3 km line with Z0 = 400 Ω, travelling at the speed of
light, and a 1 MV open-circuit surge. The numbers are illustrative, this is not
a design study.

### Validation

![validation](docs/fig1_validation.png)

For four different terminations the FDTD result matches the analytical bounce
diagram. The agreement is exact to rounding error, and the numerics section
below explains why.

### Arrester placement

![arrester](docs/fig3_arrester.png)

| Case | Peak at far end | Arrester energy |
|---|---|---|
| No arrester | 1000.0 kV | - |
| Arrester at the far end | 600.0 kV | 11.8 kJ |
| Arrester at mid-line | 996.2 kV | 11.1 kJ |

The mid-line arrester barely helps the equipment at the end. The surge doubles
at the open end before the reflected wave gets back to the arrester, so the
damage is already done by the time it conducts.

### Rating and separation distance

![sweeps](docs/fig4_sweeps.png)

- Lowering the arrester reference voltage from 900 kV to 450 kV brings the peak
  at the equipment down from 862 kV to 456 kV, but the energy it has to absorb
  rises from 2.6 kJ to 16.6 kJ.
- Moving the arrester away from the equipment costs protection quickly. At 60 m
  the peak is already 744 kV, at 120 m it is 892 kV, and beyond about 300 m
  the arrester does nothing for the far end.

### Space-time picture

![bounce diagram](docs/fig2_bounce_diagram.png)

## Numerics

![numerics](docs/fig5_numerics.png)

**Boundary treatment.** The line itself is the usual second-order leapfrog
scheme. The ends and the arrester are half-cell nodes with a shunt element, and
those are advanced with a theta-method update. My first version used backward
Euler there (`theta=1`). The default is now Crank-Nicolson (`theta=0.5`), which
is second order.

**The magic time step.** With Courant number S = v·dt/dx = 1 and
Crank-Nicolson ends, the numerical solution matches the lattice diagram to
rounding error for resistive terminations. It works because the leapfrog
update gives exactly `i0 = v0/Z0` for a forward wave at S = 1, and then the
trapezoidal source node reduces to `v[n+1] + v[n] = Vinc[n+1] + Vinc[n]`,
which the exact solution satisfies. Backward Euler at the same S is still off
by about 0.08 % RMS on a 5 m grid. Because of this, the validation plot is run at S = 1.

**Convergence at S < 1.** This part is less tidy. With the real surge waveform
both schemes converge at roughly first order, because the double exponential
has a kink at t = 0 and numerical dispersion handles kinks badly. If I round
the start off slightly (`Source(onset=0.3e-6)`, only used for this study),
Crank-Nicolson improves to about second order (error drops 3.9× when dx is
halved from 5 m to 2.5 m) while backward Euler stays near first order. So the
better boundary treatment helps, but you only see the full benefit with a
smooth excitation.

**Stability.** At S = 1.02 the run blows up, as expected from the Courant
condition. `SimResult.stable` flags it.

**Lossy line.** With R' = 0.02 Ω/m and a matched load, the peak drops to 0.928
of the lossless value, against 0.928 from the low-loss estimate
exp(-R'·l / 2Z0).

## Layout

```
surge_fdtd.py        solver, parameter classes, analytical reference
run_studies.py       the studies and figures (command line entry point)
test_surge_fdtd.py   pytest checks (lattice match, convergence, stability, ...)
docs/                figures used in this README
```

## Limitations

- Single-conductor equivalent line. No multi-conductor coupling, no towers,
  footing resistance or flashover.
- Losses are constant R'. No frequency dependence, no corona.
- The arrester is a static power law. There is no lead inductance or
  temperature dependence.
- The source is a Thevenin equivalent of the surge, not a lightning channel model.

## Licence

MIT, see [LICENSE](LICENSE).
