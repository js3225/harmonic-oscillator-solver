---

**2. `quantum-wavepacket-scattering/README.md`**

```markdown
# 1D Quantum Bound States & Wavepacket Tunnelling

A numerical companion project for my Directed Reading Programme in Quantum Mechanics (working through David Tong's Cambridge lecture notes). All calculations use natural units (`hbar = m = 1`).

## What it does
- **Harmonic oscillator bound states:** Discretizes the 1D time-independent Schrödinger equation as a tridiagonal matrix and diagonalizes it to recover the lowest energy eigenvalues (`0.5, 1.5, 2.5, 3.5`) and normalized eigenstates.
- **Wavepacket tunnelling:** Uses the split-step Fourier method to evolve a Gaussian wavepacket hitting a rectangular potential barrier whose height exceeds the packet's mean kinetic energy (`E_0 < V_0`). It checks that total probability stays conserved and compares the numerical reflection and transmission probabilities (`R` and `T`) against the analytical barrier formula integrated over the wavepacket's momentum distribution.

![Quantum Summary](quantum_summary.png)

## Planned additions
- Plotting the wavepacket in momentum space to verify the uncertainty principle numerically.
- Double-barrier resonant tunnelling and finite square well bound states.

## How to run
```bash
pip install numpy matplotlib pillow
python quantum_solver.py