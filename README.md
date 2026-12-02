# 1D Quantum Bound-State Solver

A Python script that solves the 1D time-independent Schrödinger equation numerically and checks the results against the exact solutions for the quantum harmonic oscillator.

## How it works

* **Grid setup:** Splits an interval `[-L, L]` into `N` evenly spaced points (working in natural units where `hbar = m = omega = 1`) and sets the wavefunction to zero at both ends.
* **Matrix Hamiltonian:** Approximates the second derivative using a standard central finite difference, turning the kinetic energy operator into a symmetric tridiagonal matrix, and adds `V(x) = 0.5 * x^2` along the diagonal.
* **Solving & checking:** Uses `np.linalg.eigh` to find the energy eigenvalues and eigenstates, prints out the error against the exact energy levels (`E_n = n + 0.5`), and plots the first four numerical states against the analytical Hermite-Gaussian wavefunctions.

## Running it

Requires `numpy` and `matplotlib`:

```bash
python schrodinger_bound_states.py
```

![Harmonic Oscillator Bound States](harmonic_oscillator_bound_states.png)