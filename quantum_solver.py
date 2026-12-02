
from math import factorial
import numpy as np
import matplotlib.pyplot as plt


def exact_harmonic_oscillator_state(n: int, x: np.ndarray) -> np.ndarray:
    """Analytical normalised eigenstate psi_n(x) for the 1D harmonic oscillator."""
    norm = 1.0 / np.sqrt((2.0**n) * factorial(n) * np.sqrt(np.pi))
    coeffs = [0] * n + [1]
    H_n = np.polynomial.hermite.hermval(x, coeffs)
    return norm * H_n * np.exp(-0.5 * x**2)


def solve_1d_schrodinger(L: float = 8.0, N: int = 1000):
    """Build and diagonalise the discrete Hamiltonian H = T + V on (-L, L)."""
    # Interior grid points with Dirichlet boundary conditions psi(-L) = psi(L) = 0
    grid = np.linspace(-L, L, N + 2)
    x = grid[1:-1]
    dx = x[1] - x[0]

    # Symmetric tridiagonal kinetic energy matrix T = -1/2 d^2/dx^2
    main_diag = np.full(N, 1.0 / dx**2)
    off_diag = np.full(N - 1, -0.5 / dx**2)
    T = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)

    # Diagonal potential energy matrix V(x) = 1/2 x^2
    V_x = 0.5 * x**2
    V = np.diag(V_x)

    # Solve H psi = E psi using NumPy's Hermitian eigensolver
    H = T + V
    energies, eigenvectors = np.linalg.eigh(H)

    # Normalise eigenvectors with respect to the L^2 grid inner product
    states = np.zeros_like(eigenvectors)
    for n in range(N):
        psi = eigenvectors[:, n]
        states[:, n] = psi / np.sqrt(np.sum(psi**2) * dx)

    return x, V_x, energies, states


def main():
    x, V_x, energies, states = solve_1d_schrodinger(L=8.0, N=1000)

    # 1. Print numerical vs. analytical energy eigenvalues
    print(f"{'n':<4} {'Numerical E_n':<16} {'Exact E_n':<12} {'Abs Error':<12}")
    print("-" * 46)
    for n in range(6):
        exact_E = n + 0.5
        err = abs(energies[n] - exact_E)
        print(f"{n:<4} {energies[n]:<16.8f} {exact_E:<12.4f} {err:<12.2e}")

    # 2. Plot lowest four eigenstates shifted by their energy levels
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(x, V_x, color="black", linewidth=1.4, label=r"$V(x) = \frac{1}{2}x^2$")

    for n in range(4):
        psi_num = states[:, n]
        psi_exact = exact_harmonic_oscillator_state(n, x)

        # Align arbitrary eigenvector sign (+/- 1) with the analytical wavefunction
        if np.dot(psi_num, psi_exact) < 0:
            psi_num = -psi_num

        E_n = energies[n]
        ax.axhline(E_n, color="grey", linestyle=":", linewidth=0.8)
        line = ax.plot(x, E_n + 0.45 * psi_num, linewidth=1.8, label=rf"$n={n}$ ($E_{n}={E_n:.4f}$)")
        ax.plot(x, E_n + 0.45 * psi_exact, linestyle="--", color=line[0].get_color(), alpha=0.85)

    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(0.0, 4.3)
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Energy $E$ / Shifted Wavefunction $\psi_n(x)$")
    ax.set_title("1D Quantum Harmonic Oscillator: Finite-Difference vs. Analytical States")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig("harmonic_oscillator_bound_states.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()