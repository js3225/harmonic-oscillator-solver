import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Natural units: hbar = 1, m = 1
hbar = 1.0
m = 1.0


def solve_harmonic_oscillator(n_states=4):
    """Solve the 1D TISE for V(x) = 0.5 * m * omega^2 * x^2 via finite differences."""
    omega = 1.0
    x = np.linspace(-7.0, 7.0, 600)
    dx = x[1] - x[0]
    V = 0.5 * m * (omega**2) * (x**2)

    # Tridiagonal Hamiltonian matrix: H = -hbar^2/(2m) d^2/dx^2 + V(x)
    diag = (hbar**2) / (m * dx**2) + V
    off_diag = -0.5 * (hbar**2) / (m * dx**2) * np.ones(len(x) - 1)
    H = np.diag(diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)

    eigvals, eigvecs = np.linalg.eigh(H)
    eigvecs = eigvecs / np.sqrt(dx)  # Normalize: integral |psi_n|^2 dx = 1

    # Fix sign convention so central lobe/peak starts positive
    for n in range(n_states):
        if eigvecs[len(x) // 2 + 10, n] < 0:
            eigvecs[:, n] *= -1.0

    return x, V, eigvals[:n_states], eigvecs[:, :n_states]


def analytical_transmission(k_arr, V0, width):
    """Exact Chapter 2 plane-wave transmission coefficient T(E) across a rectangular barrier."""
    T_vals = np.zeros_like(k_arr)
    for idx, kv in enumerate(k_arr):
        E = (hbar**2 * kv**2) / (2.0 * m)
        if E <= 1e-12:
            T_vals[idx] = 0.0
        elif E < V0:
            kappa = np.sqrt(2.0 * m * (V0 - E)) / hbar
            T_vals[idx] = 1.0 / (
                1.0 + (V0**2 * np.sinh(kappa * width) ** 2) / (4.0 * E * (V0 - E))
            )
        elif np.isclose(E, V0):
            T_vals[idx] = 1.0 / (1.0 + (m * V0 * width**2) / (2.0 * hbar**2))
        else:
            q = np.sqrt(2.0 * m * (E - V0)) / hbar
            T_vals[idx] = 1.0 / (
                1.0 + (V0**2 * np.sin(q * width) ** 2) / (4.0 * E * (E - V0))
            )
    return T_vals


def simulate_barrier_tunnelling():
    """Evolve a Gaussian wavepacket hitting a rectangular barrier (E0 < V0)."""
    N = 2048
    L_box = 200.0
    x = np.linspace(-L_box / 2, L_box / 2, N, endpoint=False)
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)

    # Rectangular barrier V(x) = V0 on [0, 2]
    V0 = 2.0
    barrier_mask = (x >= 0.0) & (x < 2.0)
    width = np.sum(barrier_mask) * dx
    V = np.where(barrier_mask, V0, 0.0)

    # Initial right-moving Gaussian wavepacket with mean energy E0 = 1.53 < V0 = 2.0
    x0, sigma, k0 = -30.0, 4.0, 1.75
    psi0 = (
        (2.0 * np.pi * sigma**2) ** (-0.25)
        * np.exp(-((x - x0) ** 2) / (4.0 * sigma**2))
        * np.exp(1j * k0 * x)
    )
    psi0 /= np.sqrt(np.sum(np.abs(psi0) ** 2) * dx)

    # Unitary Split-Step Fourier propagator
    dt = 0.02
    steps = 1600
    exp_V_half = np.exp(-0.5j * V * dt / hbar)
    exp_T = np.exp(-0.5j * (hbar * k**2 / m) * dt)

    psi = psi0.copy()
    frames = []
    times = []

    for step in range(steps):
        psi = exp_V_half * psi
        psi = np.fft.ifft(exp_T * np.fft.fft(psi))
        psi = exp_V_half * psi

        if step % 20 == 0:
            frames.append(np.abs(psi) ** 2)
            times.append(step * dt)

    # Compute numerical reflection R, transmission T, and wavepacket-averaged exact T
    norm = np.sum(np.abs(psi) ** 2) * dx
    R_num = np.sum(np.abs(psi[x < 0.0]) ** 2) * dx
    T_num = np.sum(np.abs(psi[x >= 2.0]) ** 2) * dx

    dk = k[1] - k[0]
    psi_k0 = np.fft.fft(psi0) * dx / np.sqrt(2.0 * np.pi)
    T_theory = np.sum((np.abs(psi_k0) ** 2) * analytical_transmission(k, V0, width)) * dk

    return x, V, psi0, psi, norm, R_num, T_num, T_theory, frames, times


if __name__ == "__main__":
    # Run Part 1: Harmonic Oscillator Eigenstates
    x_ho, V_ho, eigvals, eigvecs = solve_harmonic_oscillator(n_states=4)
    print("Harmonic Oscillator Eigenvalues (Numerical vs Exact):")
    for n, E in enumerate(eigvals):
        print(f"  n = {n}: E_num = {E:.5f} | E_exact = {n + 0.5:.5f}")

    # Run Part 2: Wavepacket Quantum Tunnelling
    x, V, psi0, psi_f, norm, R_num, T_num, T_theory, frames, times = (
        simulate_barrier_tunnelling()
    )
    print("\nBarrier Scattering Verification (E0 = 1.53 < V0 = 2.00):")
    print(f"  Norm conserved: {norm:.12f}")
    print(f"  R_num = {R_num:.5f}, T_num = {T_num:.5f}, R + T = {R_num + T_num:.5f}")
    print(f"  T_theory (Chapter 2 exact formula integrated over packet) = {T_theory:.5f}")

    # Save 2-panel summary figure
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=200)

    # Left Panel: Harmonic Oscillator Bound States
    ax1 = axes[0]
    ax1.plot(x_ho, V_ho, color="black", lw=1.5, label="$V(x) = \\frac{1}{2}m\\omega^2 x^2$")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for n in range(4):
        E_n = eigvals[n]
        ax1.axhline(E_n, color=colors[n], ls="--", lw=0.9, alpha=0.7)
        ax1.plot(
            x_ho,
            E_n + 0.55 * eigvecs[:, n],
            color=colors[n],
            lw=1.6,
            label=f"$n={n}$ ($E_{n}={E_n:.3f}$)",
        )
    ax1.set_xlim(-4.5, 4.5)
    ax1.set_ylim(0, 4.6)
    ax1.set_title("Quantum Harmonic Oscillator Bound States")
    ax1.set_xlabel("Position $x$")
    ax1.set_ylabel("Energy / Shifted Eigenstate $\\psi_n(x)$")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right Panel: Wavepacket Scattering & Tunnelling
    ax2 = axes[1]
    ax2.plot(x, np.abs(psi0) ** 2, color="gray", ls="--", lw=1.2, label="$|\\psi(x, 0)|^2$ (Incident)")
    ax2.plot(x, np.abs(psi_f) ** 2, color="#1f77b4", lw=1.6, label=f"$|\\psi(x, T)|^2$ ($R={R_num:.3f}, T={T_num:.3f}$)")
    ax2.fill_between(x, 0, 0.08 * V, color="crimson", alpha=0.25, label="Barrier $V_0 = 2.0$ ($E_0 < V_0$)")
    ax2.set_xlim(-65, 65)
    ax2.set_ylim(0, 0.14)
    ax2.set_title("1D Wavepacket Tunnelling Across a Rectangular Barrier")
    ax2.set_xlabel("Position $x$")
    ax2.set_ylabel("Probability Density $|\\psi(x, t)|^2$")
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("quantum_summary.png")
    plt.close()

    # Save animated GIF of wavepacket tunnelling
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    ax.fill_between(x, 0, 0.08 * V, color="crimson", alpha=0.25, label="Potential Barrier ($E_0 < V_0$)")
    (line,) = ax.plot(x, frames[0], color="#1f77b4", lw=1.8, label="$|\\psi(x,t)|^2$")
    time_label = ax.text(0.03, 0.88, "", transform=ax.transAxes, fontsize=10)
    ax.set_xlim(-65, 65)
    ax.set_ylim(0, 0.14)
    ax.set_xlabel("Position $x$")
    ax.set_ylabel("Probability Density $|\\psi(x,t)|^2$")
    ax.set_title("Time-Dependent Schrödinger Equation: Quantum Tunnelling")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    def update(i):
        line.set_ydata(frames[i])
        time_label.set_text(f"$t = {times[i]:.1f}$")
        return line, time_label

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=True)
    anim.save("wavepacket_tunnelling.gif", writer=PillowWriter(fps=20))
    plt.close()
    print("\nSaved quantum_summary.png and wavepacket_tunnelling.gif")