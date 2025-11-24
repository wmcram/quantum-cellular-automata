import numpy as np
import matplotlib.pyplot as plt

theta = np.pi / 8.0
U = np.array(
    [
        [1, 0, 0, 0],
        [0, np.cos(theta), 1j * np.sin(theta), 0],
        [0, 1j * np.sin(theta), np.cos(theta), 0],
        [0, 0, 0, 1],
    ],
    dtype=complex,
)


def initial_state(N):
    psi = np.zeros(2**N, dtype=complex)
    psi[1 << 0] = 1
    return psi


def apply_two_site(U, psi, i, N):
    psi_out = np.zeros_like(psi)
    for b in range(len(psi)):
        b0 = (b >> i) & 1
        b1 = (b >> (i + 1)) & 1
        idx = b0 * 2 + b1

        for idx2 in range(4):
            b2 = (idx2 >> 1) & 1
            b3 = idx2 & 1
            new_b = (b & ~(1 << i) & ~(1 << (i + 1))) | (b2 << i) | (b3 << (i + 1))
            psi_out[new_b] += U[idx2, idx] * psi[b]
    return psi_out


def step_qca(psi, N, t):
    start = t % 2
    for i in range(start, N - 1, 2):
        psi = apply_two_site(U, psi, i, N)
    return psi


def run_qca(N, T):
    psi = initial_state(N)
    densities = np.zeros((T, N))
    for t in range(T):
        # get local probability at each site
        for i in range(N):
            mask = 1 << i
            densities[t, i] = np.sum(
                np.abs([psi[b] for b in range(len(psi)) if b & mask]) ** 2
            )
        psi = step_qca(psi, N, t)
    return densities


dens = run_qca(N=12, T=300)

plt.figure(figsize=(8, 4))
plt.imshow(dens, aspect="auto", origin="lower", interpolation="nearest", cmap="inferno")
plt.xlabel("Cell Index")
plt.ylabel("Time step")
plt.clim(0, 1.0)
plt.colorbar(label="Probability")
plt.title("1D Quantum Cellular Automaton (pSWAP(pi/8))")
plt.show()
