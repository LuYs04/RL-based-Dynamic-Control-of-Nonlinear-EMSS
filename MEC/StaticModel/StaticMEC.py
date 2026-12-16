import numpy as np
import matplotlib.pyplot as plt


def bh_scalar(z: float) -> float:
    """Nonlinear B-H magnetization curve H(B) for steel"""
    if z < 0.0:
        return 0.0
    elif z < 1.9:
        return -1818.18 * np.log(1.0 - z / 1.9)
    else:
        return 10000.0 + z


def bh_vec(z: np.ndarray) -> np.ndarray:
    """Nonlinear B-H magnetization curve H(B) for steel"""
    z_arr = np.asarray(z, dtype=float)
    out = np.zeros_like(z_arr)

    mask_mid = (z_arr >= 0.0) & (z_arr < 1.9)
    mask_high = z_arr >= 1.9

    out[mask_mid] = -1818.18 * np.log(1.0 - z_arr[mask_mid] / 1.9)
    out[mask_high] = 10000.0 + z_arr[mask_high]
    return out


def compute_f_batch(
    X: np.ndarray,
    n: int,
    R_d: float,
    Fi_ld: float,
    S_ld: float,
    S_ldv1: float,
    S_ldv2: float,
    S_bsv1: float,
    S_bsv2: float,
    S_cr: float,
    S_cd: float,
    S_bs: float,
    l_s_crk: float,
    l_s_ld: float,
    l_s_ldv: float,
    l_s_bs: float,
    l_s_bsv: float,
    R_delta1: float,
    R_delta2: float,
) -> np.ndarray:

    m = X.shape[0]
    F = np.zeros((m, 2 * n + 1), dtype=float)

    # 1. Bottom loop equation: f(2*n+1) -> index 2*n (air gaps + armature + 1st core slice)
    const_term_first_loop = (
        Fi_ld * R_delta1
        + Fi_ld * R_delta2
        + bh_scalar(Fi_ld / S_ld) * l_s_ld
        + bh_scalar(Fi_ld / S_ldv1) * l_s_ldv
        + bh_scalar(Fi_ld / S_ldv2) * l_s_ldv
        + bh_scalar(Fi_ld / S_cr) * l_s_crk
        + bh_scalar(Fi_ld / S_cd) * l_s_crk
    )
    F[:, 2 * n] = const_term_first_loop - X[:, 0] * R_d - X[:, 2 * n]

    # 2. Intermediate loop equations: f(1 .. n-1) -> indices 0 .. n-2
    if n > 1:
        phi_mid = X[:, n : 2 * n - 1]  # shape: (m, n-1)
        F[:, 0 : n - 1] = (
            bh_vec(phi_mid / S_cr) * l_s_crk
            + bh_vec(phi_mid / S_cd) * l_s_crk
            + X[:, 0 : n - 1] * R_d
            - X[:, 1:n] * R_d
            - X[:, 2 * n : 2 * n + 1]
        )

    # 3. Top loop equation: f(n) -> index n-1 ((n+1)-th slice + upper base/yoke)
    phi_top = X[:, 2 * n - 1]
    F[:, n - 1] = (
        bh_vec(phi_top / S_cr) * l_s_crk
        + bh_vec(phi_top / S_cd) * l_s_crk
        + bh_vec(phi_top / S_bs) * l_s_bs
        + bh_vec(phi_top / S_bsv1) * l_s_bsv
        + bh_vec(phi_top / S_bsv2) * l_s_bsv
        + X[:, n - 1] * R_d
        - X[:, 2 * n]
    )

    # 4. Node flux conservation equations: f(n+1 .. 2*n) -> indices n .. 2*n-1
    F[:, n] = -X[:, n] + Fi_ld + X[:, 0]
    if n > 1:
        F[:, n + 1 : 2 * n] = (
            -X[:, n + 1 : 2 * n] + X[:, n : 2 * n - 1] + X[:, 1:n]
        )
    return F


def run_mec(seed: int = 42):
    # Geometric and physical parameters [m] (matching Lusine.m)
    r1 = 10.45e-3
    r2 = 25.4e-3
    r3 = 27.55e-3
    b_ld = 6.3e-3
    b_bs = 7.3e-3
    l_cr = 29.5e-3
    myu_0 = 4.0 * np.pi * 1.0e-7

    # Cross-sectional areas [m^2] and effective magnetic path lengths [m]
    S_cd = np.pi * (r3 * r3 - r2 * r2)
    S_cr = np.pi * r1 * r1
    S_ld = 0.25 * (r3 + r2 - r1) * np.pi * b_ld
    S_bs = 0.25 * (r3 + r2 - r1) * np.pi * b_bs
    S_delta1 = S_cr
    S_delta2 = S_cd
    S_ldv1 = S_delta1
    S_ldv2 = S_delta2
    S_bsv1 = S_cr
    S_bsv2 = S_cd

    l_s_cr = l_cr
    l_s_cd = l_s_cr
    l_s_ld = 0.5 * (r3 + r2 - r1)
    l_s_bs = l_s_ld
    l_s_ldv = 0.5 * b_ld
    l_s_bsv = 0.5 * b_bs

    # Specific radial leakage permeance between inner core and outer shell [H/m]
    lyambda_d = myu_0 * 2.0 * np.pi / np.log(r2 / r1)

    rng = np.random.default_rng(seed)

    plt.figure(figsize=(8.5, 5.5))
    colors = plt.cm.tab10.colors

    delta = 0.0
    for p in range(5):
        Fi_delta = 0.1e-4  # Initial air-gap flux: 1e-5 Wb
        delta += 0.2e-3    # Step air gap by 0.2 mm (0.2 mm to 1.0 mm)
        delta_cur = delta

        R_delta1 = delta / (myu_0 * S_delta1)
        R_delta2 = delta / (myu_0 * S_delta2)

        ittt = []
        flux_values = []

        for it in range(10):
            n = 1
            while n < 5000:
                Fi_ld = Fi_delta
                l_s_crk = l_s_cr / (n + 1)
                R_d = 1.0 / (l_s_crk * lyambda_d)

                dim = 2 * n + 1
                x = 0.0001 * rng.random(dim)

                tol = 1e-8
                max_iter = 100
                dx = 1e-6

                args = (
                    n, R_d, Fi_ld, S_ld, S_ldv1, S_ldv2, S_bsv1, S_bsv2,
                    S_cr, S_cd, S_bs, l_s_crk, l_s_ld, l_s_ldv, l_s_bs, l_s_bsv,
                    R_delta1, R_delta2,
                )

                # Newton-Raphson solver with finite-difference Jacobian
                for _ in range(max_iter):
                    f = compute_f_batch(x[np.newaxis, :], *args)[0]
                    if np.linalg.norm(f) < tol:
                        break

                    # Vectorized finite-difference Jacobian evaluation
                    X_pert = np.tile(x, (dim, 1)) + np.eye(dim) * dx
                    F_pert = compute_f_batch(X_pert, *args)
                    J = (F_pert - f).T / dx

                    dx_vec = -np.linalg.solve(J, f)
                    x = x + dx_vec

                # Mesh convergence criterion (< 1% relative difference between top two slices)
                if abs(x[2 * n - 1] - x[2 * n - 2]) < 0.01 * x[2 * n - 1]:
                    break

                n += 1

            F_total = x[2 * n] * (n + 1)
            print(
                f"delta = {delta_cur*1e3:.1f} mm | Phi_g = {Fi_delta:.6f} Wb | "
                f"F = {F_total:.4f} At | n = {n}"
            )

            ittt.append(F_total)
            flux_values.append(Fi_delta)
            Fi_delta += 0.00003

        plt.plot(
            flux_values,
            ittt,
            linewidth=2,
            color=colors[p],
            label=f"$\\delta = {delta_cur*1e3:.3f}$ mm",
        )

    plt.xlabel("Magnetic flux $\\Phi_g$ (Wb)")
    plt.ylabel("Magnetomotive force $F$ (At)")
    plt.title("Static MEC Characteristics $F(\\Phi_g)$ for Different Air Gaps $\\delta$")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig("mec_curves.png", dpi=200)
    print("\nSaved plot to 'mec_curves.png'.")


if __name__ == "__main__":
    run_mec()