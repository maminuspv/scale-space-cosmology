#!/usr/bin/env python3
"""
verify_viscous_attractor.py

Numerical verification and figure generation suite for:
"Cosmological Acceleration from Scale-Space Metric Enthalpy Degradation:
 A Thermodynamically Consistent Resolution to the Dark Energy Problem"
Author: Matthew B. Minus

Generates:
  1. fig1_schematic.pdf      - Normalized effective dark energy density \rho_DE(z)/\rho_DE(0)
  2. fig2_phase_portrait.pdf - Autonomous phase-space portrait in the (\Omega_DE, w_DE) plane
  3. fig3_observables.pdf    - 3-panel background observables: H(z)/[H_0(1+z)], q(z), and w_DE(z)
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# ==============================================================================
# 1. PUBLICATION PLOTTING STYLE (APS / PRD FORMAT)
# ==============================================================================
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman']
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['xtick.top'] = True
mpl.rcParams['ytick.right'] = True
mpl.rcParams['font.size'] = 10

# ==============================================================================
# 2. BASELINE COSMOLOGICAL & SCALE-SPACE PARAMETERS
# ==============================================================================
H0 = 67.5                  # Hubble constant [km s^-1 Mpc^-1]
OMEGA_M0 = 0.31            # Present matter density parameter
X0 = 1.0 - OMEGA_M0        # Present enthalpy degradation density parameter (0.69)
TAU_TILDE = 0.15           # Dimensionless relaxation time \tilde{\tau}

# Unit conversion: 1 Mpc / (1 km/s) in Gyr
MPC_KM_S_TO_GYR = 977.79222168
T_HUBBLE_GYR = MPC_KM_S_TO_GYR / H0   # ~14.4858 Gyr


# ==============================================================================
# 3. ANALYTICAL BACKGROUND FUNCTIONS
# ==============================================================================
def w_de_z(z, tau_t=TAU_TILDE):
    """Effective dark energy equation of state w_DE(z) [Eq. (18)]."""
    return -1.0 / (1.0 + (tau_t * (1.0 + z))**2)


def rho_de_ratio(z, tau_t=TAU_TILDE):
    """Normalized dark energy density \rho_DE(z) / \rho_DE(0) [Eq. (20)]."""
    num = 1.0 + (tau_t * (1.0 + z))**2
    den = 1.0 + tau_t**2
    return (num / den)**1.5


def E_attractor(z, om0=OMEGA_M0, tau_t=TAU_TILDE):
    """Normalized expansion rate E(z) = H(z)/H_0 [Eq. (21)]."""
    x0 = 1.0 - om0
    return np.sqrt(om0 * ((1.0 + z)**3) + x0 * rho_de_ratio(z, tau_t))


def E_lcdm(z, om0=OMEGA_M0):
    """Standard flat LCDM normalized expansion rate E(z)."""
    return np.sqrt(om0 * ((1.0 + z)**3) + (1.0 - om0))


def q_attractor(z, om0=OMEGA_M0, tau_t=TAU_TILDE):
    """Deceleration parameter q(z) = -1 + (1+z) * d(ln E)/dz for our attractor."""
    x0 = 1.0 - om0
    rho_de = x0 * rho_de_ratio(z, tau_t)
    E2 = om0 * ((1.0 + z)**3) + rho_de
    w_eff = (rho_de * w_de_z(z, tau_t)) / E2
    return 0.5 * (1.0 + 3.0 * w_eff)


def q_lcdm(z, om0=OMEGA_M0):
    """Deceleration parameter q(z) for standard flat LCDM."""
    E2 = om0 * ((1.0 + z)**3) + (1.0 - om0)
    w_eff = -(1.0 - om0) / E2
    return 0.5 * (1.0 + 3.0 * w_eff)


# ==============================================================================
# 4. NUMERICAL QUADRATURE & BENCHMARK AUDIT
# ==============================================================================
def run_benchmarks():
    print("=" * 72)
    print(" SCALE-SPACE METRIC ENTHALPY DEGRADATION: BENCHMARK VERIFICATION")
    print("=" * 72)

    # 1. Cosmic Age Quadrature [Eq. (22)-(23)]
    integrand_attr = lambda z: 1.0 / ((1.0 + z) * E_attractor(z))
    integrand_lcdm = lambda z: 1.0 / ((1.0 + z) * E_lcdm(z))

    age_attr, _ = quad(integrand_attr, 0.0, np.inf)
    age_lcdm, _ = quad(integrand_lcdm, 0.0, np.inf)

    t0_attr_gyr = age_attr * T_HUBBLE_GYR
    t0_lcdm_gyr = age_lcdm * T_HUBBLE_GYR

    print(f"Age of Universe (Attractor): {t0_attr_gyr:.3f} Gyr")
    print(f"Age of Universe (LambdaCDM): {t0_lcdm_gyr:.3f} Gyr")

    # 2. Cosmic Deceleration-Acceleration Transition Redshift (q(z_t) = 0)
    zt_attr = brentq(q_attractor, 0.0, 2.0)
    zt_lcdm = brentq(q_lcdm, 0.0, 2.0)

    print(f"Transition Redshift z_t (Attractor): {zt_attr:.4f}")
    print(f"Transition Redshift z_t (LambdaCDM): {zt_lcdm:.4f}")
    print("=" * 72)

    return zt_attr, zt_lcdm


# ==============================================================================
# 5. FIGURE 1: NORMALIZED DARK ENERGY DENSITY SCHEMATIC
# ==============================================================================
def plot_fig1():
    fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)

    z_vals = np.linspace(0.0, 12.0, 500)
    for tau_val, col, ls, lbl in [
        (0.10, '#2874a6', '-.', r'Scale-Space Attractor ($\tilde{\tau} = 0.10$)'),
        (0.15, '#1b4f72', '-',  r'Scale-Space Attractor ($\tilde{\tau} = 0.15$)'),
        (0.25, '#5dade2', ':',  r'Scale-Space Attractor ($\tilde{\tau} = 0.25$)'),
    ]:
        lw = 2.0 if tau_val == 0.15 else 1.4
        ax.plot(z_vals, rho_de_ratio(z_vals, tau_val), color=col, ls=ls, lw=lw, label=lbl)

    ax.axhline(1.0, color='#c0392b', ls='--', lw=1.5, label=r'Standard $\Lambda$CDM ($\rho_\Lambda = \mathrm{const}$)')

    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.65, 5.4)
    ax.set_xlabel(r'Cosmological Redshift $z$')
    ax.set_ylabel(r'Normalized Density $\rho_{\mathrm{DE}}(z)/\rho_{\mathrm{DE}}(0)$')
    ax.legend(loc='upper left', frameon=True, fontsize=7.0, framealpha=0.9)
    ax.grid(True, ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('fig1_schematic.pdf', format='pdf', bbox_inches='tight')
    plt.close()
    print("[SAVED] fig1_schematic.pdf")


# ==============================================================================
# 6. FIGURE 2: AUTONOMOUS PHASE-SPACE PORTRAIT
# ==============================================================================
def plot_fig2():
    fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)

    x_grid = np.linspace(0.04, 0.99, 18)
    w_grid = np.linspace(-1.05, 0.05, 18)
    X, W = np.meshgrid(x_grid, w_grid)

    dX = 3.0 * X * (1.0 - X) * (-W)
    dW = -2.0 * W * (1.0 + W)

    norm = np.hypot(dX, dW)
    norm[norm == 0] = 1.0
    ax.quiver(X, W, dX / norm, dW / norm, color='#bdc3c7', alpha=0.75, pivot='mid', scale=24)

    z_traj = np.logspace(-2.5, 2.0, 600) - 1.0
    z_traj = z_traj[z_traj >= -0.99]

    for tau_i, al in [(0.08, 0.45), (0.15, 1.0), (0.25, 0.45), (0.40, 0.35)]:
        E2 = OMEGA_M0 * ((1.0 + z_traj)**3) + X0 * rho_de_ratio(z_traj, tau_i)
        x_traj = (X0 * rho_de_ratio(z_traj, tau_i)) / E2
        w_traj = w_de_z(z_traj, tau_i)
        lw = 2.2 if tau_i == 0.15 else 1.2
        lbl = r'Fiducial Trajectory ($\tilde{\tau} = 0.15$)' if tau_i == 0.15 else None
        ax.plot(x_traj, w_traj, color='#1b4f72', lw=lw, alpha=al, label=lbl)

    ax.scatter([0.0], [0.0], color='#e67e22', s=45, zorder=5, label=r'Matter Saddle $P_{\mathrm{m}}(0,0)$')
    ax.scatter([1.0], [-1.0], color='#27ae60', s=55, zorder=6, label=r'de Sitter Attractor $P_{\mathrm{dS}}(1,-1)$')
    ax.scatter([X0], [w_de_z(0.0)], color='#c0392b', marker='*', s=95, zorder=7,
               label=rf'Present ($x_0={X0:.2f}, w_0\approx -0.98$)')

    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-1.12, 0.12)
    ax.set_xlabel(r'Dark Energy Density Parameter $x \equiv \Omega_{\mathrm{DE}}$')
    ax.set_ylabel(r'Equation of State $w_{\mathrm{DE}}$')
    ax.legend(loc='upper right', frameon=True, fontsize=6.8, framealpha=0.92)
    ax.grid(True, ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('fig2_phase_portrait.pdf', format='pdf', bbox_inches='tight')
    plt.close()
    print("[SAVED] fig2_phase_portrait.pdf")


# ==============================================================================
# 7. FIGURE 3: 3-PANEL BACKGROUND OBSERVABLES
# ==============================================================================
def plot_fig3(zt_attr, zt_lcdm):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), dpi=300)
    plt.subplots_adjust(wspace=0.32)

    z = np.linspace(0.0, 3.0, 500)

    # Panel (a): Comoving Hubble parameter
    ax0 = axes[0]
    ax0.plot(z, E_attractor(z) / (1.0 + z), color='#1b4f72', lw=2.0, label=r'Scale-Space')
    ax0.plot(z, E_lcdm(z) / (1.0 + z), color='#c0392b', ls='--', lw=1.6, label=r'$\Lambda$CDM')
    ax0.set_xlim(0.0, 3.0)
    ax0.set_ylim(0.88, 1.35)
    ax0.set_xlabel(r'Redshift $z$')
    ax0.set_ylabel(r'$H(z) / [H_0(1+z)]$')
    ax0.set_title(r'(a) Expansion History', fontsize=9.0)
    ax0.legend(loc='upper left', frameon=True, fontsize=7.2, framealpha=0.9)
    ax0.grid(True, ls=':', alpha=0.4)

    # Panel (b): Deceleration parameter q(z)
    ax1 = axes[1]
    ax1.plot(z, q_attractor(z), color='#1b4f72', lw=2.0, label=rf'Attractor ($z_t = {zt_attr:.2f}$)')
    ax1.plot(z, q_lcdm(z), color='#c0392b', ls='--', lw=1.6, label=rf'$\Lambda$CDM ($z_t = {zt_lcdm:.2f}$)')
    ax1.axhline(0.0, color='#2c3e50', ls=':', lw=1.1)
    ax1.scatter([zt_attr], [0.0], color='#1b4f72', s=30, zorder=5)
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(-0.65, 0.58)
    ax1.set_xlabel(r'Redshift $z$')
    ax1.set_ylabel(r'Deceleration Parameter $q(z)$')
    ax1.set_title(r'(b) Cosmic Transition $q(z)$', fontsize=9.0)
    ax1.legend(loc='lower right', frameon=True, fontsize=7.0, framealpha=0.9)
    ax1.grid(True, ls=':', alpha=0.4)

    # Panel (c): Dynamical Dark Energy EOS w_DE(z)
    ax2 = axes[2]
    ax2.plot(z, w_de_z(z), color='#1b4f72', lw=2.0, label=r'Scale-Space $w_{\mathrm{DE}}$')
    ax2.axhline(-1.0, color='#c0392b', ls='--', lw=1.5, label=r'Phantom ($-1$)')
    ax2.set_xlim(0.0, 3.0)
    ax2.set_ylim(-1.05, -0.60)
    ax2.set_xlabel(r'Redshift $z$')
    ax2.set_ylabel(r'Equation of State $w_{\mathrm{DE}}(z)$')
    ax2.set_title(r'(c) Dynamical EOS $w_{\mathrm{DE}}(z)$', fontsize=9.0)
    ax2.legend(loc='upper left', frameon=True, fontsize=7.2, framealpha=0.9)
    ax2.grid(True, ls=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig('fig3_observables.pdf', format='pdf', bbox_inches='tight')
    plt.close()
    print("[SAVED] fig3_observables.pdf")


# ==============================================================================
# MAIN EXECUTION ENTRYPOINT
# ==============================================================================
if __name__ == '__main__':
    zt_a, zt_l = run_benchmarks()
    plot_fig1()
    plot_fig2()
    plot_fig3(zt_a, zt_l)
