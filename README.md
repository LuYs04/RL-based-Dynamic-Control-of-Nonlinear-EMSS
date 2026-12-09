# Nonlinear Modeling and Reinforcement Learning Control of an Electromagnetic Suspension System (EMSS)

Master's thesis project focused on physics-based nonlinear modeling, fast surrogate table generation, and future reinforcement learning control of an inherently unstable **Electromagnetic Suspension System (EMSS)**.

## Overview

An Electromagnetic Suspension System (EMSS) levitates a ferromagnetic armature without mechanical contact using controlled electromagnetic attraction. Because magnetic pulling force scales inversely with the square of the air gap and ferromagnetic steel saturates at high currents (nonlinear **B-H** characteristic), open-loop levitation is inherently unstable and requires fast, active feedback control.

This repository implements the **Python** physics modeling pipeline—converting a high-fidelity static nonlinear Magnetic Equivalent Circuit (MEC) solver into fast 2D surrogate look-up tables ready for real-time dynamic simulation and controller training.

## Current Implementation

1. **Static Nonlinear Magnetic Equivalent Circuit (MEC) Model (`MEC/StaticMEC.py`)**
   - Models an axisymmetric cylindrical (pot-core) electromagnet and suspended ferromagnetic disc.
   - Accounts for ferromagnetic core saturation via a logarithmic **B-H** curve ($B_{\text{sat}} = 1.9\text{ T}$), coaxial radial window flux leakage via adaptive axial discretization, and Maxwell's stress tensor for attractive force calculation.
   - Uses a flux-driven Newton-Raphson solver to compute coil current $i$, flux linkage $\Psi$, and magnetic pulling force $F_{\text{mag}}$ across operating points.

2. **2D Surrogate Look-Up Tables (`MEC/2D_look_up_tables/`)**
   - Evaluates the static nonlinear MEC solver offline across a structured $30 \times 60$ operating grid ($\delta \in [0, 2]\text{ mm}$, $i \in [0, 10]\text{ A}$) and exports the dataset to `2D_look_up_tables.mat`.
   - Stores forward 2D maps for magnetic force $F_{\text{mag}}(\delta, i)$ and flux linkage $\Psi(\delta, i)$, along with a row-wise PCHIP inverse look-up table $i(\delta, \Psi)$ to enable microsecond 2D interpolation without iterative root-finding or numerical partial differentiation.

## Repository Structure

```text
├── MEC/
│   ├── StaticMEC.py              # Nonlinear flux-driven MEC solver (Newton-Raphson)
│   └── 2D_look_up_tables/        # Surrogate grid generation, interpolation & .mat tables
├── .gitignore
└── README.md
