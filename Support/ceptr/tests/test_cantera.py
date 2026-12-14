"""Pointwise comparison of CEPTR-generated mechanisms with Cantera.

Each mechanism is converted with CEPTR into a temporary directory, compiled
with the evaluator of Testing/Exec/CeptrCantera (AMReX headers only, nothing
to build first) and evaluated at reproducible random states. Thermodynamics,
rates of progress and production rates are compared with Cantera, in CGS
units, quantity by quantity. Transport is also checked against CEPTR itself:
the generated fits against those CEPTR computes and prints, and Simple
transport's mixture values against its mixture rules applied to the generated
species values.

These tests need a C++ compiler, make and the AMReX submodule, and take a
minute or two, so they are not run by default: run them with

    uv run pytest -m cantera -s -rx

-s prints the measured errors, -rx the known discrepancies. CEPTR_TEST_JOBS
sets how many mechanisms are converted and compiled at once (default: half
the number of CPUs, each compiling two files at once).
"""

import concurrent.futures
import contextlib
import dataclasses
import io
import os
import pathlib
import shutil
import subprocess
import sys
import threading

import cantera as ct
import numpy as np
import pytest

import ceptr.converter as cconv
import ceptr.transport as ctr

pytestmark = pytest.mark.cantera

REPO = pathlib.Path(__file__).resolve().parents[3]
EVALUATOR = REPO / "Testing" / "Exec" / "CeptrCantera"

# A mechanism with the SRI falloff (3 and 5 parameters), which none of the
# committed mechanisms use, with Troe and Lindemann falloffs and third bodies
# around it. Rates from GRI-Mech 3.0; the SRI parameters are illustrative.
SRI_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, C, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, CH3, CH4, CO, CO2,
      N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: CH3 + H (+M) <=> CH4 (+M)
  type: falloff
  low-P-rate-constant: {A: 2.62e+33, b: -4.76, Ea: 2440.0}
  high-P-rate-constant: {A: 1.39e+16, b: -0.534, Ea: 536.0}
  SRI: {A: 0.783, B: 74.0, C: 2941.0}
  efficiencies: {H2: 2.0, H2O: 6.0, CH4: 2.0, CO: 1.5, CO2: 2.0, AR: 0.7}
- equation: H + O2 (+M) <=> HO2 (+M)
  type: falloff
  low-P-rate-constant: {A: 2.8e+18, b: -0.86, Ea: 0.0}
  high-P-rate-constant: {A: 4.65e+12, b: 0.44, Ea: 0.0}
  SRI: {A: 0.45, B: 797.0, C: 979.0, D: 1.2, E: 0.1}
  efficiencies: {O2: 0.0, H2O: 0.0, CO: 0.75, CO2: 1.5, N2: 0.0, AR: 0.0}
- equation: 2 OH (+M) <=> H2O2 (+M)
  type: falloff
  low-P-rate-constant: {A: 2.3e+18, b: -0.9, Ea: -1700.0}
  high-P-rate-constant: {A: 7.4e+13, b: -0.37, Ea: 0.0}
  Troe: {A: 0.7346, T3: 94.0, T1: 1756.0, T2: 5182.0}
  efficiencies: {H2: 2.0, H2O: 6.0, CH4: 2.0, CO: 1.5, CO2: 2.0, AR: 0.7}
- equation: CO + O (+M) <=> CO2 (+M)
  type: falloff
  low-P-rate-constant: {A: 6.02e+14, b: 0.0, Ea: 3000.0}
  high-P-rate-constant: {A: 1.8e+10, b: 0.0, Ea: 2385.0}
  efficiencies: {H2: 2.0, O2: 6.0, H2O: 6.0, CH4: 2.0, CO: 1.5, CO2: 3.5,
    AR: 0.5}
- equation: H + O2 + AR <=> HO2 + AR
  rate-constant: {A: 7.0e+17, b: -0.8, Ea: 0.0}
- equation: H + OH + M <=> H2O + M
  type: three-body
  rate-constant: {A: 2.2e+22, b: -2.0, Ea: 0.0}
  efficiencies: {H2: 0.73, H2O: 3.65, CH4: 2.0, AR: 0.38}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
- equation: CH4 + OH => CH3 + H2O
  rate-constant: {A: 1.0e+08, b: 1.6, Ea: 3120.0}
"""


# Falloff reactions with a specific collider, as in C3MechLite
COLLIDER_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: H + O2 (+N2) <=> HO2 (+N2)
  type: falloff
  low-P-rate-constant: {A: 1.91e+20, b: -1.5568, Ea: 253.86}
  high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
  Troe: {A: 0.5, T3: 1.0, T1: 1.0e+10, T2: 1.0e+30}
- equation: H + O2 (+AR) <=> HO2 (+AR)
  type: falloff
  low-P-rate-constant: {A: 1.216e+19, b: -1.23, Ea: 0.0}
  high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""

# A PLOG reaction with two Arrhenius expressions per pressure, which add up,
# from C3MechLite
PLOG_SUM_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, C, N]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, CO, HCO, CH2O, C2H3, N2]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: C2H3 + O2 <=> CH2O + HCO
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 0.316 atm, A: 2.17e+36, b: -7.57, Ea: 1.249e+04}
  - {P: 0.316 atm, A: 5.34e+15, b: -1.29, Ea: 520.6}
  - {P: 1.0 atm, A: 3.03e+35, b: -7.32, Ea: 1.182e+04}
  - {P: 1.0 atm, A: 6.76e+15, b: -1.31, Ea: 645.7}
  - {P: 3.16 atm, A: 1.59e+36, b: -7.47, Ea: 1.246e+04}
  - {P: 3.16 atm, A: 1.05e+16, b: -1.36, Ea: 1066.0}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


# PLOG at the runtime pressure, and its Jacobian, which depends on every
# concentration through the pressure: summed expressions (from C3MechLite), a
# third body (an explicit collider, the only form Cantera takes for PLOG) and
# an irreversible reaction, with tables narrower than the random pressures
# (0.1 to 100 atm) and as wide; the rates are illustrative
PLOG_RUNTIME_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, C, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, CO, HCO, CH2O, C2H3, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: C2H3 + O2 <=> CH2O + HCO
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 0.316 atm, A: 2.17e+36, b: -7.57, Ea: 1.249e+04}
  - {P: 0.316 atm, A: 5.34e+15, b: -1.29, Ea: 520.6}
  - {P: 1.0 atm, A: 3.03e+35, b: -7.32, Ea: 1.182e+04}
  - {P: 1.0 atm, A: 6.76e+15, b: -1.31, Ea: 645.7}
  - {P: 3.16 atm, A: 1.59e+36, b: -7.47, Ea: 1.246e+04}
  - {P: 3.16 atm, A: 1.05e+16, b: -1.36, Ea: 1066.0}
- equation: H + O2 + AR <=> HO2 + AR
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 0.1 atm, A: 6.4e+20, b: -1.72, Ea: 524.8}
  - {P: 1.0 atm, A: 5.2e+19, b: -1.4, Ea: 300.0}
  - {P: 10.0 atm, A: 3.1e+18, b: -1.1, Ea: 0.0}
- equation: H2O2 => 2 OH
  type: pressure-dependent-Arrhenius
  rate-constants:
  - {P: 0.1 atm, A: 2.1e+23, b: -2.3, Ea: 4.89e+04}
  - {P: 1.0 atm, A: 3.4e+24, b: -2.5, Ea: 4.95e+04}
  - {P: 10.0 atm, A: 1.9e+24, b: -2.2, Ea: 5.01e+04}
  - {P: 100.0 atm, A: 6.5e+22, b: -1.6, Ea: 5.08e+04}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


# Falloff reactions of every order: the units of k_0 and k_inf depend on it,
# and the committed mechanisms only have orders 1 and 2. Orders 3
# (Troe and Lindemann) and 1.25 (Cantera takes fractional coefficients in a
# falloff), with orders 1 and 2 around them; the rates are illustrative.
FALLOFF_ORDERS_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: H + OH + O (+M) <=> HO2 + H (+M)
  type: falloff
  low-P-rate-constant: {A: 2.3e+24, b: -0.9, Ea: -1700.0}
  high-P-rate-constant: {A: 7.4e+19, b: -0.37, Ea: 0.0}
  Troe: {A: 0.7346, T3: 94.0, T1: 1756.0, T2: 5182.0}
  efficiencies: {H2: 2.0, H2O: 6.0, AR: 0.7}
- equation: 2 H + O2 (+M) <=> H2O2 + H (+M)
  type: falloff
  low-P-rate-constant: {A: 2.8e+24, b: -0.86, Ea: 0.0}
  high-P-rate-constant: {A: 4.65e+18, b: 0.44, Ea: 0.0}
- equation: H2 + 0.25 O2 (+M) => 0.5 H2O + 0.5 H2 (+M)
  type: falloff
  low-P-rate-constant: {A: 3.1e+15, b: -0.5, Ea: 1000.0}
  high-P-rate-constant: {A: 2.0e+12, b: 0.2, Ea: 500.0}
  Troe: {A: 0.5, T3: 100.0, T1: 2000.0}
- equation: 2 OH (+M) <=> H2O2 (+M)
  type: falloff
  low-P-rate-constant: {A: 2.3e+18, b: -0.9, Ea: -1700.0}
  high-P-rate-constant: {A: 7.4e+13, b: -0.37, Ea: 0.0}
  Troe: {A: 0.7346, T3: 94.0, T1: 1756.0, T2: 5182.0}
- equation: HO2 (+M) <=> H + O2 (+M)
  type: falloff
  low-P-rate-constant: {A: 1.0e+18, b: -1.0, Ea: 4.8e+04}
  high-P-rate-constant: {A: 2.0e+13, b: 0.4, Ea: 4.9e+04}
"""


# Chebyshev rates of every shape: 3 x 4 (a fit to GRI-Mech 3.0's falloff of
# CH3 + H (+M)), with a specific collider (termolecular), a single pressure
# column (irreversible, unimolecular) and a single temperature row
CHEBYSHEV_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, C, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, CH3, CH4, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: CH3 + H <=> CH4
  type: Chebyshev
  temperature-range: [290.0, 3000.0]
  pressure-range: [0.01 atm, 100.0 atm]
  data:
  - [16.3475, 1.01583, -0.202932, 0.0136628]
  - [-1.04485, 0.6984, 0.0326144, -0.052101]
  - [-0.810053, 0.188943, 0.11158, 9.0351e-04]
- equation: H + O2 + AR <=> HO2 + AR
  type: Chebyshev
  temperature-range: [300.0, 2500.0]
  pressure-range: [0.01 atm, 100.0 atm]
  data:
  - [15.5, -0.3]
  - [-0.5, 0.1]
  - [0.05, -0.01]
- equation: H2O2 => 2 OH
  type: Chebyshev
  temperature-range: [300.0, 2500.0]
  pressure-range: [0.1 atm, 10.0 atm]
  data:
  - [5.0]
  - [8.0]
- equation: HO2 + H <=> H2 + O2
  type: Chebyshev
  temperature-range: [300.0, 2500.0]
  pressure-range: [0.1 atm, 10.0 atm]
  data:
  - [13.4, 0.2, -0.05]
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


# LMR-R with Chebyshev rates, of M and of a collider, and a PLOG collider
LMRR_CHEBYSHEV_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: H + O2 (+M) <=> HO2 (+M)
  type: linear-Burke
  colliders:
  - name: M
    type: Chebyshev
    temperature-range: [300.0, 2500.0]
    pressure-range: [0.01 atm, 100.0 atm]
    data:
    - [12.0, 0.6, -0.05]
    - [-0.4, 0.1, 0.02]
    - [0.05, -0.02, 0.01]
  - name: AR
    efficiency: {A: 0.5, b: 0.1, Ea: 200.0}
    type: Chebyshev
    temperature-range: [300.0, 2500.0]
    pressure-range: [0.01 atm, 100.0 atm]
    data:
    - [11.8, 0.7]
    - [-0.3, 0.12]
  - name: H2O
    efficiency: {A: 12.0, b: 0.0, Ea: 0.0}
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.01 atm, A: 5.0e+15, b: -1.9, Ea: 100.0}
    - {P: 100.0 atm, A: 4.0e+18, b: -1.85, Ea: 700.0}
  - name: N2
    efficiency: {A: 1.5, b: 0.0, Ea: 0.0}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


# LMR-R (Cantera's linear-Burke): efficiencies that depend on T, colliders
# given by their efficiency alone, and ones with their own PLOG rate (H2O, N2),
# reversible and irreversible; the rates are illustrative.
LMRR_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, N, Ar]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, N2, AR]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: H + O2 (+M) <=> HO2 (+M)
  type: linear-Burke
  colliders:
  - name: M
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.01316 atm, A: 9.39968e+14, b: -2.14348, Ea: 77.273}
    - {P: 1.0 atm, A: 7.72584e+16, b: -2.15195, Ea: 213.473}
    - {P: 100.0 atm, A: 3.82218e+18, b: -2.07057, Ea: 665.984}
  - name: H2
    efficiency: {A: 31371.7, b: -1.25419, Ea: 1129.24}
  - name: O2
    efficiency: {A: 1.3, b: 0.0, Ea: 0.0}
  - name: H2O
    efficiency: {A: 36.9146, b: -0.0712902, Ea: 31.9087}
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.01 atm, A: 5.0e+15, b: -1.9, Ea: 100.0}
    - {P: 1.0 atm, A: 2.0e+17, b: -1.95, Ea: 250.0}
    - {P: 100.0 atm, A: 4.0e+18, b: -1.85, Ea: 700.0}
  - name: N2
    efficiency: {A: 124.932, b: -0.593263, Ea: 540.921}
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.1 atm, A: 2.0e+16, b: -2.0, Ea: 150.0}
    - {P: 10.0 atm, A: 9.0e+17, b: -2.1, Ea: 400.0}
- equation: H2O2 (+M) => 2 OH (+M)
  type: linear-Burke
  colliders:
  - name: M
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.1 atm, A: 2.1e+23, b: -2.3, Ea: 4.89e+04}
    - {P: 1.0 atm, A: 3.4e+24, b: -2.5, Ea: 4.95e+04}
    - {P: 10.0 atm, A: 1.9e+24, b: -2.2, Ea: 5.01e+04}
  - name: H2O
    efficiency: {A: 6.0, b: 0.2, Ea: -150.0}
  - name: AR
    efficiency: {A: 0.6, b: 0.0, Ea: 0.0}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


# LMR-R with Troe falloffs, in the form of C3MechV4 (LOWMX/LOWSP, as its
# compiler writes them for Cantera): M and colliders (N2, HE, NH3) with their
# own Troe rate, of efficiency the ratio of their low-pressure rate to M's,
# with T3 or T1 negligible, and efficiency-only colliders, one of them 0 (AR).
# And eig0 efficiencies, relative to M's, with M as PLOG and a Troe collider.
LMRR_TROE_YAML = """
units: {length: cm, quantity: mol, activation-energy: cal/mol}
phases:
- name: gas
  thermo: ideal-gas
  elements: [O, H, N, Ar, He]
  species:
  - gri30.yaml/species: [H2, H, O, O2, OH, H2O, HO2, H2O2, N2, AR]
  - example_data/ammonia-CO-H2-Alzueta-2023.yaml/species: [HE, NH3]
  kinetics: gas
  transport: mixture-averaged
  reactions: all
reactions:
- equation: H + O2 (+M) <=> HO2 (+M)
  type: linear-Burke
  colliders:
  - name: M
    type: falloff
    low-P-rate-constant: {A: 4.0662e+19, b: -1.4, Ea: -180.537}
    high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
    Troe: {A: 0.5, T3: 1.0, T1: 1.0e+10, T2: 1.0e+30}
  - name: N2
    efficiency: {A: 4.69726, b: -0.1568, Ea: 434.397}
    type: falloff
    low-P-rate-constant: {A: 1.91e+20, b: -1.5568, Ea: 253.86}
    high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
    Troe: {A: 0.5, T3: 1.0, T1: 1.0e+10, T2: 1.0e+30}
  - name: HE
    efficiency: {A: 0.373813, b: 0.17, Ea: 180.537}
    type: falloff
    low-P-rate-constant: {A: 1.52e+19, b: -1.23, Ea: 0.0}
    high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
    Troe: {A: 0.67, T3: 1.0e-30, T1: 1.0e+30, T2: 1.0e+30}
  - name: NH3
    efficiency: {A: 32390.0, b: -0.94666, Ea: 1339.18}
    type: falloff
    low-P-rate-constant: {A: 1.31705e+24, b: -2.34666, Ea: 1158.64}
    high-P-rate-constant: {A: 4.66e+12, b: 0.44, Ea: 0.0}
    Troe: {A: 0.5, T3: 1.0, T1: 1.0e+10}
  - name: AR
    efficiency: {A: 0.0, b: 0.0, Ea: 0.0}
  - name: H2O
    efficiency: {A: 17.6, b: 0.0, Ea: 0.0}
  - name: H2
    efficiency: {A: 2.0, b: 0.0, Ea: 0.0}
- equation: H2O2 (+M) <=> 2 OH (+M)
  type: linear-Burke
  colliders:
  - name: M
    eig0: {A: 2.0, b: 0.1, Ea: 50.0}
    type: pressure-dependent-Arrhenius
    rate-constants:
    - {P: 0.1 atm, A: 2.1e+23, b: -2.3, Ea: 4.89e+04}
    - {P: 1.0 atm, A: 3.4e+24, b: -2.5, Ea: 4.95e+04}
    - {P: 10.0 atm, A: 1.9e+24, b: -2.2, Ea: 5.01e+04}
  - name: H2O
    eig0: {A: 13.0, b: 0.25, Ea: -120.0}
    type: falloff
    low-P-rate-constant: {A: 2.5e+24, b: -2.3, Ea: 4.875e+04}
    high-P-rate-constant: {A: 2.0e+12, b: 0.9, Ea: 4.875e+04}
    Troe: {A: 0.42, T3: 1.0e-30, T1: 1.0e+30}
  - name: N2
    eig0: {A: 3.0, b: 0.0, Ea: 0.0}
- equation: H2 + O <=> H + OH
  rate-constant: {A: 3.87e+04, b: 2.7, Ea: 6260.0}
"""


@dataclasses.dataclass
class Case:
    """A mechanism to compare, and what it covers."""

    covers: str
    # In Mechanisms/, or the mechanism itself
    source: str
    # The PLOG pressure, for CEPTR to evaluate PLOG at that pressure only,
    # rather than at the runtime pressure
    plog: float | None = None
    # Which reactions have a known discrepancy, each checked by a case of its
    # own: their rates of progress are left out of the comparison, and their
    # contribution out of the production rates
    known: tuple = ()
    # Discrepancies CEPTR still has in whole quantities: {quantity: (the
    # error they are known to give, reason)}. The test fails if one goes away.
    known_quantities: dict = dataclasses.field(default_factory=dict)
    # A known discrepancy: (reason, the error CEPTR fails with). Without the
    # error, CEPTR converts the mechanism but the forward rates of its known
    # reactions must still differ.
    xfail: tuple | None = None
    # Also compare the analytical Jacobian with differences of the production
    # rates: it is compiled optimized, so only for small mechanisms
    jacobian: bool = False

    def __post_init__(self):
        """Refuse an xfail that nothing could show is still there."""
        if self.xfail and not self.xfail[1] and not self.known:
            raise ValueError("an xfail needs the error or the known reactions")


# Together they cover the reaction types CEPTR supports: elementary,
# three-body (with efficiencies and with a specific collider), falloff (Troe,
# Lindemann, SRI, of orders 1 to 3 and fractional), PLOG (with and without a
# third body, at the runtime pressure, and at a fixed pressure at and between
# the tabulated ones), reversible and
# irreversible reactions (ck2yaml writes explicit reverse parameters as pairs
# of irreversible reactions), duplicates, negative pre-exponential factors,
# non-unity and non-reactant orders and fractional stoichiometric
# coefficients, Chebyshev (at the runtime pressure and at a fixed one), LMR-R
# (linear-Burke, with PLOG, Troe and Chebyshev rates). CEPTR has no
# chemically-activated reactions.
# QSS mechanisms are left out: QSS is an approximation, which Cantera does
# not make.
CASES = {
    "grimech30": Case(
        "elementary, three-body, specific three-body collider, Troe,"
        " Lindemann, irreversible, duplicates",
        "grimech30/mechanism.yaml",
    ),
    "C3MechLite": Case(
        "PLOG at the runtime pressure, three-body PLOG, negative A,"
        " duplicates, Troe, Lindemann",
        "C3MechLite/mechanism.yaml",
    ),
    "POLIMI2020": Case(
        "PLOG at the runtime pressure, Troe, Lindemann",
        "POLIMI2020/mechanism.yaml",
    ),
    "POLIMI2020-2atm": Case(
        "PLOG at a fixed pressure between tabulated pressures",
        "POLIMI2020/mechanism.yaml",
        plog=2.0 * ct.one_atm,
    ),
    "posf10325": Case(
        "fractional stoichiometric coefficients",
        "posf10325/mechanism.yaml",
    ),
    "chem-CH4-2step": Case(
        "non-unity and non-reactant orders", "chem-CH4-2step/mechanism.yaml"
    ),
    "JL4": Case("orders, reversible global reactions", "JL4/mechanism.yaml"),
    "falloff-collider": Case(
        "falloff with a specific collider (Troe, Lindemann)",
        COLLIDER_YAML,
    ),
    "plog-sum": Case(
        "PLOG at a fixed, tabulated pressure, with several expressions per pressure",
        PLOG_SUM_YAML,
        plog=ct.one_atm,
    ),
    "plog-runtime": Case(
        "PLOG at the runtime pressure (summed expressions, third body,"
        " irreversible) and its Jacobian",
        PLOG_RUNTIME_YAML,
        jacobian=True,
    ),
    "LMR-R": Case(
        "LMR-R (linear-Burke) rates, efficiency-only colliders",
        "Alzueta2023_LMRR/mechanism.yaml",
    ),
    "lmrr-colliders": Case(
        "LMR-R with T-dependent efficiencies and colliders with their own"
        " PLOG, irreversible, and its Jacobian",
        LMRR_YAML,
        jacobian=True,
    ),
    "lmrr-troe": Case(
        "LMR-R with Troe falloffs (C3MechV4's form), eig0 efficiencies, and"
        " its Jacobian",
        LMRR_TROE_YAML,
        jacobian=True,
    ),
    "chebyshev": Case(
        "Chebyshev at the runtime pressure (with a specific collider,"
        " irreversible, single row and column) and its Jacobian",
        CHEBYSHEV_YAML,
        jacobian=True,
    ),
    "chebyshev-2atm": Case(
        "Chebyshev at a fixed pressure, and its Jacobian",
        CHEBYSHEV_YAML,
        plog=2.0 * ct.one_atm,
        jacobian=True,
    ),
    "lmrr-chebyshev": Case(
        "LMR-R with Chebyshev rates of M and a collider, and its Jacobian",
        LMRR_CHEBYSHEV_YAML,
        jacobian=True,
    ),
    "falloff-orders": Case(
        "falloff of orders 1, 1.25, 2 and 3, and its Jacobian",
        FALLOFF_ORDERS_YAML,
        jacobian=True,
    ),
    "SRI": Case(
        "SRI falloff (3 and 5 parameters), Troe, Lindemann, third bodies",
        SRI_YAML,
        xfail=(
            "SRI falloff is not supported yet: CEPTR stops on it",
            "SRI falloff reactions are not supported",
        ),
    ),
}

N_RANDOM = 12
N_EQUILIBRIUM = 8
SEED = 20261124

# Maximum relative error per quantity, set from the errors measured over
# 210 states per mechanism, with a margin. Thermodynamics and kinetics are
# evaluated from the same data in both codes, so their errors are round-off:
# up to 1e-14 for the thermodynamics, 3e-13 for the forward rates, and 1.2e-12
# for the reverse rates, through exp(-g/RT) with g/RT of a few hundred (N2 + M
# <=> 2 N + M at 320 K).
#
# Transport against Cantera's mixture-averaged model, whose quartic fits are
# its most accurate: the same kinetic theory (Monchick-Mason collision
# integrals), with CEPTR's cubic fits in ln(T) (through Chebyshev nodes):
# up to 6.1e-3 for the viscosities, 2.3e-2 for the conductivities (CH4), 6.2e-3
# for the binary and 5.9e-3 for the mixture-averaged diffusion coefficients.
# Two known differences have their own quantities: the conductivities of atoms
# (_atoms), whose electronic heat capacity Cantera counts as internal energy
# and CEPTR does not, up to 4.4e-2 near 300 K; and the values beyond the
# collision integral tables (_beyond_tables, reduced temperature above 100:
# helium above 1000 K), which the two codes extrapolate differently, up to
# 2.1e-2.
#
# CEPTR's own transport agrees to round-off: the generated fits with those CEPTR
# computes and prints (_printed), to 2.2e-16, and Simple transport's mixture
# values with its mixture rules applied to the generated species values
# (viscosity, thermal_conductivity, rho_mix_diff_coeffs_rule), to 1.1e-14.
#
# The analytical Jacobian against central differences of the production
# rates (relative steps of 1e-6), beyond the differences' round-off: up to
# 3.2e-10 of each column's largest entry. The tolerance leaves room for their
# truncation, (Ea/RT)^3 * 1e-12 / 6 in the temperature column.
TOLERANCES = dict.fromkeys(
    (
        "cp_R",
        "h_RT",
        "s_R",
        "g_RT",
        "cp_mass_k",
        "cv_mass_k",
        "h_mass_k",
        "u_mass_k",
        "s_mass_k",
        "density",
        "mean_molecular_weight",
        "cp_mass",
        "cv_mass",
        "enthalpy_mass",
        "int_energy_mass",
        "entropy_mass",
        "forward_rates_of_progress",
    ),
    1e-12,
) | {
    "reverse_rates_of_progress": 5e-12,
    "net_production_rates": 5e-12,
    "species_viscosities": 8e-3,
    "species_conductivities": 3e-2,
    "binary_diff_coeffs_1atm": 8e-3,
    "rho_mix_diff_coeffs": 8e-3,
    "species_conductivities_atoms": 5e-2,
    "species_viscosities_beyond_tables": 3e-2,
    "species_conductivities_beyond_tables": 3e-2,
    "binary_diff_coeffs_1atm_beyond_tables": 3e-2,
    "species_viscosities_printed": 1e-14,
    "species_conductivities_printed": 1e-14,
    "binary_diff_coeffs_1atm_printed": 1e-14,
    "viscosity": 1e-13,
    "thermal_conductivity": 1e-13,
    "rho_mix_diff_coeffs_rule": 1e-13,
    "jacobian": 1e-7,
    "jacobian_consp": 1e-12,
}

# The evaluator's output that a quantity is compared with, when it is not the
# quantity's name
RESULT = {
    "species_viscosities_printed": "species_viscosities",
    "species_conductivities_printed": "species_conductivities",
    "binary_diff_coeffs_1atm_printed": "binary_diff_coeffs_1atm",
    "rho_mix_diff_coeffs_rule": "rho_mix_diff_coeffs",
}

# Collision integrals are tabulated up to this reduced temperature
MAX_TABULATED_TSTAR = 100.0

# Simple transport (Source/PhysicsConstants.H, TransportParams.H)
PATM = 1.01325e6
RU = 8.31446261815324e7
TRACE_EPSILON = 1e-15

# The mole fraction above which a species' column of the Jacobian is compared
# with differences of the production rates
JACOBIAN_MIN_X = 1e-3

# The evaluator's central differences: the step, relative to the
# concentration or temperature, and a bound on their round-off, in units of
# eps * sum_r |nu_kr| (q_f + q_r) (1 + |ln k_r| / JACOBIAN_FD_ROUNDOFF) /
# step: the rates of progress that make up wdot_k, each in error by a few
# eps, and by |ln k| eps more through exp(ln k) (ln k of Cantera's units,
# within about 10 of the evaluator's)
JACOBIAN_FD_STEP = 1e-6
JACOBIAN_FD_ROUNDOFF = 10.0

# Rates more than this many times smaller than the largest at a state are not
# compared: they can underflow differently and do not matter
RATE_FLOOR = 1e-30


def sample_states(gas, rng, pressure):
    """Return random (T, P, X) states, a third of them at equilibrium.

    The temperatures stay in the range where every species' thermodynamic
    fit is valid. The pressure is fixed for the mechanisms whose PLOG CEPTR
    evaluates at one pressure.
    """
    t_min = max(300.0, max(s.thermo.min_temp for s in gas.species()))
    t_max = min(3000.0, min(s.thermo.max_temp for s in gas.species()))
    states = []
    for n in range(N_RANDOM + N_EQUILIBRIUM):
        temp = rng.uniform(t_min, t_max)
        pres = pressure or ct.one_atm * 10.0 ** rng.uniform(-1.0, 2.0)
        # Every species present, over eight orders of magnitude
        x = 10.0 ** rng.uniform(-8.0, 0.0, gas.n_species)
        gas.TPX = temp, pres, x
        if n >= N_RANDOM:
            gas.equilibrate("TP")
        # Not gas.P: equilibrate changes it in the last digits, which moves
        # PLOG off the pressure CEPTR evaluates it at
        states.append((temp, pres, gas.X))
    return states


def cantera_values(gas, temp, pres, x):
    """Return Cantera's values of the evaluator's quantities, in CGS."""
    gas.TPX = temp, pres, x
    rgas = ct.gas_constant / gas.molecular_weights  # J/kg/K
    cgs_energy = 1e4  # J/kg -> erg/g
    # Cantera's standard state is at the pressure of the gas, CEPTR's at the
    # reference pressure (1 atm)
    s_r = gas.standard_entropies_R + np.log(pres / gas.reference_pressure)
    ref = {
        "cp_R": gas.standard_cp_R,
        "h_RT": gas.standard_enthalpies_RT,
        "s_R": s_r,
        "g_RT": gas.standard_enthalpies_RT - s_r,
        "cp_mass_k": gas.standard_cp_R * rgas * cgs_energy,
        "cv_mass_k": (gas.standard_cp_R - 1.0) * rgas * cgs_energy,
        "h_mass_k": gas.standard_enthalpies_RT * rgas * temp * cgs_energy,
        "u_mass_k": (gas.standard_enthalpies_RT - 1.0) * rgas * temp * cgs_energy,
        "s_mass_k": s_r * rgas * cgs_energy,
        "density": gas.density * 1e-3,
        "mean_molecular_weight": gas.mean_molecular_weight,
        "cp_mass": gas.cp_mass * cgs_energy,
        "cv_mass": gas.cv_mass * cgs_energy,
        "enthalpy_mass": gas.enthalpy_mass * cgs_energy,
        "int_energy_mass": gas.int_energy_mass * cgs_energy,
        "entropy_mass": gas.entropy_mass * cgs_energy,
    }
    # Error scales: the enthalpies are compared relative to R T (they cross
    # zero), the net production rates relative to the gross rates
    scale = {
        "h_RT": np.maximum(np.abs(ref["h_RT"]), 1.0),
        "g_RT": np.maximum(np.abs(ref["g_RT"]), 1.0),
        "h_mass_k": np.maximum(np.abs(ref["h_mass_k"]), rgas * temp * cgs_energy),
        "u_mass_k": np.maximum(np.abs(ref["u_mass_k"]), rgas * temp * cgs_energy),
        "enthalpy_mass": max(abs(ref["enthalpy_mass"]), ref["cp_mass"] * temp),
        "int_energy_mass": max(abs(ref["int_energy_mass"]), ref["cv_mass"] * temp),
    }
    if gas.n_reactions > 0:
        kmol_m3 = 1e-3  # kmol/m^3/s -> mol/cm^3/s
        for name in ("forward_rates_of_progress", "reverse_rates_of_progress"):
            ref[name] = getattr(gas, name) * kmol_m3
            scale[name] = np.maximum(
                np.abs(ref[name]), RATE_FLOOR * np.abs(ref[name]).max()
            )
        ref["net_production_rates"] = gas.net_production_rates * kmol_m3
        gross = (gas.creation_rates + gas.destruction_rates) * kmol_m3
        scale["net_production_rates"] = np.maximum(gross, RATE_FLOOR * gross.max())

    # Transport, Cantera's mixture-averaged model. The pure species
    # conductivities are those of the pure gases.
    ref["species_viscosities"] = gas.species_viscosities * 10.0  # Pa s -> g/cm/s
    ref["binary_diff_coeffs_1atm"] = (
        gas.binary_diff_coeffs * pres / ct.one_atm * 1e4  # m^2/s -> cm^2/s
    ).ravel()
    ref["rho_mix_diff_coeffs"] = (
        gas.mix_diff_coeffs
        * gas.density
        * gas.molecular_weights
        / gas.mean_molecular_weight
        * 10.0  # kg/m/s -> g/cm/s
    )
    lam_k = np.empty(gas.n_species)
    for k in range(gas.n_species):
        gas.TPX = temp, pres, {gas.species_name(k): 1.0}
        lam_k[k] = gas.thermal_conductivity * 1e5  # W/m/K -> erg/cm/s/K
    ref["species_conductivities"] = lam_k
    return ref, scale


@dataclasses.dataclass
class CeptrTransport:
    """CEPTR's transport data of a mechanism, in Cantera's species order."""

    # The fits as CEPTR prints them, lowest power first: (n, 4) and (n, n, 4)
    cofeta: np.ndarray
    coflam: np.ndarray
    cofd: np.ndarray
    weights: np.ndarray
    # Lennard-Jones well depths over k_B (K), of the species and the pairs
    eps: np.ndarray
    eps_pairs: np.ndarray
    atoms: np.ndarray


# redirect_stdout replaces sys.stdout for every thread, so the mechanisms
# evaluated in parallel take turns at it
STDOUT_LOCK = threading.Lock()


def ceptr_transport(yaml, plog):
    """Return CEPTR's transport data of a mechanism, as the converter computes it."""
    mechanism = ct.Solution(yaml)
    with STDOUT_LOCK, contextlib.redirect_stdout(io.StringIO()):
        conv = cconv.Converter(mechanism, None, "homogeneous", plog_pressure=plog)
    info = conv.species_info
    params = ctr.analyze_transport(conv.mechanism, info)
    cofeta, coflam = ctr.species_fits(conv.mechanism, info, params)
    cofd = ctr.diffusion_fits(info, params)

    def printed(fit):
        return [float(f"{c:.8E}") for c in fit[::-1]]

    # CEPTR's species, in Cantera's order
    specs = sorted(info.nonqssa_species, key=lambda s: s.mech_idx)
    idx = [s.idx for s in specs]
    n = len(specs)
    pairs = np.empty((n, n, 4))
    eps_pairs = np.empty((n, n))
    for a, sa in enumerate(specs):
        for b, sb in enumerate(specs):
            i, j = max(sa.idx, sb.idx), min(sa.idx, sb.idx)
            pairs[a, b] = printed(cofd[i][j])
            eps_pairs[a, b] = ctr.pair_well_depth(sa, sb, params)
    return CeptrTransport(
        cofeta=np.array([printed(cofeta[i]) for i in idx]),
        coflam=np.array([printed(coflam[i]) for i in idx]),
        cofd=pairs,
        weights=np.array([s.weight for s in specs]),
        eps=np.array([params[s][1] for s in specs]),
        eps_pairs=eps_pairs,
        atoms=np.array([params[s][0] == 0 for s in specs]),
    )


def ceptr_values(tr, result, temp, x):
    """Return CEPTR's own values of the transport quantities, in CGS.

    The generated fits evaluated in Python, and Simple transport's mixture
    rules applied to the generated species values.
    """
    logt = np.log(temp)

    def fit(cof):
        return np.exp(
            cof[..., 0]
            + logt * (cof[..., 1] + logt * (cof[..., 2] + logt * cof[..., 3]))
        )

    ref = {
        "species_viscosities_printed": fit(tr.cofeta),
        "species_conductivities_printed": fit(tr.coflam),
        "binary_diff_coeffs_1atm_printed": fit(tr.cofd).ravel(),
    }
    # Simple transport: mass fractions moved towards their mean by the trace
    # epsilon, so that no species is absent
    n = x.size
    y = x * tr.weights / np.dot(x, tr.weights)
    y = y + TRACE_EPSILON * (y.sum() / n - y)
    x = y / tr.weights / np.sum(y / tr.weights)
    mu_k = result["species_viscosities"]
    lam_k = result["species_conductivities"]
    dbin = result["binary_diff_coeffs_1atm"].reshape(n, n)
    ref["viscosity"] = np.sum(x * mu_k**6) ** (1.0 / 6.0)
    ref["thermal_conductivity"] = np.sum(x * lam_k**0.25) ** 4
    others = ~np.eye(n, dtype=bool)
    ref["rho_mix_diff_coeffs_rule"] = (
        tr.weights
        * np.array([y[others[i]].sum() for i in range(n)])
        / np.array([np.sum(x[others[i]] / dbin[i, others[i]]) for i in range(n)])
        * PATM
        / (RU * temp)
    )
    return ref


def known_differences(tr, quantity, temp):
    """Return the parts of a quantity with a known difference from Cantera.

    {suffix: mask}, the masks over the quantity's values, which are compared
    as quantity + suffix instead.
    """
    beyond = {
        "species_viscosities": temp / tr.eps > MAX_TABULATED_TSTAR,
        "species_conductivities": temp / tr.eps > MAX_TABULATED_TSTAR,
        "binary_diff_coeffs_1atm": (temp / tr.eps_pairs > MAX_TABULATED_TSTAR).ravel(),
    }.get(quantity)
    parts = {}
    if beyond is not None:
        parts["_beyond_tables"] = beyond
    if quantity == "species_conductivities":
        parts["_atoms"] = tr.atoms & ~beyond
    return parts


def parse_output(text):
    """Return the evaluator's results, a dict of arrays per state."""
    states = []
    for line in text.splitlines():
        name, *values = line.split()
        if name == "state":
            states.append({})
        else:
            states[-1][name] = np.array([float(v) for v in values])
    return states


def run(cmd, **kwargs):
    """Run a command, with its output in the error if it fails."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(map(str, cmd))} failed:\n{proc.stdout}\n{proc.stderr}"
        )
    return proc.stdout


def relative(diff, denom):
    """Return the relative errors diff / denom, 0 where diff is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(diff == 0.0, 0.0, diff / denom)


def evaluate(name, case, workdir):
    """Convert, build and evaluate a mechanism, and compare it with Cantera.

    Returns the largest relative error of each quantity over the states (an
    Error), and that of the forward rates of the known reactions.
    """
    mechdir = workdir / name
    mechdir.mkdir()
    yaml = mechdir / "mechanism.yaml"
    if "\n" in case.source:
        yaml.write_text(case.source)
    else:
        shutil.copy(REPO / "Mechanisms" / case.source, yaml)
    # CEPTR copies it into the folder of a PLOG pressure
    (mechdir / "Make.package").touch()
    cmd = [sys.executable, "-m", "ceptr", "-f", yaml]
    if case.plog:
        cmd += ["-p", str(case.plog)]
    run(cmd)
    if case.plog:
        (mechdir,) = [d for d in mechdir.iterdir() if d.name.endswith("atm")]
    run(
        [
            "make",
            "-j2",
            "-C",
            EVALUATOR,
            f"MECH_DIR={mechdir}",
            f"PYTHON={sys.executable}",
            f"JACOBIAN={'TRUE' if case.jacobian else 'FALSE'}",
        ]
    )

    gas = ct.Solution(yaml, transport_model="mixture-averaged")
    tr = ceptr_transport(yaml, case.plog)
    rng = np.random.default_rng([SEED, sum(name.encode())])
    states = sample_states(gas, rng, case.plog)
    states_file = mechdir / "states.txt"
    with open(states_file, "w") as f:
        f.write(f"{gas.n_species} {' '.join(gas.species_names)}\n")
        for temp, pres, x in states:
            values = [temp, pres * 10.0, *x]  # Pa -> dyn/cm^2
            f.write(" ".join(f"{v:.17g}" for v in values) + "\n")
    results = parse_output(run([mechdir / "evaluate.ex", states_file]))
    assert len(results) == len(states)

    known = np.array(
        [any(k(r) for k in case.known) for r in gas.reactions()], dtype=bool
    )
    nu = gas.product_stoich_coeffs - gas.reactant_stoich_coeffs
    fwd, rev = "forward_rates_of_progress", "reverse_rates_of_progress"
    errors, known_errors = {}, {}

    def record(errors, quantity, err, n, temp, pres):
        # A NaN would never compare as the largest: count it as infinite
        err = np.where(np.isfinite(err), err, np.inf)
        i = int(np.argmax(err))
        if quantity not in errors or err[i] > errors[quantity].error:
            errors[quantity] = Error(
                float(err[i]), n, temp, pres, where(gas, quantity, i, err.size)
            )

    def jacobian_error(result, n, temp, pres, x):
        # Each column relative to its largest entry, beyond the round-off of
        # the differences: an entry much smaller than the rates of its species
        # (such as one through the pressure of PLOG at the runtime pressure)
        # is resolved no better than that. The differences resolve the
        # columns of the species that are not dilute, at the random states:
        # those of the others are lost in the round-off of the rates. Both are
        # taken out of every state's results, compared or not.
        n1 = gas.n_species + 1
        jac = result.pop("jacobian").reshape(n1, gas.n_species)
        fd = result.pop("jacobian_fd").reshape(n1, gas.n_species)
        consp = result.pop("jacobian_consp").reshape(n1, gas.n_species)
        if n >= N_RANDOM:
            return
        # At constant pressure (consP = 1), the derivatives at a fixed mixture
        # concentration: the difference with those at constant volume is
        # d wdot/d mixture, the same in every concentration column, and 0 in
        # that of T. Relative to each species' largest entry.
        scale = np.maximum(np.abs(jac).max(axis=0), np.finfo(float).tiny)
        shift = np.vstack([consp[:-1] - consp[0], consp[-1:]])
        record(errors, "jacobian_consp", (np.abs(shift) / scale).ravel(), n, temp, pres)
        gas.TPX = temp, pres, x
        # In the evaluator's SI units: mol/m^3/s, mol/m^3
        lnk = np.abs(
            np.log(np.maximum(gas.forward_rate_constants, np.finfo(float).tiny))
        )
        rates = np.abs(nu) @ (
            (gas.forward_rates_of_progress + gas.reverse_rates_of_progress)
            * (1.0 + lnk / JACOBIAN_FD_ROUNDOFF)
        )
        steps = JACOBIAN_FD_STEP * np.append(1e3 * gas.concentrations, temp)
        roundoff = (
            JACOBIAN_FD_ROUNDOFF
            * np.finfo(float).eps
            * 1e3
            * rates[None, :]
            / steps[:, None]
        )
        resolved = np.append(x >= JACOBIAN_MIN_X, True)[:, None]
        col = np.abs(fd).max(axis=1, keepdims=True)
        diff = np.where(resolved, np.maximum(np.abs(jac - fd) - roundoff, 0.0), 0.0)
        record(errors, "jacobian", relative(diff, col).ravel(), n, temp, pres)

    for n, ((temp, pres, x), result) in enumerate(zip(states, results, strict=True)):
        if case.jacobian:
            jacobian_error(result, n, temp, pres, x)
        ref, scale = cantera_values(gas, temp, pres, x)
        ref |= ceptr_values(tr, result, temp, x)
        compared = {RESULT.get(q, q) for q in ref}
        assert compared == set(result), compared ^ set(result)
        if known.any():
            # The production rates without the known reactions, on both sides
            for values in (ref, result):
                q = values[fwd] - values[rev]
                values["net_production_rates"] = (
                    values["net_production_rates"] - nu[:, known] @ q[known]
                )
        for quantity, expected in ref.items():
            expected = np.atleast_1d(expected)
            denom = np.atleast_1d(scale.get(quantity, np.abs(expected)))
            diff = np.abs(result[RESULT.get(quantity, quantity)] - expected)
            err = relative(diff, denom)
            if quantity in (fwd, rev) and known.any():
                # The forward rates show whether the discrepancy is still
                # there (an irreversible known reaction has no reverse rate)
                if quantity == fwd:
                    record(
                        known_errors, quantity, np.where(known, err, 0.0), n, temp, pres
                    )
                err = np.where(known, 0.0, err)
            for suffix, mask in known_differences(tr, quantity, temp).items():
                if mask.any():
                    record(
                        errors,
                        quantity + suffix,
                        np.where(mask, err, 0.0),
                        n,
                        temp,
                        pres,
                    )
                err = np.where(mask, 0.0, err)
            record(errors, quantity, err, n, temp, pres)
    return errors, known_errors


@dataclasses.dataclass
class Error:
    """The largest error of a quantity, and where it is."""

    error: float
    state: int
    temp: float
    pres: float
    location: str

    def __str__(self):
        """Describe the error and where it is."""
        return (
            f"{self.error:9.2e}  state {self.state:2d} T={self.temp:4.0f} K"
            f" P={self.pres / ct.one_atm:<5.3g} atm  {self.location}"
        )


def where(gas, quantity, index, size):
    """Name the species, species pair or reaction of an error."""
    if "rates_of_progress" in quantity:
        return gas.reaction(index).equation
    if quantity in ("jacobian", "jacobian_consp"):
        j, k = divmod(index, gas.n_species)
        wrt = gas.species_name(j) if j < gas.n_species else "T"
        return f"d {gas.species_name(k)} / d {wrt}"
    if quantity.startswith("binary_diff_coeffs_1atm"):
        i, j = divmod(index, gas.n_species)
        return f"{gas.species_name(i)}-{gas.species_name(j)}"
    return gas.species_name(index) if size == gas.n_species else ""


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """Convert, build and evaluate all the mechanisms, a few at a time."""
    if shutil.which("make") is None:
        pytest.fail("make is needed to build the evaluator")
    if not (REPO / "Submodules" / "amrex" / "Src" / "Base" / "AMReX.H").exists():
        pytest.fail("The AMReX submodule is needed: git submodule update --init")
    workdir = tmp_path_factory.mktemp("cantera")
    jobs = int(os.environ.get("CEPTR_TEST_JOBS", max(1, (os.cpu_count() or 1) // 2)))
    if jobs < 1:
        pytest.fail(f"CEPTR_TEST_JOBS must be at least 1, not {jobs}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            name: pool.submit(evaluate, name, case, workdir)
            for name, case in CASES.items()
        }
    # A mechanism that fails fails only its own test
    return {
        name: future.exception() or future.result() for name, future in futures.items()
    }


@pytest.mark.parametrize("name", CASES)
def test_cantera(measured, name):
    """The generated mechanism agrees with Cantera, quantity by quantity."""
    case = CASES[name]
    reason, error = case.xfail or (None, None)
    if isinstance(measured[name], Exception):
        # Only the known failure: anything else is a failure of the test
        if error and error in str(measured[name]):
            pytest.xfail(reason)
        raise measured[name]
    assert not error, f"{name} is converted now: remove its xfail"
    errors, known_errors = measured[name]
    print(f"\n{name}: {case.covers}")
    failures, known, fixed = [], [], []
    for quantity, err in errors.items():
        tol = TOLERANCES[quantity]
        bound, why = case.known_quantities.get(quantity, (0.0, None))
        if err.error <= tol:
            status = ""
            if why:
                fixed.append(quantity)
        elif why and err.error <= bound:
            status = "known"
            known.append(why)
        else:
            status = "FAILED"
            failures.append(quantity)
        print(f"  {quantity:34s} {status:8s} (tol {tol:.0e}) {err}")
    # The known reactions of a case of their own must still differ
    for quantity, err in known_errors.items():
        tol = TOLERANCES[quantity]
        status = "left out"
        if reason:
            status = "known"
            if err.error <= tol:
                fixed.append(f"{quantity} of the known reactions")
            else:
                known.append(reason)
        print(f"  {quantity:34s} {status:8s} (tol {tol:.0e}) {err}")
    assert not failures, f"{name} differs from Cantera in {failures}"
    assert not fixed, f"{name} agrees now in {fixed}: update its known discrepancies"
    if known:
        pytest.xfail("; ".join(sorted(set(known))))
