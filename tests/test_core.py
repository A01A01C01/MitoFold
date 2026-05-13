"""
MitoFold core module tests.
Run with: python -m pytest tests/test_core.py -v
Or: python tests/test_core.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from biophysics import BiophysicalKernel
from ode_system import RetrogradeCaODESystem
from utils import (Ca_cyt_rest, Ca_matrix_rest, Ca_er_rest, Ca_ext,
                   V_mem_rest, Delta_Psi_m_rest, jc1_ratio, TIMESCALE_PRESETS)


def test_concentration_values():
    """Verify physiological resting concentrations."""
    assert Ca_cyt_rest == 100e-9, f"Ca_cyt_rest should be 100 nM, got {Ca_cyt_rest}"
    assert Ca_matrix_rest == 100e-9, f"Ca_matrix_rest should be 100 nM, got {Ca_matrix_rest}"
    assert Ca_er_rest == 500e-6, f"Ca_er_rest should be 500 uM, got {Ca_er_rest}"
    assert Ca_ext == 1.5e-3, f"Ca_ext should be 1.5 mM, got {Ca_ext}"
    print("  concentration_values: PASS")


def test_mcu_flux():
    """MCU flux should be zero or positive at rest."""
    k = BiophysicalKernel()
    j = k.j_MCU(Ca_cyt_rest, Ca_matrix_rest, Delta_Psi_m_rest)
    assert j >= 0, f"MCU flux at rest should be >= 0, got {j}"
    print("  mcu_flux: PASS")


def test_nclx_flux():
    """NCLX should show net efflux when Na_cyt > Na_matrix."""
    k = BiophysicalKernel()
    j = k.j_NCLX(Ca_matrix_rest, Ca_cyt_rest, 5e-3, 10e-3)
    assert j > 0, f"NCLX should have net efflux, got {j}"
    print("  nclx_flux: PASS")


def test_initial_state():
    """ODE system should build valid initial state."""
    k = BiophysicalKernel()
    ode = RetrogradeCaODESystem(kernel=k)
    y0 = ode.build_initial_state()
    assert len(y0) == 16, f"Expected 16 state vars, got {len(y0)}"
    assert y0[1] == Ca_cyt_rest  # Ca_cyt
    assert y0[2] == Ca_matrix_rest  # Ca_matrix
    assert y0[5] == Delta_Psi_m_rest  # Delta_Psi_m
    print("  initial_state: PASS")


def test_fast_integration():
    """60-second fast simulation should complete successfully."""
    k = BiophysicalKernel()
    ode = RetrogradeCaODESystem(kernel=k)
    sol = ode.solve(t_span=(0.0, 60.0), timescale='fast')
    assert sol.success, f"Integration failed: {sol.message}"
    traj = ode.extract_trajectories(sol)
    assert all(traj['Ca_cyt'] > 0), "Ca_cyt went negative"
    assert all(traj['V_mem'] > -0.5), "V_mem too negative"
    assert all(traj['Delta_Psi_m'] < 0), "Delta_Psi_m went positive"
    print(f"  fast_integration: PASS ({len(sol.t)} pts)")


def test_medium_integration():
    """600-second medium simulation with slow feedback."""
    k = BiophysicalKernel()
    ode = RetrogradeCaODESystem(kernel=k)
    sol = ode.solve(t_span=(0.0, 600.0), timescale='medium')
    assert sol.success, f"Integration failed: {sol.message}"
    traj = ode.extract_trajectories(sol)
    assert 'V_mito' in traj, "Slow feedback variables missing"
    assert 'MCU_expr_dyn' in traj, "MCU expression dynamics missing"
    assert traj['MCU_expr_dyn'][-1] >= traj['MCU_expr_dyn'][0] * 0.99  # Shouldn't decrease much
    print(f"  medium_integration: PASS ({len(sol.t)} pts, MCU={traj['MCU_expr_dyn'][-1]:.3f})")


def test_stimulus_response():
    """5 uM stimulus should produce detectable calcium spike."""
    k = BiophysicalKernel()
    ode = RetrogradeCaODESystem(kernel=k)
    pulse = lambda t: 5e-6 if 2 <= t <= 3 else 0
    sol = ode.solve(t_span=(0.0, 20.0), timescale='fast', stimulus=pulse)
    assert sol.success
    traj = ode.extract_trajectories(sol)
    peak = traj['Ca_cyt'].max()
    assert peak > 2e-6, f"Expected Ca_cyt peak > 2 uM, got {peak*1e9:.1f} nM"
    print(f"  stimulus_response: PASS (Ca_peak={peak*1e9:.1f} nM)")


def test_timescale_presets():
    """All 3 timescale presets should be valid."""
    for name in ('fast', 'medium', 'slow'):
        preset = TIMESCALE_PRESETS[name]
        assert preset['t_max'] > 0
        assert preset['max_step'] > 0
        assert preset['rtol'] > 0
    print("  timescale_presets: PASS")


if __name__ == '__main__':
    print("Running MitoFold core tests...")
    test_concentration_values()
    test_mcu_flux()
    test_nclx_flux()
    test_initial_state()
    test_fast_integration()
    test_medium_integration()
    test_stimulus_response()
    test_timescale_presets()
    print("\nAll tests passed!")
