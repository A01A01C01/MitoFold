"""
ode_system.py — Coupled ODE Integration for Retrograde Calcium Resonance Tuning

Implements the `RetrogradeCaODESystem` class which assembles the complete
12-state dynamical system and integrates it with scipy's stiff ODE solvers
(Radau / BDF).

State variables (authoritative indices — shared across ALL modules):
    0  V_mem          Plasma membrane potential [V]
    1  Ca_cyt         Cytosolic free Ca2+ [M]
    2  Ca_matrix      Matrix free Ca2+ [M]
    3  Ca_cleft       Sub-mitochondrial cleft Ca2+ [M]
    4  Ca_er          ER Ca2+ [M]
    5  Delta_Psi_m    Inner mitochondrial membrane potential [V]
    6  Ca_precip      Ca-phosphate precipitate [mol/L matrix]
    7  Ca_buf_cyt     Cytosolically bound Ca2+ [M]
    8  Ca_buf_matrix  Matrix bound Ca2+ [M]
    9  ATP            Local ATP [mM]
    10 Na_cyt         Cytosolic Na+ [M]
    11 K_cyt          Cytosolic K+ [M]
"""

import numpy as np
from scipy.integrate import solve_ivp

from utils import (
    # Physical
    F, R, T, RT, RT_F, z_Ca, z_Na, z_K, C_mem, C_mito,
    # Volumes & Surface areas
    V_CYTOSOL, V_MATRIX, V_CLEFT, VOL_RATIO_MITO_CYT, VOL_RATIO_CLEFT_CYT,
    SA_MITO_IM,
    V_MITO_BASE, V_MITO_MAX_SWELL, CA_SWELL_THRESHOLD, SWELL_K, MITO_SHRINK_TAU,
    MCU_EXPR_BASE, MCU_UPREG_MAX, MCU_UPREG_TAU, MCU_CA_THRESHOLD,
    NCLX_EXPR_BASE, NCLX_UPREG_MAX, NCLX_UPREG_TAU, NCLX_CA_THRESHOLD,
    PROTON_LEAK_BASE, LEAK_ACCUM_K, LEAK_RECOVERY_TAU,
    ATP_POOL_MAX, GLYCOLYTIC_RATE, ATP_TURN_OVER_TAU,
    # Concentrations
    Ca_cyt_rest, Ca_matrix_rest, Ca_ext, Ca_er_rest,
    Na_cyt_rest, Na_matrix_rest, K_cyt_rest,
    Na_ext, K_ext,
    # Potentials
    V_mem_rest, Delta_Psi_m_rest,
    # MCU
    P_MCU_DEFAULT, MCU_K_ACT, MCU_N_HILL, MCU_VMAX_BASE,
    # NCLX
    V_NCLX_MAX, K_NCLX_CA, K_NCLX_NA,
    # mHCX
    V_MHCX_MAX, K_MHCX_CA, K_MHCX_H,
    # Buffering
    B_CYT_TOT, K_D_CYT,
    B_MATRIX_TOT, K_D_MATRIX,
    # ATP
    ATP_SYNTH_MAX, K_ATP_CA, K_ATP_PSI, H_ATP_PSI,
    V_ATPASE_MAX, K_ATPASE_ATP, K_ATPASE_CA,
    # PM transporters
    V_PMCA_MAX, K_PMCA_CA,
    V_NCX_MAX, K_NCX_CA, K_NCX_NA,
    V_SERCA_MAX, K_SERCA_CA,
    V_SOCE_MAX, K_SOCE_ER,
    G_ER_LEAK, PI_TOT_MATRIX,
    # Gap junction
    Cx26_G_MAX, Cx43_G_MAX,
    Cx26_CA_HALF, Cx43_CA_HALF,
    Cx26_N_HILL, Cx43_N_HILL,
    # Timescale presets
    TIMESCALE_PRESETS,
    # Helpers
    nernst_potential, hill_activation, hill_inhibition,
    buffer_capacity, buffering_power, ca_phosphate_precipitate,
    get_default_params,
)

try:
    from biophysics import BiophysicalKernel
except ImportError:
    BiophysicalKernel = None


# ═══════════════════════════════════════════════════════════════════════════════
# STATE INDEX MAP — AUTHORITATIVE ACROSS ALL MODULES
# ═══════════════════════════════════════════════════════════════════════════════

IDX = {
    'V_mem': 0,
    'Ca_cyt': 1,
    'Ca_matrix': 2,
    'Ca_cleft': 3,
    'Ca_er': 4,
    'Delta_Psi_m': 5,
    'Ca_precip': 6,
    'Ca_buf_cyt': 7,
    'Ca_buf_matrix': 8,
    'ATP': 9,
    'Na_cyt': 10,
    'K_cyt': 11,
    # Slow feedback (indices 12-15)
    'V_mito': 12,
    'MCU_expr_dyn': 13,
    'NCLX_expr_dyn': 14,
    'leak_accum': 15,
}
N_STATE = 16

# NCLX stoichiometry (Na+:Ca2+ ratio)
NCLX_STOICHIOMETRY = 3  # 3 Na+ in : 1 Ca2+ out (electrogenic)


# ═══════════════════════════════════════════════════════════════════════════════
# RETROGRADE CA ODE SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

class RetrogradeCaODESystem:
    """
    Coupled ODE system for retrograde calcium resonance tuning.

    Parameters
    ----------
    kernel : BiophysicalKernel
        Instance providing all flux calculations.
    params : dict or None
        Override dictionary.  Merged with get_default_params().
    """

    def __init__(self, kernel=None, params=None):
        self.kernel = kernel
        self.params = get_default_params()
        if params is not None:
            self.params.update(params)
        # Pre-compute some useful composite constants
        self._f_over_rt = F / RT
        self._beta_mito = VOL_RATIO_MITO_CYT
        self._beta_cleft = VOL_RATIO_CLEFT_CYT

    # ── Initial State ──────────────────────────────────────────────────────

    def build_initial_state(self):
        """Return resting initial-condition vector y0 (length N_STATE)."""
        p = self.params
        y0 = np.zeros(N_STATE)

        y0[IDX['V_mem']] = p.get('V_mem', V_mem_rest)
        y0[IDX['Ca_cyt']] = Ca_cyt_rest
        y0[IDX['Ca_matrix']] = Ca_matrix_rest
        y0[IDX['Ca_cleft']] = Ca_cyt_rest
        y0[IDX['Ca_er']] = Ca_er_rest
        y0[IDX['Delta_Psi_m']] = p.get('Delta_Psi_m', Delta_Psi_m_rest)
        y0[IDX['Ca_precip']] = 0.0
        y0[IDX['Ca_buf_cyt']] = buffer_capacity(Ca_cyt_rest, B_CYT_TOT, K_D_CYT)
        y0[IDX['Ca_buf_matrix']] = buffer_capacity(Ca_matrix_rest, B_MATRIX_TOT, K_D_MATRIX)
        y0[IDX['ATP']] = 2.5
        y0[IDX['Na_cyt']] = Na_cyt_rest
        y0[IDX['K_cyt']] = K_cyt_rest
        # Slow feedback variables (at rest)
        y0[IDX['V_mito']] = p.get('V_mito_base', V_MITO_BASE)
        y0[IDX['MCU_expr_dyn']] = p.get('MCU_expr_base', MCU_EXPR_BASE)
        y0[IDX['NCLX_expr_dyn']] = p.get('NCLX_expr_base', NCLX_EXPR_BASE)
        y0[IDX['leak_accum']] = 0.0

        return y0

    # ── Right-Hand Side ────────────────────────────────────────────────────

    def rhs(self, t, y, stimulus=None):
        """
        Compute dy/dt for the complete 12-state dynamical system.

        Parameters
        ----------
        t : float
            Current time [s].
        y : ndarray, shape (N_STATE,)
            State vector.
        stimulus : callable or None
            Optional stimulus function ``stimulus(t) -> Ca_influx_rate [M/s]``.

        Returns
        -------
        dy : ndarray, shape (N_STATE,)
            Time derivatives.
        """
        kernel = self.kernel
        p = self.params
        dy = np.zeros(N_STATE)

        # ── Extract dynamic state variables ──
        Ca_cyt = max(float(y[IDX['Ca_cyt']]), 1e-12)
        Ca_matrix = max(float(y[IDX['Ca_matrix']]), 1e-12)
        Ca_cleft = max(float(y[IDX['Ca_cleft']]), 1e-12)
        Ca_er = max(float(y[IDX['Ca_er']]), 1e-12)
        Ca_precip = max(float(y[IDX['Ca_precip']]), 0.0)
        Ca_buf_cyt = y[IDX['Ca_buf_cyt']]
        Ca_buf_matrix = y[IDX['Ca_buf_matrix']]
        ATP = max(float(y[IDX['ATP']]), 1e-6)
        Na_cyt = max(float(y[IDX['Na_cyt']]), 1e-12)
        K_cyt = max(float(y[IDX['K_cyt']]), 1e-12)

        # ── Algebraic (fast) variables: instantaneously relaxed ──
        V_mem = V_mem_rest - 0.001 * np.log10(max(Ca_cyt / Ca_cyt_rest, 0.1))
        dpsi_target = p.get('Delta_Psi_m', Delta_Psi_m_rest)
        dpsi_mod = 0.010 * np.log10(max(Ca_matrix / Ca_matrix_rest, 0.1))
        Delta_Psi_m = dpsi_target + dpsi_mod
        # Store algebraic values back for trajectory extraction
        y[IDX['V_mem']] = V_mem
        y[IDX['Delta_Psi_m']] = Delta_Psi_m

        # ── Compute fluxes via kernel (or direct fallbacks) ──
        if kernel is not None:
            # Mitochondrial fluxes
            j_mcu = kernel.j_MCU(Ca_cyt, Ca_matrix, Delta_Psi_m,
                                 p.get('MCU_expr', 1.0))
            j_nclx = kernel.j_NCLX(Ca_matrix, Ca_cyt, Na_matrix_rest, Na_cyt)
            j_mhcx = kernel.j_mHCX(Ca_matrix, Ca_cyt)

            # PM and ER fluxes
            j_pmcx = kernel.j_pmcx(Ca_cyt, Ca_ext, V_mem)
            j_serca = kernel.j_serca(Ca_cyt)
            j_leak_er = kernel.j_leak_er(Ca_er)
            j_soce = kernel.j_soce(Ca_er, Ca_cyt)

            # ATP / V-ATPase
            v_atp = kernel.v_atpase_activity(Ca_cleft, Delta_Psi_m, ATP)
            atp_rate = kernel.atp_synthesis_rate(Delta_Psi_m, Ca_matrix, Ca_precip)

            # Ion currents for V_mem
            currents = kernel.compute_ion_currents(
                V_mem, Ca_cyt, Na_cyt, K_cyt, Ca_ext, Na_ext, K_ext)
            I_total = sum(currents.values())
        else:
            # Direct fallbacks (kernel not available)
            mcu_expr = p.get('MCU_expr', 1.0)
            hill_mcu = hill_activation(Ca_cyt, MCU_K_ACT, MCU_N_HILL)
            x = z_Ca * F * Delta_Psi_m / RT
            if abs(x) < 1e-6:
                j_mcu = P_MCU_DEFAULT * mcu_expr * z_Ca**2 * self._f_over_rt * (
                    Ca_cyt - Ca_matrix) * hill_mcu
            else:
                j_mcu = (P_MCU_DEFAULT * mcu_expr * z_Ca**2 * self._f_over_rt
                         * Delta_Psi_m * (Ca_cyt - Ca_matrix * np.exp(-x))
                         / (1.0 - np.exp(-x))) * hill_mcu

            j_nclx = V_NCLX_MAX * p.get('NCLX_expr', 1.0) * (
                Na_cyt**3 * Ca_matrix / (K_NCLX_NA**3 * K_NCLX_CA)
                - Na_matrix_rest**3 * Ca_cyt / (K_NCLX_NA**3 * K_NCLX_CA))
            den_nclx = ((1 + Na_cyt**3 / K_NCLX_NA**3 + Na_matrix_rest**3 / K_NCLX_NA**3)
                        * (1 + Ca_cyt / K_NCLX_CA + Ca_matrix / K_NCLX_CA))
            j_nclx /= max(den_nclx, 1.0)

            j_mhcx = V_MHCX_MAX * p.get('mHCX_expr', 1.0) * (
                Ca_matrix * (1e-7)**2 / (K_MHCX_CA * K_MHCX_H**2)
                - Ca_cyt * (10**(-7.8))**2 / (K_MHCX_CA * K_MHCX_H**2))

            j_pmcx = V_PMCA_MAX * hill_activation(Ca_cyt, K_PMCA_CA, 1.0)
            j_serca = V_SERCA_MAX * hill_activation(Ca_cyt, K_SERCA_CA, 1.5)
            j_leak_er = G_ER_LEAK * (Ca_er - Ca_cyt_rest)
            j_soce = V_SOCE_MAX * hill_inhibition(Ca_er, K_SOCE_ER, 1.0)

            v_atp = V_ATPASE_MAX * (ATP / (K_ATPASE_ATP + ATP)) * \
                    hill_inhibition(Ca_cleft, K_ATPASE_CA, 2.0)
            atp_rate = ATP_SYNTH_MAX * hill_activation(
                abs(Delta_Psi_m), K_ATP_PSI, H_ATP_PSI) * \
                hill_inhibition(Ca_matrix, K_ATP_CA, 2.0)

            # Simplified ion currents
            e_ca = nernst_potential(z_Ca, Ca_cyt, Ca_ext)
            e_na = nernst_potential(z_Na, Na_cyt, Na_ext)
            e_k = nernst_potential(z_K, K_cyt, K_ext)
            i_ca = 1e-12 * (V_mem - e_ca)
            i_na = 5e-12 * (V_mem - e_na)
            i_k = 10e-12 * (V_mem - e_k)
            I_total = i_ca + i_na + i_k + j_pmcx * 1e-6

            currents = {'I_Ca': i_ca, 'I_Na': i_na, 'I_K': i_k, 'I_PMCA': j_pmcx * 1e-6}

        # ── Rapid equilibrium buffering powers ──
        beta_cyt = buffering_power(Ca_cyt, B_CYT_TOT, K_D_CYT)
        beta_matrix = buffering_power(Ca_matrix, B_MATRIX_TOT, K_D_MATRIX)

        # ── Algebraic (fast) variables: instantaneously relaxed ──
        # V_mem tracks resting value tightly
        V_mem_alg = V_mem_rest - 0.001 * np.log10(max(Ca_cyt / Ca_cyt_rest, 0.1))
        # Delta_Psim from params with slow Ca-dependent modulation
        dpsi_target = p.get('Delta_Psi_m', Delta_Psi_m_rest)
        dpsi_mod = 0.010 * np.log10(max(Ca_matrix / Ca_matrix_rest, 0.1))
        Delta_Psi_m_alg = dpsi_target + dpsi_mod

        # ── Assemble derivatives ──

        # 0: V_mem (algebraic — set derivative = 0 for tracking)
        dy[IDX['V_mem']] = 0.0

        # 1: dCa_cyt/dt (slowed by cytosolic buffering)
        net_mito_flux = -(j_mcu - j_nclx - j_mhcx) * self._beta_mito
        pm_extrusion = -j_pmcx
        er_exchange = -j_serca + j_leak_er + j_soce
        J_cyt = net_mito_flux + pm_extrusion + er_exchange
        dy[IDX['Ca_cyt']] = J_cyt / (1.0 + beta_cyt)

        # 2: dCa_matrix/dt (slowed by matrix buffering)
        J_matrix = j_mcu - j_nclx - j_mhcx
        dy[IDX['Ca_matrix']] = J_matrix / (1.0 + beta_matrix)

        # 3: dCa_cleft/dt
        dy[IDX['Ca_cleft']] = (
            j_mcu * self._beta_mito / self._beta_cleft
            - (Ca_cleft - Ca_cyt) * 10.0
        )

        # 4: dCa_er/dt
        dy[IDX['Ca_er']] = j_serca - j_leak_er - j_soce

        # 5: Delta_Psi_m (algebraic — set derivative = 0 for tracking)
        dy[IDX['Delta_Psi_m']] = 0.0

        # 6: dCa_precip/dt
        dCa_precip_dt, _ = ca_phosphate_precipitate(
            Ca_matrix, PI_TOT_MATRIX, Ca_precip)
        dy[IDX['Ca_precip']] = dCa_precip_dt

        # 7-8: Buffer amounts track equilibrium (algebraic)
        dy[IDX['Ca_buf_cyt']] = 0.0
        dy[IDX['Ca_buf_matrix']] = 0.0

        # 9: dATP/dt (homeostatic clamping)
        atp_target = 2.5
        tau_atp = 1.0
        dATP = atp_rate - v_atp - 0.1 * ATP - (ATP - atp_target) / tau_atp
        if ATP > 10.0 and dATP > 0:
            dATP = -0.1 * (ATP - 10.0)
        if ATP < 0.01 and dATP < 0:
            dATP = 0.01 * (0.01 - ATP)
        dy[IDX['ATP']] = dATP

        # 10-11: Na_cyt and K_cyt (clamped)
        dy[IDX['Na_cyt']] = 0.0
        dy[IDX['K_cyt']] = 0.0

        # ── Slow feedback dynamics (indices 12-15) ──
        enable_slow = p.get('enable_slow_feedback', False)
        if enable_slow and kernel is not None:
            # Extract slow state variables
            V_mito_frac = max(float(y[IDX['V_mito']]), 0.01)
            MCU_expr_dyn = max(float(y[IDX['MCU_expr_dyn']]), 0.1)
            NCLX_expr_dyn = max(float(y[IDX['NCLX_expr_dyn']]), 0.1)
            leak_accum = np.clip(float(y[IDX['leak_accum']]), 0.0, 1.0)

            # 12: dV_mito/dt — volume swelling
            dy[IDX['V_mito']] = kernel.volume_swelling_rate(
                Ca_matrix, V_mito_frac)

            # 13: dMCU_expr/dt — transcriptional upregulation
            dy[IDX['MCU_expr_dyn']] = kernel.mcu_expression_dynamics(
                Ca_matrix, MCU_expr_dyn)

            # 14: dNCLX_expr/dt — transcriptional upregulation
            dy[IDX['NCLX_expr_dyn']] = kernel.nclx_expression_dynamics(
                Ca_matrix, NCLX_expr_dyn)

            # 15: dLeak_accum/dt — proton leak damage
            dy[IDX['leak_accum']] = kernel.leak_accumulation_rate(
                Ca_matrix, leak_accum)

            # Update effective parameters from dynamic expressions
            y[IDX['V_mito']] = V_mito_frac
        else:
            # Slow feedback disabled — keep at resting values
            dy[IDX['V_mito']] = 0.0
            dy[IDX['MCU_expr_dyn']] = 0.0
            dy[IDX['NCLX_expr_dyn']] = 0.0
            dy[IDX['leak_accum']] = 0.0

        # (V_mem and Delta_Psi_m already updated in y at top of rhs)

        # ── Apply external stimulus ──
        if stimulus is not None:
            stim = float(stimulus(t))
            dy[IDX['Ca_cyt']] += stim
            dy[IDX['Ca_cleft']] += stim * 0.5

        return dy

    # ── Solve ──────────────────────────────────────────────────────────────

    def solve(self, t_span=None, y0=None, method='Radau', max_step=None,
              stimulus=None, dense_output=True, timescale=None, **kwargs):
        """
        Integrate the ODE system with timescale-aware configuration.

        Parameters
        ----------
        t_span : tuple(float, float) or None
            (t_start, t_end) in seconds. If None, uses timescale preset.
        y0 : ndarray or None
            Initial state.  Uses ``build_initial_state()`` if None.
        method : str
            Integration method ('Radau' or 'BDF').
        max_step : float or None
            Maximum step size [s]. If None, uses timescale preset.
        stimulus : callable or None
            ``stimulus(t) -> rate`` [M/s].
        dense_output : bool
            Request dense output for smooth plotting.
        timescale : str or None
            'fast', 'medium', or 'slow' — auto-configures solver params.
        **kwargs
            Extra args forwarded to ``solve_ivp``.

        Returns
        -------
        sol : OdeResult
            SciPy solution object with ``.timescale_info`` attribute.
        """
        p = self.params

        # Resolve timescale configuration
        if timescale is None:
            timescale = p.get('timescale', 'fast')
        preset = TIMESCALE_PRESETS.get(timescale, TIMESCALE_PRESETS['fast'])

        # Enable slow feedback for medium/slow timescales
        if timescale in ('medium', 'slow'):
            p['enable_slow_feedback'] = True
        else:
            p['enable_slow_feedback'] = False

        # Resolve t_span
        if t_span is None:
            t_end = preset['t_max']
            # Use user's duration if shorter than preset max
            user_duration = p.get('t_end', t_end)
            t_end = min(user_duration, preset['t_max'])
            t_span = (0.0, t_end)

        # Resolve solver parameters from preset
        if max_step is None:
            max_step = preset['max_step']
        rtol = kwargs.pop('rtol', preset['rtol'])
        atol = kwargs.pop('atol', 1e-9)

        if y0 is None:
            y0 = self.build_initial_state()

        # Wrap rhs to accept signature (t, y) required by solve_ivp
        def _rhs(t, y):
            return self.rhs(t, y, stimulus=stimulus)

        sol = solve_ivp(
            fun=_rhs,
            t_span=t_span,
            y0=y0,
            method=method,
            max_step=max_step,
            dense_output=dense_output,
            rtol=rtol,
            atol=atol,
            **kwargs
        )

        # Attach timescale metadata
        sol.timescale = timescale
        sol.timescale_info = preset
        sol.t_end_requested = t_span[1]
        return sol

    # ── Trajectory Extraction ──────────────────────────────────────────────

    def extract_trajectories(self, sol):
        """
        Extract named trajectories from a solution object.

        Parameters
        ----------
        sol : OdeResult
            Output of ``solve()``.

        Returns
        -------
        dict
            Keys: t, V_mem, Ca_cyt, Ca_matrix, Ca_cleft, Ca_er,
                  Delta_Psi_m, Ca_precip, Ca_buf_cyt, Ca_buf_matrix, ATP
        """
        result = {
            't': sol.t,
            'V_mem': sol.y[IDX['V_mem']],
            'Ca_cyt': sol.y[IDX['Ca_cyt']],
            'Ca_matrix': sol.y[IDX['Ca_matrix']],
            'Ca_cleft': sol.y[IDX['Ca_cleft']],
            'Ca_er': sol.y[IDX['Ca_er']],
            'Delta_Psi_m': sol.y[IDX['Delta_Psi_m']],
            'Ca_precip': sol.y[IDX['Ca_precip']],
            'Ca_buf_cyt': sol.y[IDX['Ca_buf_cyt']],
            'Ca_buf_matrix': sol.y[IDX['Ca_buf_matrix']],
            'ATP': sol.y[IDX['ATP']],
        }

        # Include slow feedback variables if present in solution
        if sol.y.shape[0] > IDX['V_mito']:
            result['V_mito'] = sol.y[IDX['V_mito']]
            result['MCU_expr_dyn'] = sol.y[IDX['MCU_expr_dyn']]
            result['NCLX_expr_dyn'] = sol.y[IDX['NCLX_expr_dyn']]
            result['leak_accum'] = sol.y[IDX['leak_accum']]

        # Include timescale metadata
        if hasattr(sol, 'timescale'):
            result['timescale'] = sol.timescale
        if hasattr(sol, 'timescale_info'):
            result['timescale_info'] = sol.timescale_info

        return result


# ═══════════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== ode_system.py self-test ===")

    # Test 1: Build initial state
    ode = RetrogradeCaODESystem()
    y0 = ode.build_initial_state()
    assert len(y0) == N_STATE, f"Expected {N_STATE} states, got {len(y0)}"
    assert y0[IDX['Ca_cyt']] == Ca_cyt_rest
    assert y0[IDX['Delta_Psi_m']] == Delta_Psi_m_rest
    print("[PASS] Initial state built correctly")

    # Test 2: RHS evaluation at rest (should be near zero for most variables)
    dy0 = ode.rhs(0.0, y0)
    assert len(dy0) == N_STATE
    assert abs(dy0[IDX['V_mem']]) < 1.0, f"dV_mem/dt too large: {dy0[IDX['V_mem']]}"
    assert abs(dy0[IDX['Ca_cyt']]) < 1.0, f"dCa_cyt/dt too large: {dy0[IDX['Ca_cyt']]}"
    print(f"[PASS] RHS at rest: dV_mem={dy0[IDX['V_mem']]:.4f} V/s, "
          f"dCa_cyt={dy0[IDX['Ca_cyt']]:.4e} M/s")

    # Test 3: Short integration
    sol = ode.solve(t_span=(0.0, 1.0), max_step=0.01)
    assert sol.success, f"Integration failed: {sol.message}"
    print(f"[PASS] 1s integration: {sol.nfev} evals, {len(sol.t)} time points")

    # Test 4: Trajectory extraction
    traj = ode.extract_trajectories(sol)
    assert 't' in traj and 'Ca_cyt' in traj
    assert np.all(traj['Ca_cyt'] > 0), "Ca_cyt went negative"
    assert np.all(traj['V_mem'] > -0.5), "V_mem too negative"
    assert np.all(traj['V_mem'] < 0.5), "V_mem too positive"
    assert np.all(traj['Delta_Psi_m'] < 0), "Delta_Psi_m went positive"
    print(f"[PASS] Trajectories: Ca_cyt range [{traj['Ca_cyt'].min():.2e}, "
          f"{traj['Ca_cyt'].max():.2e}] M")

    # Test 5: Integration with kernel
    if BiophysicalKernel is not None:
        kernel = BiophysicalKernel()
        ode2 = RetrogradeCaODESystem(kernel=kernel)
        y02 = ode2.build_initial_state()
        sol2 = ode2.solve(t_span=(0.0, 1.0), max_step=0.01)
        assert sol2.success
        traj2 = ode2.extract_trajectories(sol2)
        assert np.all(traj2['Ca_cyt'] > 0)
        print(f"[PASS] With BiophysicalKernel: {sol2.nfev} evals")
    else:
        print("[SKIP] BiophysicalKernel not available for integration test")

    # Test 6: Stimulus response
    def pulse(t):
        return 1e-6 if 0.5 <= t <= 0.7 else 0.0

    sol_stim = ode.solve(t_span=(0.0, 1.0), max_step=0.005, stimulus=pulse)
    assert sol_stim.success
    traj_stim = ode.extract_trajectories(sol_stim)
    max_ca = traj_stim['Ca_cyt'].max()
    assert max_ca > Ca_cyt_rest, "Stimulus did not elevate Ca_cyt"
    print(f"[PASS] Stimulus test: Ca_cyt peak = {max_ca:.2e} M")

    print("\n=== All self-tests passed ===")
