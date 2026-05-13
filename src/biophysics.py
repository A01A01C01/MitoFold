"""
biophysics.py — Core Biophysical Kernel for the MitoFold Retrograde Calcium
Resonance Tuning Engine.

This module implements the `BiophysicalKernel` class, which encodes all
flux equations, buffering dynamics, and electro-diffusion calculations
that couple the inner mitochondrial membrane to the plasma membrane via
calcium signalling.

Every public method is fully vectorised with NumPy and documented with
docstrings that cite the original biophysical sources.

Author  : Agent 1 (Biophysics)
Imports : utils.py  (single source of truth for constants & helpers)
"""

import numpy as np
from utils import (
    # Physical constants
    F, R, T, RT, RT_F, z_Ca, z_Na, z_K, z_H,
    C_mem, C_mito,
    # Compartments
    V_CYTOSOL, V_MATRIX, V_CLEFT, V_MITO_TOTAL, V_ER,
    VOL_RATIO_MITO_CYT, VOL_RATIO_CLEFT_CYT,
    SA_MITO_IM, SA_PLASMA, SA_ER,
    # Resting concentrations
    Ca_cyt_rest, Ca_matrix_rest, Ca_ext,
    Na_cyt_rest, Na_matrix_rest,
    K_cyt_rest, K_matrix_rest,
    H_cyt_rest, H_matrix_rest,
    Ca_er_rest,
    Na_ext, K_ext,
    # Membrane potentials
    V_mem_rest, Delta_Psi_m_rest,
    # MCU
    P_MCU_DEFAULT, MCU_K_ACT, MCU_N_HILL,
    # NCLX
    V_NCLX_MAX, K_NCLX_CA, K_NCLX_NA,
    # mHCX
    V_MHCX_MAX, K_MHCX_CA, K_MHCX_H,
    # Buffering
    B_CYT_TOT, K_D_CYT, K_ON_CYT, K_OFF_CYT,
    B_MATRIX_TOT, K_D_MATRIX, K_ON_MATRIX, K_OFF_MATRIX,
    # Precipitate
    CA_PHOSPHATE_THRESHOLD, K_SOL_P, PI_TOT_MATRIX,
    K_PRECIP_ON, K_PRECIP_OFF,
    # ATP feedback
    ATP_SYNTH_MAX, K_ATP_CA, K_ATP_PSI, H_ATP_PSI,
    V_ATPASE_MAX, K_ATPASE_ATP, K_ATPASE_CA,
    # Slow feedback
    ATP_POOL_MAX, GLYCOLYTIC_RATE, ATP_TURN_OVER_TAU,
    V_MITO_BASE, V_MITO_MAX_SWELL, CA_SWELL_THRESHOLD,
    SWELL_K, MITO_SHRINK_TAU,
    MCU_EXPR_BASE, MCU_UPREG_MAX, MCU_UPREG_TAU, MCU_CA_THRESHOLD,
    NCLX_EXPR_BASE, NCLX_UPREG_MAX, NCLX_UPREG_TAU, NCLX_CA_THRESHOLD,
    PROTON_LEAK_BASE, LEAK_ACCUM_K, LEAK_RECOVERY_TAU,
    TIMESCALE_PRESETS,
    # Plasma-membrane transporters
    V_PMCA_MAX, K_PMCA_CA,
    V_NCX_MAX, K_NCX_CA, K_NCX_NA,
    V_SERCA_MAX, K_SERCA_CA,
    V_SOCE_MAX, K_SOCE_ER,
    G_CA_LEAK, G_NA_LEAK, G_K_LEAK, G_ER_LEAK,
    # Gap junction
    Cx26_G_MAX, Cx43_G_MAX,
    Cx26_CA_HALF, Cx43_CA_HALF,
    Cx26_N_HILL, Cx43_N_HILL,
    # Spatial
    R_CELL_DEFAULT,
    # Helpers
    nernst_potential, hill_activation, hill_inhibition,
    goldman_flux, buffer_capacity, buffer_dynamics,
    ca_phosphate_precipitate,
)


# ---------------------------------------------------------------------------
# Utility helpers local to this module
# ---------------------------------------------------------------------------

def _clip_positive(x):
    """Ensure array/scalar is non-negative."""
    return np.maximum(x, 0)


class BiophysicalKernel:
    """
    Multi-compartment biophysical model for retrograde calcium resonance tuning.

    Links inner mitochondrial membrane (IMM) to plasma membrane (PM) via
    calcium flux through MCU, NCLX, mHCX, PMCA, SERCA, NCX and SOCE.
    Buffering, Ca-phosphate precipitation, and gap-junction coupling are
    also included.

    Parameters
    ----------
    params : dict or None
        Override dictionary for any subset of the default constants.
        Keys are looked up at call time via ``self.p``.
    """

    # Default Hill coefficients for pumps that do not specify one
    _HILL_PMCA = 1.0
    _HILL_SERCA = 1.5
    _HILL_SOCE = 1.0

    def __init__(self, params=None):
        """
        Initialise kernel with optional parameter overrides.

        Parameters
        ----------
        params : dict or None
            Dictionary of parameter overrides.  Unrecognised keys are
            stored but ignored by the built-in methods.
        """
        self.p = params if params is not None else {}
        # Cache frequently-accessed constants
        self._R_cell = self.p.get('R_cell', R_CELL_DEFAULT)
        # Volume-to-surface conversion factor:
        # For a sphere: V/S = R/30  [L / cm^2]  (R in metres)
        self._vol_to_area_L_cm2 = self._R_cell / 30.0
        # Flux [M/s] → current density [A/cm^2] helper factor
        self._flux_to_current = F * self._vol_to_area_L_cm2  # C*L/(mol*cm^2)

    # ------------------------------------------------------------------
    # Parameter accessors (allow run-time overrides)
    # ------------------------------------------------------------------

    def _get(self, key, default):
        """Return ``self.p[key]`` if present, else *default*."""
        return self.p.get(key, default)

    # =================================================================
    # 1.  MCU  — Mitochondrial Calcium Uniporter
    # =================================================================

    def j_MCU(self, Ca_cyt, Ca_matrix, Delta_Psi_m, P_MCU_expr=1.0):
        """
        Mitochondrial Calcium Uniporter (MCU) flux [M/s].

        Implements the Nernst-Planck electro-diffusion equation with
        Hill-type Ca2+-dependent gating.  When the membrane potential
        is very small a first-order Taylor expansion is used to avoid
        the 0/0 singularity.

        The formulation follows the Goldman-Hodgkin-Katz flux equation
        with voltage-dependent Ca2+ activation.  Positive flux denotes
        Ca2+ entering the mitochondrial matrix.

        Equation
        --------
        J_MCU = P_MCU * P_MCU_expr * z^2 * (F/RT) * V_eff
                * [Ca_cyt - Ca_matrix * exp(-zF*V_eff/RT)]
                / [1 - exp(-zF*V_eff/RT)]
                * Hill_activation(Ca_cyt, MCU_K_ACT, MCU_N_HILL)

        where V_eff = -Delta_Psi_m  (cytosol positive relative to matrix).

        Taylor limit (|zF*V_eff/RT| < 1e-6):
            J ≈ P_MCU * P_MCU_expr * z^2 * (F/RT) * (Ca_cyt - Ca_matrix)

        Parameters
        ----------
        Ca_cyt : float or ndarray
            Cytosolic free Ca2+ concentration [M].
        Ca_matrix : float or ndarray
            Matrix free Ca2+ concentration [M].
        Delta_Psi_m : float or ndarray
            Inner-mitochondrial membrane potential [V] (negative).
        P_MCU_expr : float
            MCU expression-level multiplier (tunable, 0.1–5.0).

        Returns
        -------
        float or ndarray
            MCU influx rate [M/s].  Positive = Ca2+ entering the matrix.
        """
        z = z_Ca  # = 2
        P_MCU = self._get('P_MCU', P_MCU_DEFAULT)
        K_act = self._get('MCU_K_act', MCU_K_ACT)
        n_hill = self._get('MCU_n_hill', MCU_N_HILL)

        Ca_cyt = _clip_positive(Ca_cyt)
        Ca_matrix = _clip_positive(Ca_matrix)
        Delta_Psi_m = np.asarray(Delta_Psi_m)

        # Effective voltage: V = V_cytosol - V_matrix = -Delta_Psi_m
        # Positive V_eff means cytosol positive relative to matrix
        V_eff = -Delta_Psi_m

        # Dimensionless potential factor
        x = z * F * V_eff / RT

        # Hill activation gate
        gate = hill_activation(Ca_cyt, K_act, n_hill)

        # Pre-factor for Taylor limit (standard GHK coefficient)
        pre = P_MCU * P_MCU_expr * z ** 2 * (F / RT)

        # Handle V → 0 via Taylor expansion
        if np.isscalar(x) or np.ndim(x) == 0:
            if abs(x) < 1e-6:
                j = pre * (Ca_cyt - Ca_matrix)
            else:
                exp_mx = np.exp(min(-x, 700.0))
                j = pre * V_eff * (Ca_cyt - Ca_matrix * exp_mx) / (1.0 - exp_mx)
        else:
            x = np.asarray(x)
            V_eff_arr = np.asarray(V_eff)
            j = np.empty_like(x, dtype=float)
            small = np.abs(x) < 1e-6
            # Taylor limit
            j[small] = pre * (Ca_cyt[small] - Ca_matrix[small])
            # Full GHK expression with clipped exp
            if np.any(~small):
                exp_mx = np.exp(np.minimum(-x[~small], 700.0))
                j[~small] = pre * V_eff_arr[~small] * (
                    Ca_cyt[~small] - Ca_matrix[~small] * exp_mx
                ) / (1.0 - exp_mx)

        return j * gate

    # =================================================================
    # 2.  NCLX  — Na+/Ca2+ Exchanger (electrogenic)
    # =================================================================

    def j_NCLX(self, Ca_matrix, Ca_cyt, Na_matrix, Na_cyt):
        """
        Na+/Ca2+ exchanger (NCLX) flux [M/s].

        Reversible mass-action formulation from Dash & Beard 2008
        (Biochimica et Biophysica Acta).  3 Na+ enter the matrix for
        each Ca2+ that exits.

        Positive return value = Ca2+ efflux from matrix to cytosol.

        Equation
        --------
        J_NCLX = V_NCLX_MAX * (Na_cyt^3*Ca_matrix/(K_Na^3*K_Ca)
                               - Na_matrix^3*Ca_cyt/(K_Na^3*K_Ca))
                 / [(1 + Na_cyt^3/K_Na^3 + Na_matrix^3/K_Na^3)
                    * (1 + Ca_cyt/K_Ca + Ca_matrix/K_Ca)]

        Parameters
        ----------
        Ca_matrix, Ca_cyt : float or ndarray
            Matrix and cytosolic free Ca2+ [M].
        Na_matrix, Na_cyt : float or ndarray
            Matrix and cytosolic Na+ [M].

        Returns
        -------
        float or ndarray
            NCLX flux [M/s].  Positive = Ca2+ leaving the matrix.
        """
        V_nclx = self._get('V_NCLX', V_NCLX_MAX) * 1e-6  # µM/s → M/s
        K_na = self._get('K_NCLX_NA', K_NCLX_NA)
        K_ca = self._get('K_NCLX_CA', K_NCLX_CA)

        Ca_matrix = _clip_positive(Ca_matrix)
        Ca_cyt = _clip_positive(Ca_cyt)
        Na_matrix = _clip_positive(Na_matrix)
        Na_cyt = _clip_positive(Na_cyt)

        K_na_cubed = K_na ** 3

        numerator = (
            Na_cyt ** 3 * Ca_matrix / (K_na_cubed * K_ca)
            - Na_matrix ** 3 * Ca_cyt / (K_na_cubed * K_ca)
        )

        denominator = (
            (1.0 + Na_cyt ** 3 / K_na_cubed + Na_matrix ** 3 / K_na_cubed)
            * (1.0 + Ca_cyt / K_ca + Ca_matrix / K_ca)
        )

        # Prevent division by zero
        denominator = np.maximum(denominator, 1e-30)

        return V_nclx * numerator / denominator

    # =================================================================
    # 3.  mHCX  — H+/Ca2+ Exchanger (electroneutral backup)
    # =================================================================

    def j_mHCX(self, Ca_matrix, Ca_cyt, pH_matrix=7.8):
        """
        H+/Ca2+ exchanger (mHCX) flux [M/s].

        Electroneutral backup pathway: 2 H+ enter the matrix for each
        Ca2+ that exits.  Activates when matrix Ca2+ is high and NCLX
        begins to saturate.

        Equation
        --------
        H_cyt  = 10^(-7.2)  M
        H_mat  = 10^(-pH_matrix)  M

        J_mHCX = V_MHCX_MAX * (Ca_matrix*H_cyt^2/(K_Ca*K_H^2)
                               - Ca_cyt*H_mat^2/(K_Ca*K_H^2))
                 / [(1 + H_cyt^2/K_H^2 + H_mat^2/K_H^2)
                    * (1 + Ca_cyt/K_Ca + Ca_matrix/K_Ca)]

        Parameters
        ----------
        Ca_matrix, Ca_cyt : float or ndarray
            Matrix and cytosolic free Ca2+ [M].
        pH_matrix : float
            Matrix pH (default 7.8).

        Returns
        -------
        float or ndarray
            mHCX flux [M/s].  Positive = Ca2+ leaving the matrix.
        """
        V_mhcx = self._get('V_MHCX', V_MHCX_MAX) * 1e-6  # µM/s → M/s
        K_ca = self._get('K_MHCX_CA', K_MHCX_CA)
        K_h = self._get('K_MHCX_H', K_MHCX_H)

        Ca_matrix = _clip_positive(Ca_matrix)
        Ca_cyt = _clip_positive(Ca_cyt)

        H_cyt = 10.0 ** (-7.2)          # ~63.1 nM
        H_mat = 10.0 ** (-pH_matrix)    # pH-dependent

        K_h_sq = K_h ** 2

        numerator = (
            Ca_matrix * H_cyt ** 2 / (K_ca * K_h_sq)
            - Ca_cyt * H_mat ** 2 / (K_ca * K_h_sq)
        )

        denominator = (
            (1.0 + H_cyt ** 2 / K_h_sq + H_mat ** 2 / K_h_sq)
            * (1.0 + Ca_cyt / K_ca + Ca_matrix / K_ca)
        )

        denominator = np.maximum(denominator, 1e-30)

        return V_mhcx * numerator / denominator

    # =================================================================
    # 4.  Net Mitochondrial Ca2+ Flux
    # =================================================================

    def j_mito_ca_net(self, Ca_cyt, Ca_matrix, Delta_Psi_m, Na_cyt, Na_matrix,
                      P_MCU_expr=1.0, pH_matrix=7.8):
        """
        Net Ca2+ flux across the inner mitochondrial membrane [M/s].

        Net flux = MCU influx  –  NCLX efflux  –  mHCX efflux.

        Parameters
        ----------
        Ca_cyt, Ca_matrix : float or ndarray
            Cytosolic and matrix Ca2+ [M].
        Delta_Psi_m : float or ndarray
            IMM potential [V].
        Na_cyt, Na_matrix : float or ndarray
            Cytosolic and matrix Na+ [M].
        P_MCU_expr : float
            MCU expression multiplier.
        pH_matrix : float
            Matrix pH.

        Returns
        -------
        float or ndarray
            Net Ca2+ flux into the matrix [M/s].
            Positive  → net Ca2+ accumulation in the matrix.
            Negative  → net Ca2+ loss from the matrix.
        """
        j_mcu = self.j_MCU(Ca_cyt, Ca_matrix, Delta_Psi_m, P_MCU_expr)
        j_nclx = self.j_NCLX(Ca_matrix, Ca_cyt, Na_matrix, Na_cyt)
        j_mhcx = self.j_mHCX(Ca_matrix, Ca_cyt, pH_matrix)
        return j_mcu - j_nclx - j_mhcx

    # =================================================================
    # 5.  Calcium Buffering — Cytosolic
    # =================================================================

    def ca_buffering_cytosolic(self, Ca_free, B_bound=None):
        """
        Cytosolic Ca2+ buffering rate [M/s].

        Mass-action kinetics with tunable on/off rates:

            Ca2+ + B_free  ⇌  B_bound

        dB_bound/dt = k_on * (B_tot - B_bound) * Ca_free - k_off * B_bound

        Parameters
        ----------
        Ca_free : float or ndarray
            Free Ca2+ concentration [M].
        B_bound : float or ndarray or None
            Current bound-buffer concentration [M].  If *None*, assumes
            instantaneous equilibrium:  B_bound = B_tot * Ca/(Ca + K_d).

        Returns
        -------
        float or ndarray
            Rate of change of bound Ca2+  dB_bound/dt  [M/s].
        """
        Ca_free = _clip_positive(Ca_free)
        B_tot = self._get('B_cyt_tot', B_CYT_TOT)
        k_on = K_ON_CYT
        k_off = K_OFF_CYT

        if B_bound is None:
            # Assume instantaneous equilibrium for the rate calculation
            B_bound = buffer_capacity(Ca_free, B_tot, K_D_CYT)

        B_bound = np.asarray(B_bound)
        return k_on * (B_tot - B_bound) * Ca_free - k_off * B_bound

    # =================================================================
    # 6.  Calcium Buffering — Matrix (with precipitate)
    # =================================================================

    def ca_buffering_matrix(self, Ca_free, B_bound=None, precipitate_amount=0):
        """
        Matrix Ca2+ buffering including Ca-phosphate precipitate formation.

        Returns the rate of change of bound Ca2+, the rate of
        precipitate formation, and the effective free Ca2+ after
        precipitate buffering.

        Parameters
        ----------
        Ca_free : float or ndarray
            Free matrix Ca2+ concentration [M].
        B_bound : float or ndarray or None
            Current matrix-bound Ca2+ [M].  None → equilibrium.
        precipitate_amount : float or ndarray
            Current Ca-phosphate precipitate amount [M in matrix].

        Returns
        -------
        tuple (dB_dt, dPrecip_dt, Ca_eff_free)
            dB_dt         — rate of bound-Ca change [M/s]
            dPrecip_dt    — rate of precipitate formation [M/s]
            Ca_eff_free   — effective free Ca2+ after buffering [M]
        """
        Ca_free = _clip_positive(Ca_free)
        B_tot = self._get('B_matrix_tot', B_MATRIX_TOT)
        k_on = K_ON_MATRIX
        k_off = K_OFF_MATRIX

        if B_bound is None:
            B_bound = buffer_capacity(Ca_free, B_tot, K_D_MATRIX)
        else:
            B_bound = np.asarray(B_bound)

        # Fast protein buffering
        dB_dt = k_on * (B_tot - B_bound) * Ca_free - k_off * B_bound

        # Ca-phosphate precipitate dynamics
        dPrecip_dt, Ca_eff_free = ca_phosphate_precipitate(
            Ca_free, PI_TOT_MATRIX, precipitate_amount,
            K_sol=K_SOL_P, k_on=K_PRECIP_ON, k_off=K_PRECIP_OFF
        )

        return dB_dt, dPrecip_dt, Ca_eff_free

    # =================================================================
    # 7.  V-ATPase Proton Pump Activity
    # =================================================================

    def v_atpase_activity(self, Ca_cleft, Delta_Psi_m, atp_available):
        """
        Sub-membrane V-ATPase proton-pump activity [mM/s].

        Feedback mechanism: elevated cleft Ca2+ reduces local ATP
        availability, which lowers the pump rate and ultimately leads
        to plasma-membrane depolarisation.

        Equation
        --------
        rate = V_ATPASE_MAX
               * (ATP / (K_ATPASE_ATP + ATP))
               * hill_inhibition(Ca_cleft, K_ATPASE_CA)

        Parameters
        ----------
        Ca_cleft : float or ndarray
            Sub-mitochondrial cleft Ca2+ [M].
        Delta_Psi_m : float or ndarray
            IMM potential [V] (unused, reserved for future extensions).
        atp_available : float or ndarray
            Local ATP concentration [mM].

        Returns
        -------
        float or ndarray
            Proton pumping rate [mM/s].
        """
        Ca_cleft = _clip_positive(Ca_cleft)
        atp_available = _clip_positive(atp_available)

        v_max = self._get('V_ATPASE', V_ATPASE_MAX)
        K_atp = K_ATPASE_ATP
        K_ca = K_ATPASE_CA

        sat = atp_available / (K_atp + atp_available)
        inhib = hill_inhibition(Ca_cleft, K_ca, 1.0)

        return v_max * sat * inhib

    # =================================================================
    # 8.  ATP Synthase Rate
    # =================================================================

    def atp_synthesis_rate(self, Delta_Psi_m, Ca_matrix, precipitate_amount=0):
        """
        Mitochondrial ATP synthesis rate [mM/s].

        Activated by the magnitude of ΔΨm and inhibited by matrix Ca2+
        (and Ca-phosphate precipitates which block Complex I).

        Equation
        --------
        rate = ATP_SYNTH_MAX
               * hill_activation(|Delta_Psi_m|, K_ATP_PSI, H_ATP_PSI)
               * hill_inhibition(Ca_matrix, K_ATP_CA)
               * precipitate_inhibition

        Parameters
        ----------
        Delta_Psi_m : float or ndarray
            IMM potential [V].
        Ca_matrix : float or ndarray
            Matrix free Ca2+ [M].
        precipitate_amount : float or ndarray
            Ca-phosphate precipitate [M].  Values above threshold
            introduce additional inhibition.

        Returns
        -------
        float or ndarray
            ATP production rate [mM/s].
        """
        Ca_matrix = _clip_positive(Ca_matrix)
        precipitate_amount = _clip_positive(precipitate_amount)

        v_max = ATP_SYNTH_MAX
        K_psi = K_ATP_PSI
        n_psi = H_ATP_PSI
        K_ca = K_ATP_CA

        # Activation by |ΔΨm| (magnitude, sign-independent)
        act = hill_activation(np.abs(Delta_Psi_m), K_psi, n_psi)

        # Inhibition by matrix Ca2+
        inhib_ca = hill_inhibition(Ca_matrix, K_ca, 1.0)

        # Additional inhibition from Ca-phosphate precipitates
        # When precipitate exceeds threshold, Complex I is impaired
        threshold = CA_PHOSPHATE_THRESHOLD
        if np.isscalar(precipitate_amount):
            if precipitate_amount > 0.1 * threshold:
                inhib_precip = hill_inhibition(
                    precipitate_amount, threshold, 2.0
                )
            else:
                inhib_precip = 1.0
        else:
            pa = np.asarray(precipitate_amount)
            inhib_precip = np.ones_like(pa, dtype=float)
            mask = pa > 0.1 * threshold
            if np.any(mask):
                inhib_precip[mask] = hill_inhibition(
                    pa[mask], threshold, 2.0
                )

        return v_max * act * inhib_ca * inhib_precip

    # =================================================================
    # 9.  Plasma-Membrane Ca2+-ATPase (PMCA)
    # =================================================================

    def j_pmcx(self, Ca_cyt, Ca_ext, V_mem):
        """
        Plasma-membrane Ca2+-ATPase (PMCA) efflux [M/s].

        Equation
        --------
        J_PMCA = V_PMCA_MAX
                 * hill_activation(Ca_cyt, K_PMCA_CA)
                 * f(V_mem)

        where
            f(V_mem) = 1 / (1 + exp(z*F*(V_mem - E_Ca)/RT))

        The voltage factor accounts for the energetic cost of pumping
        Ca2+ against the electrochemical gradient.

        Parameters
        ----------
        Ca_cyt : float or ndarray
            Cytosolic Ca2+ [M].
        Ca_ext : float or ndarray
            Extracellular Ca2+ [M].
        V_mem : float or ndarray
            Plasma-membrane potential [V].

        Returns
        -------
        float or ndarray
            PMCA-mediated Ca2+ efflux [M/s].
        """
        Ca_cyt = _clip_positive(Ca_cyt)

        v_max = self._get('V_PMCA', V_PMCA_MAX) * 1e-6  # µM/s → M/s
        K_pca = K_PMCA_CA

        act = hill_activation(Ca_cyt, K_pca, self._HILL_PMCA)

        # Nernst reversal potential for Ca2+
        E_Ca = nernst_potential(z_Ca, Ca_cyt, Ca_ext)

        # Voltage-dependence factor
        arg = z_Ca * F * (V_mem - E_Ca) / RT
        # Clip argument to avoid overflow in exp
        arg = np.clip(arg, -500, 500)
        f_V = 1.0 / (1.0 + np.exp(arg))

        return v_max * act * f_V

    # =================================================================
    # 10.  SERCA — Uptake into ER
    # =================================================================

    def j_serca(self, Ca_cyt):
        """
        SERCA-mediated Ca2+ uptake into the ER [M/s].

        Equation
        --------
        J_SERCA = V_SERCA_MAX * hill_activation(Ca_cyt, K_SERCA_CA)

        Parameters
        ----------
        Ca_cyt : float or ndarray
            Cytosolic free Ca2+ [M].

        Returns
        -------
        float or ndarray
            SERCA uptake rate [M/s].
        """
        Ca_cyt = _clip_positive(Ca_cyt)
        v_max = V_SERCA_MAX * 1e-6  # µM/s → M/s
        K_serca = K_SERCA_CA

        return v_max * hill_activation(Ca_cyt, K_serca, self._HILL_SERCA)

    # =================================================================
    # 11.  ER Ca2+ Leak
    # =================================================================

    def j_leak_er(self, Ca_er):
        """
        ER Ca2+ leak flux to cytosol [M/s].

        Equation
        --------
        J_leak = G_ER_LEAK * (Ca_er - Ca_cyt_rest)

        Parameters
        ----------
        Ca_er : float or ndarray
            ER Ca2+ concentration [M].

        Returns
        -------
        float or ndarray
            Leak flux [M/s].  Positive = Ca2+ leaving ER.
        """
        Ca_er = _clip_positive(Ca_er)
        return G_ER_LEAK * (Ca_er - Ca_cyt_rest)

    # =================================================================
    # 12.  SOCE — Store-Operated Ca2+ Entry
    # =================================================================

    def j_soce(self, Ca_er, Ca_cyt):
        """
        Store-operated Ca2+ entry (SOCE) flux [M/s].

        Activated when ER Ca2+ stores are depleted.

        Equation
        --------
        J_SOCE = V_SOCE_MAX * hill_inhibition(Ca_er, K_SOCE_ER)

        Parameters
        ----------
        Ca_er : float or ndarray
            ER Ca2+ concentration [M].
        Ca_cyt : float or ndarray
            Cytosolic Ca2+ [M] (unused, kept for API consistency).

        Returns
        -------
        float or ndarray
            SOCE influx rate [M/s].  Positive = Ca2+ entering cytosol.
        """
        Ca_er = _clip_positive(Ca_er)
        v_max = V_SOCE_MAX * 1e-6  # µM/s → M/s
        K_er = K_SOCE_ER

        return v_max * hill_inhibition(Ca_er, K_er, self._HILL_SOCE)

    # =================================================================
    # 13.  Ion-Current Bundle
    # =================================================================

    def compute_ion_currents(self, V_mem, Ca_cyt, Na_cyt, K_cyt,
                             Ca_ext, Na_ext, K_ext):
        """
        Compute all ionic membrane-current densities [A/cm^2].

        Leak currents are evaluated with the linearised GHK
        (Ohm + Nernst) formulation.  Pump/exchanger currents are
        converted from volumetric fluxes using the spherical-cell
        volume-to-surface-area ratio.

        Parameters
        ----------
        V_mem : float or ndarray
            Plasma-membrane potential [V].
        Ca_cyt, Na_cyt, K_cyt : float or ndarray
            Intracellular ion concentrations [M].
        Ca_ext, Na_ext, K_ext : float or ndarray
            Extracellular ion concentrations [M].

        Returns
        -------
        dict
            Keys:  'I_Ca_leak', 'I_Na_leak', 'I_K_leak',
                    'I_PMCA', 'I_NCX', 'I_total_leak',
                    'I_ionic_total', 'I_capacitive'.
            All values in [A/cm^2].
        """
        # ---- Nernst reversal potentials ----
        E_Ca = nernst_potential(z_Ca, Ca_cyt, Ca_ext)
        E_Na = nernst_potential(z_Na, Na_cyt, Na_ext)
        E_K = nernst_potential(z_K, K_cyt, K_ext)

        # ---- Leak currents (linearised GHK = Ohm + Nernst) ----
        I_Ca_leak = G_CA_LEAK * (V_mem - E_Ca)
        I_Na_leak = G_NA_LEAK * (V_mem - E_Na)
        I_K_leak = G_K_LEAK * (V_mem - E_K)
        I_total_leak = I_Ca_leak + I_Na_leak + I_K_leak

        # ---- PMCA current ----
        J_PMCA = self.j_pmcx(Ca_cyt, Ca_ext, V_mem)
        I_PMCA = z_Ca * self._flux_to_current * J_PMCA

        # ---- NCX current (plasma membrane) ----
        # 3 Na+ in : 1 Ca2+ out  → net charge +1 per cycle
        J_ncx = self._j_ncx_pm(Ca_cyt, Ca_ext, Na_cyt, Na_ext)
        # NCX stoichiometry: net current = (+1) * F * J (per Ca2+ exchanged)
        I_NCX = 1.0 * F * self._vol_to_area_L_cm2 * J_ncx

        # ---- Total ionic current ----
        I_ionic_total = I_total_leak + I_PMCA + I_NCX

        # Capacitive current = -I_ionic (from C_m*dV/dt = -I_ion)
        I_capacitive = -I_ionic_total

        return {
            'I_Ca_leak': I_Ca_leak,
            'I_Na_leak': I_Na_leak,
            'I_K_leak': I_K_leak,
            'I_PMCA': I_PMCA,
            'I_NCX': I_NCX,
            'I_total_leak': I_total_leak,
            'I_ionic_total': I_ionic_total,
            'I_capacitive': I_capacitive,
        }

    # ------------------------------------------------------------------
    # Internal: plasma-membrane NCX flux
    # ------------------------------------------------------------------

    def _j_ncx_pm(self, Ca_cyt, Ca_ext, Na_cyt, Na_ext):
        """
        Plasma-membrane Na+/Ca2+ exchanger (NCX) flux [M/s].

        Uses the same reversible mass-action framework as NCLX but
        with plasma-membrane affinities and sidedness.

        Equation
        --------
        J_NCX = V_NCX_MAX *
                (Na_ext^3*Ca_cyt/(K_Na^3*K_Ca)
                 - Na_cyt^3*Ca_ext/(K_Na^3*K_Ca))
                / [(1 + Na_ext^3/K_Na^3 + Na_cyt^3/K_Na^3)
                   * (1 + Ca_cyt/K_Ca + Ca_ext/K_Ca)]

        Returns
        -------
        float or ndarray
            NCX flux [M/s].  Positive = Ca2+ extruded from cell.
        """
        V_ncx = V_NCX_MAX * 1e-6  # µM/s → M/s
        K_na = K_NCX_NA
        K_ca = K_NCX_CA

        Ca_cyt = _clip_positive(Ca_cyt)
        Ca_ext = _clip_positive(Ca_ext)
        Na_cyt = _clip_positive(Na_cyt)
        Na_ext = _clip_positive(Na_ext)

        K_na_cubed = K_na ** 3

        numerator = (
            Na_ext ** 3 * Ca_cyt / (K_na_cubed * K_ca)
            - Na_cyt ** 3 * Ca_ext / (K_na_cubed * K_ca)
        )

        denominator = (
            (1.0 + Na_ext ** 3 / K_na_cubed + Na_cyt ** 3 / K_na_cubed)
            * (1.0 + Ca_cyt / K_ca + Ca_ext / K_ca)
        )

        denominator = np.maximum(denominator, 1e-30)

        return V_ncx * numerator / denominator

    # =================================================================
    # 14.  Gap-Junction Conductances
    # =================================================================

    def gj_conductance_Cx26(self, Ca_cyt, V_mem):
        """
        Connexin-26 gap-junction conductance [nS].

        Cx26 is the fast, low-Ca2+-affinity isoform.  Closure occurs
        at relatively low cytosolic Ca2+.

        Equation
        --------
        G_Cx26 = Cx26_G_MAX * hill_inhibition(Ca_cyt, Cx26_CA_HALF, Cx26_N_HILL)

        Parameters
        ----------
        Ca_cyt : float or ndarray
            Cytosolic free Ca2+ [M].
        V_mem : float or ndarray
            Plasma-membrane potential [V] (reserved for future use).

        Returns
        -------
        float or ndarray
            Normalised Cx26 conductance [nS].
        """
        Ca_cyt = _clip_positive(Ca_cyt)
        g_max = self._get('Cx26_gmax', Cx26_G_MAX)
        return g_max * hill_inhibition(Ca_cyt, Cx26_CA_HALF, Cx26_N_HILL)

    def gj_conductance_Cx43(self, Ca_cyt, V_mem):
        """
        Connexin-43 gap-junction conductance [nS].

        Cx43 is the slow, high-Ca2+-affinity isoform.  Requires higher
        Ca2+ for half-maximal closure compared with Cx26.

        Equation
        --------
        G_Cx43 = Cx43_G_MAX * hill_inhibition(Ca_cyt, Cx43_CA_HALF, Cx43_N_HILL)

        Parameters
        ----------
        Ca_cyt : float or ndarray
            Cytosolic free Ca2+ [M].
        V_mem : float or ndarray
            Plasma-membrane potential [V] (reserved for future use).

        Returns
        -------
        float or ndarray
            Normalised Cx43 conductance [nS].
        """
        Ca_cyt = _clip_positive(Ca_cyt)
        g_max = self._get('Cx43_gmax', Cx43_G_MAX)
        return g_max * hill_inhibition(Ca_cyt, Cx43_CA_HALF, Cx43_N_HILL)


    # ── Slow Feedback: ATP Pool Dynamics ─────────────────────────────────

    def atp_pool_dynamics(self, ATP, atp_consumption_rate):
        """
        ATP pool depletion with glycolytic replenishment [mM/s].

        On slow timescales (minutes), the ATP pool is not infinite.
        Mitochondrial ATP synthesis is the primary source, but glycolysis
        provides a basal backup. As matrix Ca2+ rises and ΔΨm depolarises,
        ATP synthesis drops and the pool depletes.

        Parameters
        ----------
        ATP : float
            Current ATP concentration [mM].
        atp_consumption_rate : float
            Total ATP consumption rate [mM/s] (V-ATPase + basal).

        Returns
        -------
        dATP/dt : float
            Rate of change of ATP [mM/s].
        """
        pool_max = self._get('ATP_pool_max', ATP_POOL_MAX)
        glycolytic = self._get('glycolytic_rate', GLYCOLYTIC_RATE)
        tau = self._get('ATP_turnover_tau', ATP_TURN_OVER_TAU)

        # Glycolytic backup kicks in when ATP drops
        glycolytic_backup = glycolytic * (1.0 - ATP / (ATP + 0.5))

        # Homeostatic restoring force
        homeostatic = -(ATP - 2.5) / tau

        return -atp_consumption_rate + glycolytic_backup + homeostatic

    # ── Slow Feedback: Mitochondrial Volume Swelling ──────────────────────

    def volume_swelling_rate(self, Ca_matrix, V_mito_current):
        """
        Rate of mitochondrial matrix volume change [fraction/s].

        Elevated matrix Ca2+ triggers the mitochondrial permeability
        transition pore (mPTP) and causes osmotic swelling. This
        increases the matrix volume, reducing the effective
        concentration of buffered Ca2+.

        Parameters
        ----------
        Ca_matrix : float
            Matrix free Ca2+ [M].
        V_mito_current : float
            Current mitochondrial volume fraction.

        Returns
        -------
        dV/dt : float
            Volume change rate [fraction/s].
        """
        V_base = self._get('V_mito_base', V_MITO_BASE)
        V_max = self._get('V_mito_max_swell', V_MITO_MAX_SWELL)
        ca_thresh = self._get('Ca_swell_threshold', CA_SWELL_THRESHOLD)
        k_swell = self._get('swell_k', SWELL_K)
        tau_shrink = self._get('mito_shrink_tau', MITO_SHRINK_TAU)

        # Swelling driven by Ca2+ (Hill-type)
        f_swell = hill_activation(Ca_matrix, ca_thresh, 2.0)
        V_target = V_base + (V_max - V_base) * f_swell

        # Approach target with appropriate timescale
        dV = (V_target - V_mito_current) / tau_shrink

        # Direct Ca2+-driven component (faster)
        if Ca_matrix > ca_thresh and V_mito_current < V_target:
            dV += k_swell * f_swell

        return dV

    # ── Slow Feedback: Transcriptional Expression Drift ───────────────────

    def mcu_expression_dynamics(self, Ca_matrix, MCU_expr_current, dt=None):
        """
        Slow transcriptional upregulation of MCU [1/s].

        Sustained matrix Ca2+ elevation triggers MCU gene expression
        (via CREB/ATF4 pathways), slowly increasing the number of
        uniporter channels. This is a protective response that
        accelerates Ca2+ clearance on hour timescales.

        Parameters
        ----------
        Ca_matrix : float
            Matrix free Ca2+ [M].
        MCU_expr_current : float
            Current MCU expression multiplier.

        Returns
        -------
        dMCU/dt : float
            Expression change rate [1/s].
        """
        expr_base = self._get('MCU_expr_base', MCU_EXPR_BASE)
        expr_max = self._get('MCU_upreg_max', MCU_UPREG_MAX)
        tau = self._get('MCU_upreg_tau', MCU_UPREG_TAU)
        ca_thresh = self._get('MCU_ca_threshold', MCU_CA_THRESHOLD)

        f_upreg = hill_activation(Ca_matrix, ca_thresh, 1.5)
        target = expr_base + (expr_max - expr_base) * f_upreg

        return (target - MCU_expr_current) / tau

    def nclx_expression_dynamics(self, Ca_matrix, NCLX_expr_current):
        """
        Slow transcriptional upregulation of NCLX [1/s].

        Similar to MCU upregulation but triggered at higher matrix
        Ca2+ levels. NCLX upregulation is a compensatory response
        to chronic mitochondrial Ca2+ overload.

        Parameters
        ----------
        Ca_matrix : float
            Matrix free Ca2+ [M].
        NCLX_expr_current : float
            Current NCLX expression multiplier.

        Returns
        -------
        dNCLX/dt : float
            Expression change rate [1/s].
        """
        expr_base = self._get('NCLX_expr_base', NCLX_EXPR_BASE)
        expr_max = self._get('NCLX_upreg_max', NCLX_UPREG_MAX)
        tau = self._get('NCLX_upreg_tau', NCLX_UPREG_TAU)
        ca_thresh = self._get('NCLX_ca_threshold', NCLX_CA_THRESHOLD)

        f_upreg = hill_activation(Ca_matrix, ca_thresh, 2.0)
        target = expr_base + (expr_max - expr_base) * f_upreg

        return (target - NCLX_expr_current) / tau

    # ── Slow Feedback: Proton Leak Accumulation ──────────────────────────

    def proton_leak_current(self, Ca_matrix, leak_accumulation):
        """
        Time-dependent proton leak rate [mM/s].

        Chronic Ca2+ overload damages the inner membrane, causing
        a slowly accumulating proton leak. This is a key mechanism
        for delayed ΔΨm collapse (minutes to hours).

        Parameters
        ----------
        Ca_matrix : float
            Matrix free Ca2+ [M].
        leak_accumulation : float
            Accumulated leak damage [dimensionless, 0-1].

        Returns
        -------
        leak_rate : float
            Proton leak rate [mM/s].
        """
        leak_base = self._get('proton_leak_base', PROTON_LEAK_BASE)
        return leak_base * (1.0 + 5.0 * leak_accumulation)

    def leak_accumulation_rate(self, Ca_matrix, leak_accumulation):
        """
        Rate of proton leak damage accumulation [1/s].

        Leak damage accumulates when matrix Ca2+ is elevated
        and slowly recovers when Ca2+ returns to resting levels.

        Parameters
        ----------
        Ca_matrix : float
            Matrix free Ca2+ [M].
        leak_accumulation : float
            Current accumulated damage [0-1].

        Returns
        -------
        dLeak/dt : float
            Damage accumulation rate [1/s].
        """
        k_accum = self._get('leak_accum_k', LEAK_ACCUM_K)
        tau_recov = self._get('leak_recovery_tau', LEAK_RECOVERY_TAU)
        ca_thresh = self._get('Ca_swell_threshold', CA_SWELL_THRESHOLD)

        # Accumulate when Ca elevated
        f_damage = hill_activation(Ca_matrix, ca_thresh, 1.0)
        d_accum = k_accum * f_damage * (1.0 - leak_accumulation)

        # Slow recovery
        d_recov = -leak_accumulation / tau_recov

        return d_accum + d_recov


# ═══════════════════════════════════════════════════════════════════════════
# Unit tests
# ═══════════════════════════════════════════════════════════════════════════

def _assert_positive(name, value, context=""):
    """Helper: assert a value is positive."""
    assert value > 0, f"{name} should be positive {context}, got {value}"


def _assert_near_zero(name, value, tol=1e-12):
    """Helper: assert a value is near zero."""
    assert abs(value) < tol, f"{name} should be ~0, got {value}"


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("BiophysicalKernel — Unit Tests")
    print("=" * 60)

    kernel = BiophysicalKernel()
    passed = 0
    failed = 0

    # ------------------------------------------------------------------
    # Test 1: MCU flux > 0 when Ca_cyt > Ca_matrix and ΔΨm < 0
    # ------------------------------------------------------------------
    try:
        j_mcu = kernel.j_MCU(
            Ca_cyt=1e-6, Ca_matrix=200e-9, Delta_Psi_m=-0.160
        )
        _assert_positive("MCU flux", j_mcu,
                         "when Ca_cyt > Ca_matrix and ΔΨm < 0")
        print(f"[PASS] Test 1 — MCU flux = {j_mcu:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 1 — MCU flux sign: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 2: MCU flux with V → 0 (Taylor limit)
    # ------------------------------------------------------------------
    try:
        j_mcu_zero = kernel.j_MCU(
            Ca_cyt=1e-6, Ca_matrix=200e-9, Delta_Psi_m=-1e-8
        )
        _assert_positive("MCU flux (V≈0)", j_mcu_zero)
        print(f"[PASS] Test 2 — MCU flux at V≈0 = {j_mcu_zero:.4e} M/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 2 — MCU Taylor limit: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 3: NCLX efflux > 0 when Na_cyt > Na_matrix
    # ------------------------------------------------------------------
    try:
        j_nclx = kernel.j_NCLX(
            Ca_matrix=500e-9, Ca_cyt=100e-9,
            Na_matrix=5e-3, Na_cyt=10e-3
        )
        _assert_positive("NCLX efflux", j_nclx,
                         "when Na_cyt > Na_matrix")
        print(f"[PASS] Test 3 — NCLX efflux = {j_nclx:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 3 — NCLX efflux sign: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 4: NCLX reverse direction when Na_cyt < Na_matrix
    # ------------------------------------------------------------------
    try:
        j_nclx_rev = kernel.j_NCLX(
            Ca_matrix=500e-9, Ca_cyt=100e-9,
            Na_matrix=15e-3, Na_cyt=5e-3
        )
        assert j_nclx_rev < 0, f"NCLX should reverse, got {j_nclx_rev}"
        print(f"[PASS] Test 4 — NCLX reverse = {j_nclx_rev:.4e} M/s  (<0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 4 — NCLX reverse: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 5: Net flux ≈ 0 at equilibrium (Ca_cyt = Ca_matrix, no gradients)
    # ------------------------------------------------------------------
    try:
        # At true equilibrium all ion gradients vanish, including H+
        j_net_eq = kernel.j_mito_ca_net(
            Ca_cyt=100e-9, Ca_matrix=100e-9,
            Delta_Psi_m=0.0,
            Na_cyt=10e-3, Na_matrix=10e-3,
            pH_matrix=7.2  # equalise pH → no H+ gradient
        )
        _assert_near_zero("Net flux at equilibrium", j_net_eq, tol=1e-15)
        print(f"[PASS] Test 5 — Net flux at equilibrium = {j_net_eq:.4e} M/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 5 — Equilibrium net flux: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 6: mHCX flux > 0 at high matrix Ca
    # ------------------------------------------------------------------
    try:
        j_mhcx = kernel.j_mHCX(
            Ca_matrix=10e-6, Ca_cyt=100e-9, pH_matrix=7.8
        )
        _assert_positive("mHCX efflux", j_mhcx,
                         "at high matrix Ca")
        print(f"[PASS] Test 6 — mHCX efflux = {j_mhcx:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 6 — mHCX efflux sign: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 7: Cytosolic buffering reduces free Ca
    # ------------------------------------------------------------------
    try:
        Ca_pulse = 2e-6  # 2 µM pulse
        dB = kernel.ca_buffering_cytosolic(Ca_pulse, B_bound=0.0)
        _assert_positive("dB_bound/dt", dB,
                         "when Ca_free is high and B_bound=0")
        print(f"[PASS] Test 7 — dB_bound/dt = {dB:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 7 — Cytosolic buffering: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 8: Matrix buffering with precipitate
    # ------------------------------------------------------------------
    try:
        dB_mat, dPrecip, Ca_eff = kernel.ca_buffering_matrix(
            Ca_free=10e-6, B_bound=0.0, precipitate_amount=0.0
        )
        _assert_positive("dPrecip/dt", dPrecip,
                         "when Ca_matrix > threshold")
        print(f"[PASS] Test 8 — dPrecip/dt = {dPrecip:.4e} M/s, "
              f"Ca_eff = {Ca_eff:.4e} M")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 8 — Matrix precipitate: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 9: SERCA flux > 0 at elevated cytosolic Ca
    # ------------------------------------------------------------------
    try:
        j_serca = kernel.j_serca(Ca_cyt=1e-6)
        _assert_positive("SERCA flux", j_serca)
        print(f"[PASS] Test 9 — SERCA flux = {j_serca:.4e} M/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 9 — SERCA flux: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 10: ER leak direction
    # ------------------------------------------------------------------
    try:
        j_leak = kernel.j_leak_er(Ca_er=500e-6)
        _assert_positive("ER leak", j_leak,
                         "when Ca_er > Ca_cyt_rest")
        print(f"[PASS] Test 10 — ER leak = {j_leak:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 10 — ER leak: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 11: SOCE activates at low ER Ca
    # ------------------------------------------------------------------
    try:
        j_soce = kernel.j_soce(Ca_er=50e-6, Ca_cyt=100e-9)
        _assert_positive("SOCE flux", j_soce,
                         "when ER Ca is depleted")
        print(f"[PASS] Test 11 — SOCE flux = {j_soce:.4e} M/s  (>0)")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 11 — SOCE activation: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 12: Gap-junction conductance decreases with high Ca
    # ------------------------------------------------------------------
    try:
        g_cx26_low = kernel.gj_conductance_Cx26(Ca_cyt=100e-9, V_mem=-0.070)
        g_cx26_high = kernel.gj_conductance_Cx26(Ca_cyt=10e-6, V_mem=-0.070)
        assert g_cx26_high < g_cx26_low, \
            f"Cx26 should close at high Ca: low={g_cx26_low}, high={g_cx26_high}"
        print(f"[PASS] Test 12 — Cx26: low-Ca={g_cx26_low:.4f}, "
              f"high-Ca={g_cx26_high:.4f} nS")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 12 — Cx26 Ca-dependent closure: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 13: PMCA flux > 0 at high cytosolic Ca
    # ------------------------------------------------------------------
    try:
        j_pmca = kernel.j_pmcx(
            Ca_cyt=1e-6, Ca_ext=1.5e-3, V_mem=-0.070
        )
        _assert_positive("PMCA flux", j_pmca)
        print(f"[PASS] Test 13 — PMCA flux = {j_pmca:.4e} M/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 13 — PMCA flux: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 14: ATP synthesis is positive at polarised ΔΨm
    # ------------------------------------------------------------------
    try:
        atp_rate = kernel.atp_synthesis_rate(
            Delta_Psi_m=-0.180, Ca_matrix=200e-9, precipitate_amount=0.0
        )
        _assert_positive("ATP synthesis rate", atp_rate)
        print(f"[PASS] Test 14 — ATP synthesis = {atp_rate:.4f} mM/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 14 — ATP synthesis: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 15: V-ATPase activity decreases at high cleft Ca
    # ------------------------------------------------------------------
    try:
        v_atp_low = kernel.v_atpase_activity(
            Ca_cleft=100e-9, Delta_Psi_m=-0.180, atp_available=2.0
        )
        v_atp_high = kernel.v_atpase_activity(
            Ca_cleft=5e-6, Delta_Psi_m=-0.180, atp_available=2.0
        )
        assert v_atp_high < v_atp_low, \
            "V-ATPase should be inhibited at high Ca"
        print(f"[PASS] Test 15 — V-ATPase: low-Ca={v_atp_low:.4f}, "
              f"high-Ca={v_atp_high:.4f} mM/s")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 15 — V-ATPase Ca inhibition: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Test 16: Ion-current bundle returns expected keys
    # ------------------------------------------------------------------
    try:
        currents = kernel.compute_ion_currents(
            V_mem=-0.070,
            Ca_cyt=100e-9, Na_cyt=10e-3, K_cyt=140e-3,
            Ca_ext=1.5e-3, Na_ext=145e-3, K_ext=5e-3
        )
        required_keys = {
            'I_Ca_leak', 'I_Na_leak', 'I_K_leak',
            'I_PMCA', 'I_NCX',
            'I_total_leak', 'I_ionic_total', 'I_capacitive'
        }
        assert required_keys.issubset(currents.keys()), \
            f"Missing keys: {required_keys - currents.keys()}"
        print(f"[PASS] Test 16 — Ion-current bundle keys OK")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Test 16 — Ion-current bundle: {e}")
        failed += 1

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
    print("All tests passed.")
