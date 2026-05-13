"""
spatial_microdomain.py -- Spatial Compartmental Grid for Calcium Microdomain Dynamics

Compartmentalized microdomain framework for calcium spatial dynamics.
Models the sub-mitochondrial cleft and radial cytosolic gradients using a
polar grid of concentric shells divided into angular sectors.

Zone layout (n_radial shells x n_angular sectors):
    Shell 0: Central mitochondrial cluster       -> zone 'mito_cluster'
    Shell 1: Sub-mitochondrial cleft ring        -> zone 'cleft'
    Shells 2 to n_radial-2: Radial cytosolic     -> zone 'cytosolic'
    Shell n_radial-1: Cortical plasma membrane   -> zone 'cortical'

Total compartments = n_radial * n_angular.

Physical units: SI throughout (meters, seconds, molar).
"""

import numpy as np
from utils import *

# Local constant for gap-junction coupling threshold
# Threshold Ca2+ for half-max effect on gap-junction voltage threshold [M]
CA_COUPLING_THRESHOLD = 0.3e-6


class SpatialMicrodomain:
    """
    Compartmentalized microdomain framework for calcium spatial dynamics.
    Models the sub-mitochondrial cleft and radial cytosolic gradients.
    """

    def __init__(self, n_radial=20, n_angular=12, R_cell=10e-6,
                 r_mito_cluster=2e-6):
        """
        Args:
            n_radial: Number of radial grid shells
            n_angular: Number of angular sectors per shell
            R_cell: Cell radius [m]
            r_mito_cluster: Radius of central mitochondrial cluster [m]
        """
        self.n_radial = n_radial
        self.n_angular = n_angular
        self.R_cell = R_cell
        self.r_mito_cluster = r_mito_cluster

        # Cell thickness: choose so disk volume matches sphere volume
        #   pi * R^2 * h = (4/3) * pi * R^3  ->  h = (4/3) * R_cell
        self.cell_thickness = (4.0 / 3.0) * R_cell

        # Cleft thickness from utils
        self.l_cleft = L_CLEFT

        # Precompute radial boundaries of each shell
        self.shell_boundaries = self._compute_shell_boundaries()

        # Build the compartment grid
        self.compartments = []
        self.n_compartments = 0
        self.setup_grid()

    def _compute_shell_boundaries(self):
        """
        Compute inner and outer radius for each concentric shell.
        Returns array of length n_radial+1 with boundary radii.

        Shell 0:  0  -> r_mito_cluster
        Shell 1:  r_mito_cluster  -> r_mito_cluster + L_CLEFT
        Shells 2..n_radial-1: linearly spaced to R_cell
        """
        boundaries = np.zeros(self.n_radial + 1)

        # Shell 0: mitochondrial cluster
        boundaries[0] = 0.0
        boundaries[1] = self.r_mito_cluster

        # Shell 1: sub-mitochondrial cleft
        boundaries[2] = self.r_mito_cluster + self.l_cleft

        if self.n_radial > 2:
            # Remaining shells: linear spacing from cleft outer edge to cell edge
            r_start = boundaries[2]
            r_end = self.R_cell
            n_remaining = self.n_radial - 2
            for k in range(n_remaining + 1):
                boundaries[2 + k] = r_start + (r_end - r_start) * k / n_remaining

        return boundaries

    def setup_grid(self):
        """
        Create compartmentalized grid with volume, surface area, and neighbor
        connectivity for each compartment.
        """
        self.compartments = []
        nR = self.n_radial
        nA = self.n_angular
        dtheta = 2.0 * np.pi / nA
        h = self.cell_thickness

        for k in range(nR):
            r_in = self.shell_boundaries[k]
            r_out = self.shell_boundaries[k + 1]
            dr = r_out - r_in
            r_center = 0.5 * (r_in + r_out)

            # Determine zone name
            if k == 0:
                zone_name = 'mito_cluster'
            elif k == 1:
                zone_name = 'cleft'
            elif k == nR - 1:
                zone_name = 'cortical'
            else:
                zone_name = 'cytosolic'

            # Volume per sector for this shell
            vol_full_shell = np.pi * (r_out**2 - r_in**2) * h
            vol_per_sector = vol_full_shell / nA

            for j in range(nA):
                theta_center = (j + 0.5) * dtheta

                # Neighbor compartment ids
                neighbors = []

                # Angular neighbors (same shell, adjacent sectors) -- periodic
                neighbors.append(k * nA + (j - 1) % nA)
                neighbors.append(k * nA + (j + 1) % nA)

                # Radial neighbors (adjacent shells, same angular sector)
                if k > 0:
                    neighbors.append((k - 1) * nA + j)
                if k < nR - 1:
                    neighbors.append((k + 1) * nA + j)

                # Surface areas
                sa_inner = np.pi * r_in**2 / nA if k > 0 else 0.0
                sa_outer = np.pi * r_out**2 / nA if k < nR - 1 else 0.0
                sa_angular = dr * h
                sa_total = sa_inner + sa_outer + 2.0 * sa_angular

                comp = {
                    'id': k * nA + j,
                    'zone': zone_name,
                    'volume': vol_per_sector,
                    'surface_area': sa_total,
                    'neighbors': neighbors,
                    'center_r': r_center,
                    'center_theta': theta_center,
                    'shell': k,
                    'sector': j,
                    'r_in': r_in,
                    'r_out': r_out,
                }
                self.compartments.append(comp)

        self.n_compartments = len(self.compartments)

    def diffusion_coefficient_ca(self, zone='cytosol'):
        """
        Effective diffusion coefficient for Ca2+ [m^2/s].

        Args:
            zone: one of 'cytosol', 'cleft', 'cortical', 'er'

        Returns:
            D [m^2/s]
        """
        coeffs = {
            'cytosol': D_CA_CYTO,
            'cleft': D_CA_CLEFT,
            'cortical': D_CA_MEMBRANE,
            'er': D_CA_ER,
        }
        return coeffs.get(zone, D_CA_CYTO)

    def compute_diffusion_flux(self, ca_concentrations):
        """
        Compute inter-compartmental diffusive Ca2+ flux using Fick's law.

        For each compartment i:
            F_net,i = sum_j  D_eff * A_ij / (d_ij * V_i) * (Ca_j - Ca_i)

        Args:
            ca_concentrations: [Ca2+] per compartment [M], shape (n_compartments,)

        Returns:
            flux: net diffusive flux into each compartment [M/s]
        """
        ca = np.asarray(ca_concentrations, dtype=float)
        nC = self.n_compartments
        flux = np.zeros(nC)

        for i in range(nC):
            comp_i = self.compartments[i]
            D_i = self.diffusion_coefficient_ca(comp_i['zone'])
            V_i = comp_i['volume']

            if V_i <= 0:
                continue

            for j in comp_i['neighbors']:
                comp_j = self.compartments[j]
                D_j = self.diffusion_coefficient_ca(comp_j['zone'])
                D_eff = 0.5 * (D_i + D_j)

                d_ij = self._center_distance(comp_i, comp_j)
                if d_ij <= 0:
                    continue

                A_ij = self._shared_surface_area(comp_i, comp_j)
                flux[i] += D_eff * A_ij / (d_ij * V_i) * (ca[j] - ca[i])

        return flux

    def _center_distance(self, comp_a, comp_b):
        """Euclidean distance between centers of two compartments [m]."""
        ra, th_a = comp_a['center_r'], comp_a['center_theta']
        rb, th_b = comp_b['center_r'], comp_b['center_theta']

        xa, ya = ra * np.cos(th_a), ra * np.sin(th_a)
        xb, yb = rb * np.cos(th_b), rb * np.sin(th_b)

        dx = xb - xa
        dy = yb - ya
        return np.sqrt(dx * dx + dy * dy)

    def _shared_surface_area(self, comp_a, comp_b):
        """
        Shared surface area between two adjacent compartments.
        """
        h = self.cell_thickness
        dtheta = 2.0 * np.pi / self.n_angular

        if comp_a['shell'] == comp_b['shell']:
            # Angular neighbors
            dr = comp_a['r_out'] - comp_a['r_in']
            return dr * h
        elif comp_a['sector'] == comp_b['sector']:
            # Radial neighbors
            if comp_a['shell'] < comp_b['shell']:
                r_boundary = comp_a['r_out']
            else:
                r_boundary = comp_a['r_in']
            return r_boundary * dtheta * h
        else:
            return 0.0

    def compute_cleft_to_membrane_feedback(self, ca_cleft, v_mem):
        """
        Calculate how sub-mitochondrial cleft Ca2+ affects local plasma
        membrane pump activity (V-ATPase feedback).

        High cleft Ca2+ -> reduced local ATP -> V-ATPase slowdown
        -> V_mem depolarization.

        Args:
            ca_cleft: cleft [Ca2+] [M] (scalar or array)
            v_mem: membrane potential [V] (unused, kept for API)

        Returns:
            dv_mem_dt: depolarization rate [V/s]
        """
        ca_cleft_uM = np.asarray(ca_cleft) * 1e6
        feedback = np.where(
            ca_cleft_uM > 0.5,
            0.001 * (ca_cleft_uM - 0.5),
            0.0
        )
        return feedback

    def compute_gj_coupling(self, ca_field, v_mem_field):
        """
        Dynamic gap-junction coupling based on Ca2+ wave oscillations.

        Args:
            ca_field: [Ca2+] per compartment [M]
            v_mem_field: V_mem per compartment [V] (unused)

        Returns:
            gj_field: total gap-junction conductance [nS]
            v_threshold_field: modified V_0 thresholds [V]
        """
        ca = np.asarray(ca_field)

        gj_cx26 = Cx26_G_MAX * hill_inhibition(ca, Cx26_CA_HALF, Cx26_N_HILL)
        gj_cx43 = Cx43_G_MAX * hill_inhibition(ca, Cx43_CA_HALF, Cx43_N_HILL)
        gj_total = gj_cx26 + gj_cx43

        v_threshold = V_mem_rest + 0.02 * (
            1.0 - hill_inhibition(ca, CA_COUPLING_THRESHOLD, 2)
        )

        return gj_total, v_threshold

    def integrate_spatial_step(self, ca_cyt_field, ca_cleft_field, dt):
        """
        Single explicit Euler step for spatial diffusion.

        Args:
            ca_cyt_field: cytosolic [Ca2+] [M]
            ca_cleft_field: cleft [Ca2+] [M]
            dt: time step [s]

        Returns:
            ca_cyt_new, ca_cleft_new: updated fields [M]
        """
        ca_cyt_new = ca_cyt_field + dt * self.compute_diffusion_flux(ca_cyt_field)
        ca_cleft_new = ca_cleft_field + dt * self.compute_diffusion_flux(ca_cleft_field)
        return ca_cyt_new, ca_cleft_new

    def get_microdomain_average(self, field):
        """
        Spatial average over microdomain (cleft + nearby cytosolic zones).

        Args:
            field: values per compartment

        Returns:
            scalar average
        """
        field = np.asarray(field)
        ids = [c['id'] for c in self.compartments
               if c['shell'] in (1, 2, 3)]
        if len(ids) == 0:
            return np.nan
        return np.mean(field[ids])

    def get_cortical_gradient(self, field):
        """
        Concentration gradient from cell core to cortex.

        Returns (field_center - field_cortex) / R_cell [M/m].
        """
        field = np.asarray(field)

        center_ids = [c['id'] for c in self.compartments if c['shell'] == 0]
        field_center = np.mean(field[center_ids]) if center_ids else np.nan

        cortex_ids = [c['id'] for c in self.compartments
                      if c['shell'] == self.n_radial - 1]
        field_cortex = np.mean(field[cortex_ids]) if cortex_ids else np.nan

        if np.isnan(field_center) or np.isnan(field_cortex):
            return np.nan
        return (field_center - field_cortex) / self.R_cell

    def get_compartment_dataframe(self):
        """
        Return compartment data as pandas DataFrame.
        """
        import pandas as pd
        rows = []
        for c in self.compartments:
            rows.append({
                'id': c['id'],
                'zone': c['zone'],
                'shell': c['shell'],
                'sector': c['sector'],
                'volume_m3': c['volume'],
                'surface_area_m2': c['surface_area'],
                'center_r_m': c['center_r'],
                'center_theta_rad': c['center_theta'],
                'neighbors': c['neighbors'],
            })
        return pd.DataFrame(rows)

    def get_grid_statistics(self):
        """Return summary statistics for the compartment grid."""
        zones = {}
        for c in self.compartments:
            z = c['zone']
            if z not in zones:
                zones[z] = {'count': 0, 'total_vol': 0.0, 'total_sa': 0.0}
            zones[z]['count'] += 1
            zones[z]['total_vol'] += c['volume']
            zones[z]['total_sa'] += c['surface_area']

        total_vol = sum(z['total_vol'] for z in zones.values())

        return {
            'n_compartments': self.n_compartments,
            'n_radial': self.n_radial,
            'n_angular': self.n_angular,
            'R_cell_um': self.R_cell * 1e6,
            'r_mito_cluster_um': self.r_mito_cluster * 1e6,
            'total_volume_um3': total_vol * 1e18,
            'zones': zones,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("SpatialMicrodomain -- Grid Construction & Validation")
    print("=" * 60)

    grid = SpatialMicrodomain(n_radial=20, n_angular=12,
                               R_cell=10e-6, r_mito_cluster=2e-6)
    stats = grid.get_grid_statistics()

    print("\n--- Grid Statistics ---")
    print(f"Total compartments : {stats['n_compartments']}")
    print(f"Radial shells      : {stats['n_radial']}")
    print(f"Angular sectors    : {stats['n_angular']}")
    print(f"Cell radius        : {stats['R_cell_um']:.1f} um")
    print(f"Mito cluster radius: {stats['r_mito_cluster_um']:.1f} um")
    print(f"Total cell volume  : {stats['total_volume_um3']:.2f} um3")

    print("\n--- Zone Breakdown ---")
    for zone_name, zdata in stats['zones'].items():
        print(f"  {zone_name:12s}: {zdata['count']:3d} compartments, "
              f"vol = {zdata['total_vol']*1e18:8.3f} um3, "
              f"SA = {zdata['total_sa']*1e12:8.3f} um2")

    # Volume consistency check
    V_sphere = (4.0 / 3.0) * np.pi * grid.R_cell**3
    V_grid = stats['total_volume_um3'] * 1e-18
    print(f"\n--- Volume Consistency ---")
    print(f"  Sphere volume : {V_sphere*1e18:.3f} um3")
    print(f"  Grid volume   : {V_grid*1e18:.3f} um3")
    print(f"  Rel. error    : {abs(V_sphere - V_grid)/V_sphere * 100:.4f}%")

    # Diffusion flux test
    print("\n--- Diffusion Flux Test ---")
    nC = grid.n_compartments
    ca_test = np.zeros(nC)
    for i, c in enumerate(grid.compartments):
        r_norm = c['center_r'] / grid.R_cell
        ca_test[i] = 1e-6 * (1.0 - r_norm)

    flux = grid.compute_diffusion_flux(ca_test)
    center_flux = np.mean([flux[c['id']]
                           for c in grid.compartments if c['shell'] == 0])
    cortex_flux = np.mean([flux[c['id']]
                           for c in grid.compartments
                           if c['shell'] == grid.n_radial - 1])

    print(f"  Center flux: {center_flux:.4e} M/s (expected < 0)")
    print(f"  Cortex flux: {cortex_flux:.4e} M/s (expected > 0)")
    assert center_flux < 0, "Center should lose Ca2+"
    assert cortex_flux > 0, "Cortex should gain Ca2+"
    print("  PASS")

    # Gap junction coupling test
    print("\n--- Gap Junction Coupling Test ---")
    ca_low = np.full(nC, 100e-9)
    gj_low, vth_low = grid.compute_gj_coupling(ca_low, np.full(nC, V_mem_rest))
    print(f"  Low Ca (100 nM):  gj={np.mean(gj_low):.4f} nS, "
          f"vth={np.mean(vth_low)*1000:.2f} mV")

    ca_high = np.full(nC, 2e-6)
    gj_high, vth_high = grid.compute_gj_coupling(ca_high, np.full(nC, V_mem_rest))
    print(f"  High Ca (2 uM):   gj={np.mean(gj_high):.4f} nS, "
          f"vth={np.mean(vth_high)*1000:.2f} mV")

    ca_mid = np.full(nC, 0.5e-6)
    gj_mid, vth_mid = grid.compute_gj_coupling(ca_mid, np.full(nC, V_mem_rest))
    print(f"  Mid Ca (500 nM):  gj={np.mean(gj_mid):.4f} nS, "
          f"vth={np.mean(vth_mid)*1000:.2f} mV")

    assert np.mean(gj_low) > np.mean(gj_mid) > np.mean(gj_high)
    print("  PASS")

    # Cleft to membrane feedback test
    print("\n--- Cleft->Membrane Feedback Test ---")
    fb_low = grid.compute_cleft_to_membrane_feedback(0.3e-6, V_mem_rest)
    fb_high = grid.compute_cleft_to_membrane_feedback(1.5e-6, V_mem_rest)
    fb_thresh = grid.compute_cleft_to_membrane_feedback(0.5e-6, V_mem_rest)
    print(f"  Ca=0.3 uM: feedback={fb_low:.6f} V/s")
    print(f"  Ca=0.5 uM: feedback={fb_thresh:.6f} V/s")
    print(f"  Ca=1.5 uM: feedback={fb_high:.6f} V/s")
    assert fb_low == 0.0
    assert fb_high > 0.0
    print("  PASS")

    # Spatial integration test
    print("\n--- Spatial Integration Test ---")
    ca_cyt = np.full(nC, 100e-9)
    ca_cleft = np.full(nC, 200e-9)
    ca_cyt_new, ca_cleft_new = grid.integrate_spatial_step(ca_cyt, ca_cleft, 1e-6)
    max_change_cyt = np.max(np.abs(ca_cyt_new - ca_cyt))
    max_change_cleft = np.max(np.abs(ca_cleft_new - ca_cleft))
    print(f"  Uniform: max cyt change={max_change_cyt:.3e} M")
    assert max_change_cyt < 1e-20
    print("  PASS")

    # Accessor tests
    print("\n--- Accessor Tests ---")
    micro_avg = grid.get_microdomain_average(ca_test)
    cort_grad = grid.get_cortical_gradient(ca_test)
    print(f"  Microdomain avg: {micro_avg*1e6:.3f} uM")
    print(f"  Cortical grad:   {cort_grad:.3e} M/m")
    assert not np.isnan(micro_avg)
    assert not np.isnan(cort_grad)
    print("  PASS")

    # DataFrame export
    print("\n--- DataFrame Export ---")
    df = grid.get_compartment_dataframe()
    print(f"  Shape: {df.shape}, Columns: {list(df.columns)}")
    assert df.shape[0] == grid.n_compartments
    print("  PASS")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
