"""Executable invariant and regression checks; no experimental validation claim."""
import copy
import json
import math
import unittest
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scientific import model as m
from scientific import optics
R = Path(__file__).resolve().parents[2]
P = m.merged(json.loads((R / 'rawdata/configs/baseline_565.json').read_text()))
D = m.size_design(P)

class Tests(unittest.TestCase):

    def test_01_user_requirements(self):
        self.assertEqual(P['captured_W'], 1e+26)
        self.assertEqual(P['required_delivered_W'], 1e+24)
        self.assertEqual(P['maintenance_fraction'], 0.1)
        self.assertEqual(P['maintenance_period_years'], 40)

    def test_02_reject_hidden_logistics_reduction(self):
        with self.assertRaises(ValueError):
            m.merged({'maintenance_fraction': 0.01})

    def test_03_passive_heat_direction(self):
        self.assertEqual(m.inv_cop(P, 560, 530, 0.6), 0)

    def test_04_hot_radiator_needs_work(self):
        self.assertGreater(m.inv_cop(P, 350, 560, 0.6), 0)

    def test_05_carnot_limit(self):
        tc = 350 - P['hp_cold_approach_K']
        th = 560 + P['hp_hot_approach_K']
        self.assertAlmostEqual(1 / m.inv_cop(P, 350, 560, 0.6), 0.6 * tc / (th - tc))

    def test_06_reject_super_carnot(self):
        with self.assertRaises(ValueError):
            m.merged({'hp_second_law_fraction': 1.1})

    def test_07_energy_ledger(self):
        for t in [0, 40, 100]:
            s = m.flow(P, t, 560)
            self.assertLess(abs(s['energy_residual_relative']), 1e-12)

    def test_08_electric_ledger(self):
        for t in [0, 40, 100]:
            self.assertLess(abs(m.flow(P, t, 560)['electric_residual_relative']), 1e-12)

    def test_09_SHG_residual_not_heat(self):
        s = m.flow(P, 40, 560)
        self.assertAlmostEqual((s['side_IR_W'] + s['Q_nonlinear_W'] + s['eta_nonlinear'] * s['fundamental_W']) / s['fundamental_W'], 1)
        self.assertGreater(s['side_IR_W'], 50 * s['Q_nonlinear_W'])

    def test_10_IR_route_no_SHG(self):
        p = copy.deepcopy(P)
        p['wavelength_nm'] = 1000
        s = m.flow(p, 40, 560)
        self.assertEqual(s['eta_nonlinear'], 1)
        self.assertEqual(s['side_IR_W'], 0)

    def test_11_phi_ageing(self):
        self.assertLess(m.materials(P, 100)['hp_phi'], m.materials(P, 0)['hp_phi'])

    def test_12_efficiency_temperature_derating(self):
        p = copy.deepcopy(P)
        p['pv_temperature_K'] += 20
        self.assertLess(m.materials(p, 0)['eta_pv'], m.materials(P, 0)['eta_pv'])

    def test_13_damage_rate_acceleration(self):
        self.assertGreater(m.ageing_rate(0.001, 550, 500, 0.45), 0.001)

    def test_14_constant_temperature_damage_integral(self):
        rate = m.ageing_rate(P['pv_age_rate_per_year'], 560, P['pv_age_ref_K'], P['pv_age_Ea_eV'])
        integral = quad(lambda _: rate, 0, 100)[0]
        self.assertAlmostEqual(integral, m.materials(P, 100)['damage_pv'])

    def test_15_100_year_delivered_power(self):
        for t in [0, 40, 100]:
            self.assertGreaterEqual(m.equilibrium(P, D, t)['delivered_W'], 1e+24)

    def test_16_fixed_hardware_capacity(self):
        for t in [0, 40, 100]:
            self.assertLessEqual(m.equilibrium(P, D, t)['hp_capacity_fraction'], 1)

    def test_17_radiator_equilibrium(self):
        for t in [0, 40, 100]:
            self.assertLess(abs(m.equilibrium(P, D, t)['net_radiator_balance_relative']), 1e-08)

    def test_18_stable_thermal_roots(self):
        for t in [0, 40, 100]:
            self.assertGreater(m.equilibrium(P, D, t)['thermal_stability_W_K'], 0)

    def test_19_no_rebuilding_radiator_with_age(self):
        a = D['radiator_area_m2']
        m.equilibrium(P, D, 100)
        self.assertEqual(a, D['radiator_area_m2'])

    def test_20_mirror_limit(self):
        self.assertLess(m.mirror(P, 100)['alpha'], P['mirror_alpha_limit'])
        self.assertGreater(m.mirror(P, 150)['alpha'], P['mirror_alpha_limit'])

    def test_21_logistics_mass(self):
        l = m.logistics(P, 3e+22)
        self.assertAlmostEqual(l['net_delivery_kg_year'], 7.5e+19)
        self.assertGreater(l['transport_extra_solar'], 0)

    def test_22_resource_cap(self):
        self.assertLess(D['total_withdrawal_solar'], 0.5)
        l = m.logistics(P, D['network_stock_mass_limit_kg'])
        self.assertAlmostEqual(l['total_withdrawal_solar'], 0.5, places=10)

    def test_23_metal_allocation_visible(self):
        p = copy.deepcopy(P)
        p['fresh_heavy_fraction_of_net_delivery'] = 1
        self.assertGreater(m.logistics(p, D['network_mass_kg'])['heavy_inventory_fraction_used'], 1)

    def test_24_operations_electric_budget(self):
        s = m.equilibrium(P, D, 100)
        self.assertGreater(s['network_reserved_W'], D['operations_required_W'])

    def test_25_service_energy_budget(self):
        s = m.equilibrium(P, D, 100)
        self.assertGreater(s['network_service_export_W'], D['mechanical_service_required_W'])

    def test_26_heavy_radiators_fail(self):
        p = copy.deepcopy(P)
        p['radiator_kg_m2'] = 2
        self.assertFalse(m.size_design(p)['feasible'])

    def test_27_worse_pumps_fail(self):
        p = copy.deepcopy(P)
        p['hp_second_law_fraction'] = 0.35
        self.assertFalse(m.size_design(p)['feasible'])

    def test_28_faster_ageing_shortens_life(self):
        p = copy.deepcopy(P)
        p['age_severity'] = 2
        self.assertFalse(m.equilibrium(p, D, 100)['pass_all'])

    def test_29_bad_parameters(self):
        with self.assertRaises(ValueError):
            m.merged({'age_severity': -1})
        with self.assertRaises(ValueError):
            m.merged({'wavelength_nm': 533})

    def test_30_analytic_hardware_limits(self):
        p = copy.deepcopy(P)
        p['radiator_kg_m2'] = D['radiator_areal_mass_limit_kg_m2']
        self.assertAlmostEqual(m.size_design(p)['total_withdrawal_solar'], 0.5, places=10)

    def test_31_geometrical_input_provenance(self):
        old = json.loads((R / 'rawdata/reference/v04_reference_summary.json').read_text())
        self.assertLessEqual(P['geometric_capture'], old['budget']['receiver_geometric_capture'])
        self.assertEqual(P['receiver_area_m2'], old['budget']['receiver_area_m2'])

    def test_32_old_target_not_silently_used(self):
        p = copy.deepcopy(P)
        p['required_delivered_W'] = 1e+25
        self.assertFalse(m.size_design(p)['feasible'])

class RegressionTests(unittest.TestCase):

    def test_stable_mirror_root_when_upper_endpoint_is_negative(self):
        p = {**P, 'mirror_alpha_temperature_slope_per_K': 0.02}
        state = m.mirror(p, 0)
        self.assertTrue(state['stable'])
        self.assertAlmostEqual(state['temperature_K'], 257.2249855151, places=7)
        self.assertEqual(state['hotspot_limit_type'], 'thermal_fold')
        self.assertEqual(state['hotspot_limit_temperature_K'], 300.0)

    def test_stable_root_above_feedback_breakpoint(self):
        p = {**P, 'mirror_alpha_temperature_slope_per_K': .01, 'mirror_alpha0': 2.7e-5}
        state = m.mirror(p, 0)
        self.assertTrue(state['stable'])
        self.assertAlmostEqual(state['temperature_K'], 408.25016839064, places=7)
        self.assertEqual(state['hotspot_limit_type'], 'thermal_fold')
        self.assertAlmostEqual(state['hotspot_limit_temperature_K'], 414.34847070656, places=7)
        self.assertGreater(state['hotspot_absorption_multiplier_to_limit'], 1)

    def test_hotspot_feedback_at_temperature_limit(self):
        state = m.mirror(P, 100)
        defect = state['hotspot_absorption_multiplier_to_limit']
        alpha_limit_temperature = P['mirror_alpha0'] * math.exp(P['mirror_log_damage_per_year'] * 100) * math.exp(P['mirror_alpha_temperature_slope_per_K'] * (450 - 300))
        absorbed = P['star_L_W'] / (4 * math.pi * (P['collector_AU'] * m.AU) ** 2) * P['mirror_incidence_cosine'] * alpha_limit_temperature * defect + P['mirror_aux_W_m2']
        emitted = 2 * P['mirror_emissivity_per_face'] * P['mirror_cold_view_per_face'] * m.SIGMA * (450 ** 4 - P['mirror_background_K'] ** 4)
        self.assertAlmostEqual(absorbed / emitted, 1, places=12)
        self.assertAlmostEqual(defect, 3.96479282626, places=9)

    def test_compensation_propellant_lift_counted(self):
        stock = D['network_mass_kg']
        with_lift = m.logistics(P, stock)
        without_lift = m.logistics({**P, 'compensation_reserve_solar': 0}, stock)
        delta = with_lift['compensation_lifting_electric_W']
        expected = P['compensation_reserve_solar'] * m.MS / (P['resource_horizon_years'] * m.YEAR) * m.G * m.MS / m.RS / P['starlift_efficiency']
        self.assertAlmostEqual(delta / expected, 1)
        self.assertAlmostEqual((with_lift['operations_required_W'] - without_lift['operations_required_W']) / delta, 1)
        self.assertAlmostEqual((with_lift['mechanical_service_required_W'] - without_lift['mechanical_service_required_W']) / (delta * P['starlift_efficiency']), 1)

    def test_small_stock_mass_cap_piecewise_inverse(self):
        p = {**P, 'star_mass_fraction_allowance': P['compensation_reserve_solar'] + 1e-05}
        result = m.size_design(p)
        cap = result['network_stock_mass_limit_kg']
        self.assertLess(cap, p['far_network_mass_kg'])
        ledger = m.logistics(p, cap)
        self.assertAlmostEqual(ledger['total_withdrawal_solar'], p['star_mass_fraction_allowance'], places=12)

    def test_baseline_power_regression(self):
        expectations = {565: 1.3586492615975065e+24, 1000: 3.098172722943839e+24}
        for wavelength, expected in expectations.items():
            p = {**P, 'wavelength_nm': wavelength}
            design = m.size_design(p)
            actual = m.equilibrium(p, design, 100)['delivered_W']
            self.assertAlmostEqual(actual / expected, 1.0, places=7)

    def test_superluminal_transport_rejected(self):
        with self.assertRaises(ValueError):
            m.merged({'far_terminal_speed_m_s': m.C})

    def test_zero_stock_rejected(self):
        with self.assertRaises(ValueError):
            m.logistics(P, 0)

class OpticalTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.p = {**optics.DEFAULTS, **json.loads((R / 'rawdata/configs/optics_baseline.json').read_text())}
        optics.validate(cls.p)
        cls.rays = optics.trace(cls.p, log2=14)
        cls.ledger = optics.budget(cls.p, cls.rays)

    def test_direction_norm_and_outward_path(self):
        self.assertLess(self.rays['reflection_norm_error'], 1e-12)
        self.assertEqual(self.rays['any_inward_power_fraction'], 0)

    def test_optical_energy_ledger(self):
        terms = ['optics_absorbed_W', 'transmitted_W', 'scattered_W', 'received_W', 'geometric_spill_W']
        total = sum((self.ledger[key] for key in terms))
        self.assertAlmostEqual(total / self.p['captured_power_W'], 1, places=12)

    def test_receiver_area_definition(self):
        expected = self.p['field_count'] * math.pi * (self.p['field_aperture_radius_AU'] * m.AU) ** 2
        self.assertAlmostEqual(self.ledger['receiver_area_m2'] / expected, 1, places=12)

    def test_local_louver_clearance(self):
        cases = optics.test_clearance(self.p)
        self.assertEqual(sum((case['collision_count'] for case in cases)), 0)

    def test_zero_clearance_config_rejected(self):
        p = {**self.p, 'collector_radius_AU': 0.005, 'receiver_radius_AU': 0.006}
        with self.assertRaisesRegex(ValueError, 'clearance'):
            optics.trace(p, log2=12)

    def test_bad_receiver_vector_rejected(self):
        p = {**self.p, 'receiver_direction_vectors': [[0, 0, 0]] * 8}
        with self.assertRaises(ValueError):
            optics.trace(p, log2=10)
if __name__ == '__main__':
    unittest.main()
