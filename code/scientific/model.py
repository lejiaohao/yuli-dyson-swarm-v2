#!/usr/bin/env python3
"""Fish-scale Dyson relay: optical power, thermal balance, ageing and logistics.

The v2 package retains the v0.5 coupled equations and makes their input/output
interfaces reproducible. Material ageing is a specified engineering scenario.
Geometric capture is supplied by the separate finite-source optics model.
When radii, stellar luminosity or intercepted power change, regenerate the
capture fraction, receiver area, primary mass, direct receiver heat and
momentum reserve together as a consistent geometry input set.

Run from the repository root:
    python3 code/scientific/model.py --config rawdata/configs/baseline_565.json --out results/custom
    python3 code/scientific/model.py --scan --out results/scan

Radiator area is the sum of emitting faces. A sheet emitting on both sides
contributes twice its planform area and uses a matching areal mass convention.
"""
from __future__ import annotations
import argparse
import copy
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import brentq

SIGMA = 5.670374419e-08
C = 299792458.0
AU = 149597870700.0
MS = 1.98847e+30
RS = 695700000.0
G = 6.6743e-11
YEAR = 365.25 * 86400.0
KB_EV = 8.617333262145e-05
BASE = Path(__file__).resolve().parents[2]

DEFAULT = {
    'version': '2.0.0',
    'equation_version': '0.5-coupled-1',
    'captured_W': 1e+26,
    'required_delivered_W': 1e+24,
    'collector_AU': 0.05,
    'receiver_AU': 1.0,
    'star_L_W': 3.828e+26,
    'geometric_capture': 0.958,
    'receiver_area_m2': 4.5559159423888424e+21,
    'primary_mass_kg': 2.2976454276749698e+21,
    'receiver_kg_m2': 2.0,
    'other_network_mass_kg': 5e+21,
    'direct_receiver_solar_heat_W': 5.581224e+24,
    'mirror_alpha0': 1e-05,
    'mirror_alpha_limit': 3e-05,
    'mirror_transmission': 0.005,
    'mirror_scatter0': 0.001,
    'mirror_scatter_per_year': 1e-05,
    'mirror_log_damage_per_year': 0.008,
    'mirror_alpha_temperature_slope_per_K': 0.002,
    'mirror_emissivity_per_face': 0.02,
    'mirror_cold_view_per_face': 0.45,
    'mirror_incidence_cosine': 0.62932,
    'mirror_aux_W_m2': 1.0,
    'mirror_background_K': 80.0,
    'mirror_temperature_limit_K': 450.0,
    'wavelength_nm': 565,
    'pv_temperature_K': 520.0,
    'laser_temperature_K': 350.0,
    'nonlinear_temperature_K': 350.0,
    'aux_temperature_K': 450.0,
    'radiator_design_K': 540.0,
    'radiator_max_K': 700.0,
    'pv_eta_ref': 0.42,
    'pv_eta_ref_K': 300.0,
    'pv_eta_slope_per_K': 0.0015,
    'laser_eta_ref_1000': 0.6,
    'laser_eta_ref_1130': 0.5,
    'laser_eta_ref_K': 300.0,
    'laser_eta_slope_per_K': 0.0025,
    'dc_efficiency': 0.97,
    'nonlinear_efficiency_ref': 0.6,
    'nonlinear_absorptance0': 0.002,
    'beam_shaping_efficiency0': 0.9,
    'beam_shaping_absorptance': 0.0001,
    'downstream_link_efficiency': 0.9,
    'network_electric_fraction': 0.15,
    'network_local_heat_fraction': 0.6,
    'hp_second_law_fraction': 0.6,
    'hp_cold_approach_K': 10.0,
    'hp_hot_approach_K': 10.0,
    'hp_specific_input_W_kg': 20000.0,
    'hp_capacity_margin': 1.1,
    'radiator_emissivity0': 0.8,
    'radiator_cold_view': 0.8,
    'radiator_background_K': 80.0,
    'radiator_solar_parasitic_W_m2': 5.0,
    'radiator_kg_m2': 0.5,
    'radiator_area_margin': 1.05,
    'design_life_years': 100.0,
    'pv_age_rate_per_year': 0.0008,
    'pv_age_ref_K': 500.0,
    'pv_age_Ea_eV': 0.45,
    'laser_age_rate_per_year': 0.001,
    'laser_age_ref_K': 350.0,
    'laser_age_Ea_eV': 0.35,
    'nonlinear_age_rate_per_year': 0.0007,
    'nonlinear_age_ref_K': 350.0,
    'nonlinear_age_Ea_eV': 0.3,
    'hp_age_rate_per_year': 0.0005,
    'radiator_emissivity_age_per_year': 0.0005,
    'radiator_area_loss_per_year': 0.0004,
    'beam_shape_age_per_year': 0.0003,
    'age_severity': 1.0,
    'maintenance_fraction': 0.1,
    'maintenance_period_years': 40.0,
    'resource_horizon_years': 10000000000.0,
    'star_mass_fraction_allowance': 0.5,
    'compensation_reserve_solar': 0.016170824211988163,
    'compensation_electric_W': 9.15843382198372e+23,
    'delivery_terminal_speed_m_s': 50000.0,
    'delivery_exhaust_speed_m_s': 0.003 * C,
    'delivery_special_loss_fraction': 0.05,
    'delivery_drive_efficiency': 0.5,
    'far_network_mass_kg': 1e+19,
    'far_terminal_speed_m_s': 0.005714285714 * C,
    'far_exhaust_speed_m_s': 0.01 * C,
    'delivery_launch_efficiency': 0.5,
    'starlift_efficiency': 0.5,
    'other_operations_W': 2e+23,
    'fresh_heavy_fraction_of_net_delivery': 0.01,
    'initial_hardware_heavy_fraction': 0.7,
    'stellar_heavy_fraction': 0.014,
    'max_radiator_area_fraction_shell': 0.5,
    'remarks': 'All efficiency-temperature, degradation and specific mass parameters are conditional requirements. No experimentally established 100-year material life is claimed.',
}


def merged(p: dict | None=None) -> dict:
    d = copy.deepcopy(DEFAULT)
    if p:
        d.update(p)
    validate(d)
    return d


def validate(p: dict) -> None:
    for k in ['captured_W','required_delivered_W','receiver_area_m2','primary_mass_kg',
              'receiver_kg_m2','radiator_kg_m2','hp_specific_input_W_kg','design_life_years',
              'pv_temperature_K','laser_temperature_K','nonlinear_temperature_K','aux_temperature_K',
              'radiator_design_K','delivery_terminal_speed_m_s','delivery_exhaust_speed_m_s']:
        if not math.isfinite(p[k]) or p[k]<=0:
            raise ValueError(f'{k} must be positive and finite')
    for k in ['geometric_capture','dc_efficiency','hp_second_law_fraction',
              'radiator_cold_view','radiator_emissivity0','downstream_link_efficiency',
              'beam_shaping_efficiency0','nonlinear_efficiency_ref',
              'network_electric_fraction','delivery_drive_efficiency','starlift_efficiency']:
        if not 0<p[k]<=1:
            raise ValueError(f'{k} must be in (0,1]')
    if not 0<=p['network_local_heat_fraction']<1:
        raise ValueError('Network heat fraction must be in [0,1)')
    for key in ['age_severity','mirror_log_damage_per_year','pv_age_rate_per_year','laser_age_rate_per_year',
                'nonlinear_age_rate_per_year','hp_age_rate_per_year','radiator_emissivity_age_per_year',
                'radiator_area_loss_per_year','mirror_alpha_temperature_slope_per_K']:
        if p[key]<0 or not math.isfinite(p[key]):
            raise ValueError(f'{key} must be finite and nonnegative')
    for key in [
        'collector_AU', 'receiver_AU', 'star_L_W', 'mirror_alpha0',
        'mirror_emissivity_per_face', 'mirror_cold_view_per_face',
        'mirror_incidence_cosine', 'stellar_heavy_fraction',
        'resource_horizon_years', 'radiator_max_K', 'pv_eta_ref_K',
        'laser_eta_ref_K', 'pv_age_ref_K', 'laser_age_ref_K', 'nonlinear_age_ref_K',
    ]:
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in [
        'mirror_transmission', 'mirror_scatter0', 'mirror_scatter_per_year',
        'nonlinear_absorptance0', 'beam_shaping_absorptance',
        'hp_cold_approach_K', 'hp_hot_approach_K', 'far_network_mass_kg',
        'compensation_reserve_solar',
    ]:
        if not math.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f'{key} must be nonnegative and finite')
    for key in ['delivery_terminal_speed_m_s', 'delivery_exhaust_speed_m_s',
                'far_terminal_speed_m_s', 'far_exhaust_speed_m_s']:
        if not 0 < p[key] < C:
            raise ValueError(f'{key} must be strictly between zero and c')
    for key in ['delivery_launch_efficiency', 'delivery_drive_efficiency']:
        if not 0 < p[key] <= 1:
            raise ValueError(f'{key} must be in (0,1]')
    for key in ['delivery_special_loss_fraction', 'fresh_heavy_fraction_of_net_delivery',
                'initial_hardware_heavy_fraction']:
        if not 0 <= p[key] <= 1:
            raise ValueError(f'{key} must be in [0,1]')
    if p['mirror_alpha0'] + p['mirror_transmission'] + p['mirror_scatter0'] > 1:
        raise ValueError('Mirror optical fractions sum to more than one')
    if p['mirror_temperature_limit_K'] <= p['mirror_background_K']:
        raise ValueError('Mirror temperature limit must exceed background')
    if p['wavelength_nm'] not in [565,1000]:
        raise ValueError('wavelength_nm must be 565 or 1000')
    if p['maintenance_fraction']!=.1 or p['maintenance_period_years']!=40:
        raise ValueError('Fixed user requirement: 10% net delivery per 40 years')
    if p['nonlinear_efficiency_ref']+p['nonlinear_absorptance0']>1:
        raise ValueError('Invalid SHG fractions')
    if p['beam_shaping_efficiency0']+p['beam_shaping_absorptance']>1:
        raise ValueError('Invalid shaping fractions')
    if not p['captured_W']<p['star_L_W']:
        raise ValueError('Capture exceeds stellar luminosity')
    if p['radiator_design_K']>=p['radiator_max_K']:
        raise ValueError('Design radiator temperature must be below limit')


def ageing_rate(rate: float, T: float, Tref: float, Ea: float) -> float:
    """Uncalibrated Arrhenius proxy at a controlled device temperature."""
    return rate * math.exp(np.clip(Ea / KB_EV * (1 / Tref - 1 / T), -100, 50))


def mirror(p: dict, year: float) -> dict:
    """Low-temperature stable mean-patch thermal root; no invented burnout timer."""
    sev = p['age_severity']
    dose = p['mirror_log_damage_per_year'] * year * sev * (0.05 / p['collector_AU']) ** 2
    aage = p['mirror_alpha0'] * math.exp(min(dose, 60))
    flux = p['star_L_W'] / (4 * math.pi * (p['collector_AU'] * AU) ** 2) * p['mirror_incidence_cosine']
    ec = 2 * p['mirror_emissivity_per_face'] * p['mirror_cold_view_per_face'] * SIGMA
    def alpha(T):
        return min(.95,aage*math.exp(min(50,p['mirror_alpha_temperature_slope_per_K']*max(0,T-300))))
    def f(T):
        return ec * (T ** 4 - p['mirror_background_K'] ** 4) - alpha(T) * flux - p['mirror_aux_W_m2']
    # Exponential temperature feedback can create two thermal roots.
    # Split at response breakpoints and derivative zeros, then take the first
    # upward crossing. Endpoint signs alone can miss a low-temperature root.
    lo = p['mirror_background_K']
    hi = p['mirror_temperature_limit_K']
    slope = p['mirror_alpha_temperature_slope_per_K']
    knots = [lo, hi]
    if lo < 300 < hi:
        knots.append(300.0)
    if slope > 0 and aage < .95:
        cap_temperature = 300 + min(50, math.log(0.95 / aage)) / slope
        left = max(lo, 300.0)
        right = min(hi, cap_temperature)
        if lo < cap_temperature < hi:
            knots.append(cap_temperature)
        if left < right:
            # The log derivative ratio is monotone on each side of 3/slope.
            critical = [left, right]
            if left < 3 / slope < right:
                critical.append(3 / slope)
            critical.sort()
            def derivative_ratio(T):
                return math.log(4 * ec / (flux * aage * slope)) + 3 * math.log(T) - slope * (T - 300)
            for start, end in zip(critical, critical[1:]):
                f_start, f_end = (derivative_ratio(start), derivative_ratio(end))
                if f_start * f_end < 0:
                    knots.append(brentq(derivative_ratio, start, end))
    knots.sort()
    T = float('nan')
    stable = False
    for start, end in zip(knots, knots[1:]):
        if f(start) <= 0 <= f(end):
            candidate = brentq(f, start, end, xtol=1e-08)
            if f(candidate + .001) - f(candidate - .001) > 0:
                T, stable = (candidate, True)
                break
    a = alpha(T) if math.isfinite(T) else alpha(hi)
    scatter = min(0.5, p['mirror_scatter0'] + p['mirror_scatter_per_year'] * year * sev)
    R = max(0, 1 - a - p['mirror_transmission'] - scatter)
    # Increase a local multiplicative absorption defect while following the
    # existing stable branch. A feedback fold can be reached before the design
    # temperature limit. The scalar diagnostic is local, with geometry fixed.
    threshold_temperature = hi
    threshold_type = 'temperature_limit'
    if stable and slope > 0 and aage < .95:
        start = max(T, 300.0)
        end = min(hi, 300 + min(50, math.log(0.95 / aage)) / slope)
        if start < end:
            def gain_derivative(Tlocal):
                cooling = ec * (Tlocal ** 4 - p['mirror_background_K'] ** 4) - p['mirror_aux_W_m2']
                return 4 * ec * Tlocal ** 3 - slope * cooling
            if gain_derivative(start) <= 0:
                threshold_temperature = start
                threshold_type = 'thermal_fold'
            elif gain_derivative(end) < 0:
                threshold_temperature = brentq(gain_derivative, start, end)
                threshold_type = 'thermal_fold'
    cooling_at_limit = ec * (threshold_temperature**4 - p['mirror_background_K']**4) - p['mirror_aux_W_m2']
    gain = cooling_at_limit / (flux * alpha(threshold_temperature)) if stable else float('nan')
    return dict(
        alpha=a, temperature_K=T, reflectance=R, scatter=scatter,
        stable=stable, optical_pass=a <= p['mirror_alpha_limit'],
        hotspot_absorption_multiplier_to_limit=gain,
        hotspot_limit_temperature_K=threshold_temperature,
        hotspot_limit_type=threshold_type,
    )



def materials(p: dict, year: float) -> dict:
    s = year * p['age_severity']
    dPV=ageing_rate(p['pv_age_rate_per_year'],p['pv_temperature_K'],p['pv_age_ref_K'],p['pv_age_Ea_eV'])*s
    dL=ageing_rate(p['laser_age_rate_per_year'],p['laser_temperature_K'],p['laser_age_ref_K'],p['laser_age_Ea_eV'])*s
    dN=ageing_rate(p['nonlinear_age_rate_per_year'],p['nonlinear_temperature_K'],p['nonlinear_age_ref_K'],p['nonlinear_age_Ea_eV'])*s
    epv=p['pv_eta_ref']*math.exp(-p['pv_eta_slope_per_K']*(p['pv_temperature_K']-p['pv_eta_ref_K'])-dPV)
    lref = p['laser_eta_ref_1130'] if p['wavelength_nm'] == 565 else p['laser_eta_ref_1000']
    el=lref*math.exp(-p['laser_eta_slope_per_K']*(p['laser_temperature_K']-p['laser_eta_ref_K'])-dL)
    en = p['nonlinear_efficiency_ref'] * math.exp(-dN) if p['wavelength_nm'] == 565 else 1.0
    an = min(0.1, p['nonlinear_absorptance0'] * math.exp(dN)) if p['wavelength_nm'] == 565 else 0.0
    return dict(eta_pv=min(.95,epv),eta_laser=min(.95,el),eta_nonlinear=en,alpha_nonlinear=an,
                eta_shape=p['beam_shaping_efficiency0']*math.exp(-p['beam_shape_age_per_year']*s),
                hp_phi=p['hp_second_law_fraction']*math.exp(-p['hp_age_rate_per_year']*s),
                epsilon=p['radiator_emissivity0']*math.exp(-p['radiator_emissivity_age_per_year']*s),
                remaining_area_fraction=math.exp(-p['radiator_area_loss_per_year']*s),
                damage_pv=dPV,damage_laser=dL,damage_nonlinear=dN)


def inv_cop(p: dict, Tsource: float, Tr: float, phi: float) -> float:
    """Input work per removed heat; cooling COP, not heating COP.
    Passive conduction is allowed only when the source is sufficiently warmer.
    A two-approach-temperature condition is retained on both operating branches.
    """
    Tc = Tsource - p['hp_cold_approach_K']
    Th = Tr + p['hp_hot_approach_K']
    if Tc<=0:
        raise ValueError('Nonphysical evaporator temperature')
    return max(0.0, Th - Tc) / (phi * Tc)


def flow(p: dict, year: float, Tr: float, pre: tuple | None=None) -> dict:
    m, d = pre if pre else (mirror(p, year), materials(p, year))
    pin = p['captured_W'] * p['geometric_capture'] * m['reflectance']
    solar = p['direct_receiver_solar_heat_W']
    epv, el, en, an = (d['eta_pv'], d['eta_laser'], d['eta_nonlinear'], d['alpha_nonlinear'])
    raw = epv * pin
    bus = p['dc_efficiency'] * raw
    net = p['network_electric_fraction'] * bus
    qpv = (1 - epv) * pin + solar
    # Network allocation: local heat and explicitly exported service energy.
    # Logistics verifies both input electricity AND useful kinetic/potential energy.
    service = (1 - p['network_local_heat_fraction']) * net
    qaux = (1 - p['dc_efficiency']) * raw + p['network_local_heat_fraction'] * net
    ip = inv_cop(p, p['pv_temperature_K'], Tr, d['hp_phi'])
    ia = inv_cop(p, p['aux_temperature_K'], Tr, d['hp_phi'])
    il = inv_cop(p, p['laser_temperature_K'], Tr, d['hp_phi'])
    inn = inv_cop(p, p['nonlinear_temperature_K'], Tr, d['hp_phi'])
    io = inv_cop(p, p['nonlinear_temperature_K'], Tr, d['hp_phi'])
    wp = qpv * ip
    wa = qaux * ia
    available = bus - net - wp - wa
    factor = 1 + (1 - el) * il + el * an * inn + el * en * p['beam_shaping_absorptance'] * io
    drive = available / factor
    good = drive >= 0 and m['stable'] and (en + an <= 1)
    # Keep signed residuals for infeasible points, but never report negative light as production.
    drive = max(0.0, drive)
    fundamental = el * drive
    target = en * fundamental
    side = (1 - en - an) * fundamental
    ql = (1 - el) * drive
    qn = an * fundamental
    qo = p['beam_shaping_absorptance'] * target
    wl = ql * il
    wn = qn * inn
    wo = qo * io
    launch = d['eta_shape'] * target
    escape = (1 - d['eta_shape'] - p['beam_shaping_absorptance']) * target
    delivered = p['downstream_link_efficiency'] * launch
    work = wp + wa + wl + wn + wo
    qhot = qpv + qaux + ql + qn + qo + work
    # Direct parasitic radiation incident on the radiator is accounted separately
    # in the radiator area equation, not injected here.
    residual = pin + solar - (qhot + launch + side + escape + service)
    er = bus - (net + drive + work)
    return dict(year=year,radiator_K=Tr,received_W=pin,delivered_W=delivered,
       launched_target_W=launch,fundamental_W=fundamental,side_IR_W=side,
       shaping_escape_W=escape,link_loss_W=launch-delivered,
       pv_gross_electric_W=raw,dc_electric_W=bus,network_reserved_W=net,network_service_export_W=service,
       laser_drive_W=drive,hp_electric_W=work,hp_PV_W=wp,hp_aux_W=wa,
       hp_laser_W=wl,hp_nonlinear_W=wn,hp_shaping_W=wo,
       Q_PV_W=qpv,Q_aux_W=qaux,Q_laser_W=ql,Q_nonlinear_W=qn,Q_shaping_W=qo,Q_hot_W=qhot,
       inverse_COP_PV=ip,inverse_COP_laser=il,inverse_COP_aux=ia,
       power_margin_before_laser_W=available,
       energy_residual_relative=residual/(pin+solar),electric_residual_relative=er/max(bus,1),
       power_possible=good,mirror_alpha=m['alpha'],mirror_temperature_K=m['temperature_K'],
       mirror_pass=m['optical_pass'] and m['stable'],hotspot_margin=m['hotspot_absorption_multiplier_to_limit'],
       **d)


def radiator_flux(p: dict, d: dict, Tr: float) -> float:
    """Net outward flux per installed emitting m², with emissivity/area damage."""
    return d['remaining_area_fraction']*(d['epsilon']*p['radiator_cold_view']*SIGMA*
           (Tr**4-p['radiator_background_K']**4)-p['radiator_solar_parasitic_W_m2'])


def logistics(p: dict, mass: float) -> dict:
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError('Network stock mass must be positive and finite')
    delivery_year = mass * p['maintenance_fraction'] / p['maintenance_period_years']
    dm = delivery_year / YEAR
    mfar = min(mass, p['far_network_mass_kg'])
    def channel(mstock, v, u):
        rate = mstock * p['maintenance_fraction'] / p['maintenance_period_years'] / YEAR
        beta = v / C
        be = u / C
        R = math.exp(math.atanh(beta) / be)
        usable = 1 / R - p['delivery_special_loss_fraction']
        if usable<=0:
            raise ValueError('No usable cargo after deceleration and special loss')
        wet = rate / usable
        prop = wet * (1 - 1 / R)
        special = wet * p['delivery_special_loss_fraction']
        gamma_e = 1 / math.sqrt(1 - be * be)
        gamma_v = 1 / math.sqrt(1 - beta * beta)
        return dict(wet=wet,prop=prop,special=special,R=R,gross_factor=1/usable,
          brake=(gamma_e-1)*prop*C*C/p['delivery_drive_efficiency'],
          launch=(gamma_v-1)*wet*C*C/p['delivery_launch_efficiency'])
    inner = channel(mass - mfar, p['delivery_terminal_speed_m_s'], p['delivery_exhaust_speed_m_s'])
    far = channel(mfar, p['far_terminal_speed_m_s'], p['far_exhaust_speed_m_s'])
    wet = inner['wet'] + far['wet']
    prop = inner['prop'] + far['prop']
    special = inner['special'] + far['special']
    pbrake = inner['brake'] + far['brake']
    plaunch = inner['launch'] + far['launch']
    # New heavy elements are only a specified fraction of NET incoming material;
    # recycled old hardware is not silently counted as newly extracted metal.
    metal_rate = p['fresh_heavy_fraction_of_net_delivery'] * dm
    gross = max(wet, metal_rate / p['stellar_heavy_fraction'])
    # Gross throughput for metals includes any matter returned to the star.
    # Secular withdrawal counts delivered cargo, losses and compensation exhaust.
    compensation_rate = p['compensation_reserve_solar'] * MS / (p['resource_horizon_years'] * YEAR)
    plift_transport = G * MS / RS * gross / p['starlift_efficiency']
    plift_compensation = G * MS / RS * compensation_rate / p['starlift_efficiency']
    plift = plift_transport + plift_compensation
    horizon = p['resource_horizon_years'] * YEAR
    new = dm * horizon
    lost = (prop + special) * horizon
    comp = p['compensation_reserve_solar'] * MS
    metal = new * p['fresh_heavy_fraction_of_net_delivery'] + mass * p['initial_hardware_heavy_fraction']
    return dict(network_mass_kg=mass,net_delivery_kg_year=delivery_year,
       delivery_mass_ratio=inner['R'],far_delivery_mass_ratio=far['R'],
       delivery_gross_factor=wet/dm,inner_delivery_gross_factor=inner['gross_factor'],
       far_delivery_gross_factor=far['gross_factor'],
       replacement_solar=new/MS,transport_extra_solar=lost/MS,
       compensation_reserve_solar=comp/MS,initial_build_solar=mass/MS,
       total_withdrawal_solar=(new+lost+comp+mass)/MS,
       fresh_heavy_demand_solar=metal/MS,
       heavy_inventory_fraction_used=metal/(p['stellar_heavy_fraction']*MS),
       terminal_braking_electric_W=pbrake,launch_electric_W=plaunch,
       far_transport_electric_W=far['brake']+far['launch'],
       lifting_electric_W=plift,
       transport_lifting_electric_W=plift_transport,
       compensation_lifting_electric_W=plift_compensation,
       compensation_mass_flow_kg_s=compensation_rate,
       operations_required_W=pbrake+plaunch+plift+p['compensation_electric_W']+p['other_operations_W'],
       mechanical_service_required_W=pbrake*p['delivery_drive_efficiency']+plaunch*p['delivery_launch_efficiency']+plift*p['starlift_efficiency']+p['compensation_electric_W']*.5,
       gross_lift_to_net_withdrawal_factor=gross/wet,
       fresh_heavy_fraction_limit=max(0,p['stellar_heavy_fraction']*MS-mass*p['initial_hardware_heavy_fraction'])/max(new,1))


def size_design(p: dict, years: list | None=None) -> dict:
    """Size one fixed hardware set for the entire requested unreconditioned life.
    Radiator area is the maximum required across time, never resized for free.
    This is a conservative rated-temperature screen
    actual Tr(t) is solved later.
    """
    years = years if years is not None else list(np.linspace(0, p['design_life_years'], 6))
    states = [flow(p, float(t), p['radiator_design_K']) for t in years]
    if any(not s['power_possible'] for s in states):
        return {'feasible':False,'reason':'heat_pump_electric_deficit','wavelength_nm':p['wavelength_nm']}
    fluxes = [radiator_flux(p, s, p['radiator_design_K']) for s in states]
    if min(fluxes)<=0:
        return {'feasible':False,'reason':'radiator_flux_nonpositive','wavelength_nm':p['wavelength_nm']}
    area = max((s['Q_hot_W'] / f for s, f in zip(states, fluxes))) * p['radiator_area_margin']
    wcap = max((s['hp_electric_W'] for s in states)) * p['hp_capacity_margin']
    mhp = wcap / p['hp_specific_input_W_kg']
    fixed = p['primary_mass_kg'] + p['receiver_area_m2'] * p['receiver_kg_m2'] + p['other_network_mass_kg']
    mr = area * p['radiator_kg_m2']
    mass = fixed + mr + mhp
    log = logistics(p, mass)
    pmin = min((s['delivered_W'] for s in states))
    nmin = min((s['network_reserved_W'] for s in states))
    shell = 4 * math.pi * (p['receiver_AU'] * AU) ** 2
    checks=dict(power=pmin>=p['required_delivered_W'],
                optics=all(s['mirror_pass'] for s in states),
                mass=log['total_withdrawal_solar']<=p['star_mass_fraction_allowance'],
                operations=nmin>=log['operations_required_W'] and (1-p['network_local_heat_fraction'])*nmin>=log['mechanical_service_required_W'],
                metals=log['heavy_inventory_fraction_used']<=1,
                geometry=area/shell<=p['max_radiator_area_fraction_shell'])
    # Invert fixed logistics to an allowable stock mass at the specified horizon.
    krep = p['maintenance_fraction'] / p['maintenance_period_years'] * p['resource_horizon_years']
    coeff = krep * log['inner_delivery_gross_factor'] + 1
    far_extra=krep*p['far_network_mass_kg']*(log['far_delivery_gross_factor']-log['inner_delivery_gross_factor'])
    allowance = (p['star_mass_fraction_allowance'] - p['compensation_reserve_solar']) * MS
    far_only_cap = allowance / (krep * log['far_delivery_gross_factor'] + 1)
    if far_only_cap <= p['far_network_mass_kg']:
        mcap = far_only_cap
    else:
        mcap = (allowance - far_extra) / coeff
    return dict(feasible=all(checks.values()),reason='pass' if all(checks.values()) else '+'.join(k for k,v in checks.items() if not v),
       checks=checks,wavelength_nm=p['wavelength_nm'],
       radiator_area_m2=area,radiator_area_fraction_shell=area/shell,
       radiator_mass_kg=mr,hp_mass_kg=mhp,hp_input_capacity_W=wcap,
       fixed_mass_kg=fixed,min_delivered_screen_W=pmin,min_network_reserved_W=nmin,
       radiator_areal_mass_limit_kg_m2=(mcap-fixed-mhp)/area,
       heat_pump_specific_input_min_W_kg=wcap/max(1,mcap-fixed-mr),
       network_stock_mass_limit_kg=mcap,
       max_energy_residual=max(abs(s['energy_residual_relative']) for s in states),
       rated_states=states,**log)


def equilibrium(p: dict, design: dict, year: float) -> dict:
    pre = (mirror(p, year), materials(p, year))
    area = design['radiator_area_m2']
    def res(T):
        s = flow(p, year, T, pre)
        return radiator_flux(p, s, T) * area - s['Q_hot_W']
    # Lowest crossing is the stable equilibrium for this reduced control law.
    grid = np.linspace(max(100, p['radiator_background_K'] + 1), p['radiator_max_K'], 100)
    old = grid[0]
    fo = res(old)
    root = None
    for x in grid[1:]:
        fx = res(x)
        if fo<=0<=fx:
            root = brentq(res, old, x, xtol=1e-07)
            break
        old = x
        fo = fx
    if root is None:
        return dict(year=year, status='no_stable_thermal_root', pass_all=False)
    s = flow(p, year, root, pre)
    derivative = (res(root + 0.01) - res(root - 0.01)) / 0.02
    passes={'power':s['delivered_W']>=p['required_delivered_W'],
            'electric':s['power_possible'], 'mirror':s['mirror_pass'],
            'pump_capacity':s['hp_electric_W']<=design['hp_input_capacity_W'],
            'operations':s['network_reserved_W']>=design['operations_required_W'] and s['network_service_export_W']>=design['mechanical_service_required_W'],
            'thermal_stability':derivative>0}
    return dict(**s,thermal_stability_W_K=derivative,
                net_radiator_balance_relative=res(root)/max(s['Q_hot_W'],1),
                hp_capacity_fraction=s['hp_electric_W']/design['hp_input_capacity_W'],
                status='pass' if all(passes.values()) else '+'.join(k for k,v in passes.items() if not v),
                pass_all=all(passes.values()))


def export_json(path: Path, obj: Any) -> None:
    def clean(x):
        if isinstance(x,dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x,(list,tuple)):
            return [clean(v) for v in x]
        if isinstance(x,np.generic):
            return clean(x.item())
        if isinstance(x,float) and not math.isfinite(x):
            return None
        return x
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def export_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys((k for r in rows for k in r if not isinstance(r[k], (dict, list)))))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k:row.get(k,'') for k in keys})


def run_scan(out: Path) -> list:
    rows = []
    # Full factorial; no inference of a probability distribution for unknown technologies.
    axes=itertools.product([565,1000],range(420,601,20),[320,350,380],
                           range(420,641,20),[.3,.5,.8,1.0],[.45,.60,.75])
    for wave,tp,tl,tr,mu,phi in axes:
        p=merged(dict(wavelength_nm=wave,pv_temperature_K=tp,laser_temperature_K=tl,
                      radiator_design_K=tr,radiator_kg_m2=mu,hp_second_law_fraction=phi))
        r = size_design(p, years=[0, 40, 100])
        r.update(pv_temperature_K=tp,laser_temperature_K=tl,radiator_design_K=tr,
                 radiator_kg_m2=mu,hp_second_law_fraction=phi)
        r.pop('rated_states',None)
        r.pop('checks',None)
        rows.append(r)
    export_csv(out/'design_scan.csv',rows)
    export_json(out/'scan_counts.json',dict(total=len(rows),feasible=sum(r['feasible'] for r in rows),
       by_wavelength={str(w):sum(r['feasible'] and r['wavelength_nm']==w for r in rows) for w in [565,1000]}))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path)
    ap.add_argument('--out',type=Path,default=BASE/'results')
    ap.add_argument('--scan',action='store_true')
    ap.add_argument('--years',type=float,default=160)
    ap.add_argument('--step-years',type=float,default=1)
    a = ap.parse_args()
    if a.years < 0 or a.step_years <= 0:
        ap.error('years must be nonnegative and step-years must be positive')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.scan:
        rows = run_scan(a.out)
        print(f"Scanned {len(rows)}, conditional feasible {sum(r['feasible'] for r in rows)}")
    if a.config or not a.scan:
        p = merged(json.loads((a.config or BASE / 'rawdata/configs/baseline_565.json').read_text(encoding='utf-8')))
        d = size_design(p)
        export_json(a.out/'parameters_used.json',p)
        export_json(a.out/'design.json',d)
        print(json.dumps({k:v for k,v in d.items() if k!='rated_states'},indent=2))
        if 'radiator_area_m2' in d:
            curve=[equilibrium(p,d,float(t)) for t in np.arange(0,a.years+a.step_years*0.001,a.step_years)]
            export_csv(a.out/'lifetime.csv',curve)
            fails = [r for r in curve if not r['pass_all']]
            export_json(a.out/'life_summary.json',dict(first_failed_sample_year=fails[0]['year'] if fails else None,
                  failure_kind=fails[0]['status'] if fails else 'not reached',sample_step_years=a.step_years))

if __name__=='__main__':
    main()
