#!/usr/bin/env python3
"""Yuli Dyson Swarm v2 optical kernel, inherited from v0.4. Reproducible optical/thermal/mass trade study.

Exact: 3-D reflection and ray-plane intersections for a finite solar disk.
Reduced: an infinitesimally thin near-Sun mosaic, large planar receiver fields,
         analytic local parallel-louver clearance, lumped thermal balance.
Bounding only: afocal expansion comparator; it is NOT a constructed telescope.
Uncalibrated: material absorptance, annual ageing and conversion efficiencies.
No orbit integration, global structures, wave optics, spectral coating solver.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import qmc

AU = 149597870700.0
RS = 695700000.0
LS = 3.828e+26
C = 299792458.0
SIGMA = 5.670374419e-08
MS = 1.98847e+30
YEAR = 365.25 * 86400
ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    'version': '2.0.0-optics',
    'equation_version': '0.4-math-1',
    'required_delivered_W': 1e+24,
    'solar_luminosity_W': LS,
    'solar_radius_m': RS,
    'collector_radius_AU': 0.05,
    'receiver_radius_AU': 1.0,
    'captured_power_W': 1e+26,
    'field_count': 8,
    'field_aperture_radius_AU': 0.09,
    'receiver_tile_pitch_km': 100.0,
    'receiver_active_fill': 0.98,
    'target_turn_deg': 60.0,
    'min_turn_deg': 30.0,
    'max_turn_deg': 78.0,
    'limb_darkening': 0.0,
    'slope_rms_per_axis_rad': 0.0001,
    'absorptance_initial': 1e-05,
    'absorptance_EOL_limit': 3e-05,
    'transmission': 0.005,
    'non_target_scatter': 0.001,
    'conversion_efficiency': 0.15,
    'laser_shaping_efficiency': 0.85,
    'post_shaping_network_reserve': 0.1,
    'primary_mass_per_real_m2': 5.0,
    'receiver_mass_per_m2': 2.0,
    'radiator_mass_per_emitting_m2': 0.5,
    'other_network_mass_kg': 5e+21,
    'radiator_K': 500.0,
    'radiator_emissivity': 0.8,
    'radiator_cold_view': 0.8,
    'receiver_direct_solar_absorptance': 0.9,
    'collector_availability': 0.9,
    'louver_longitudinal_fill': 0.9,
    'mirror_IR_emissivity_per_face': 0.02,
    'mirror_cold_view_per_face': 0.45,
    'mirror_background_K': 80.0,
    'mirror_aux_W_per_real_m2': 1.0,
    'mirror_lifetime_design_limit_K': 450.0,
    'maintenance_fraction': 0.1,
    'maintenance_period_years': 40.0,
    'study_horizon_years': 10000000000.0,
    'total_mass_loss_allowance_solar': 0.5,
    'compensation_exhaust_beta': 0.01,
    'propulsive_efficiency': 0.5,
    'rays_log2': 20,
    'seed': 20261108,
    'note': 'Requirements/engineering hypotheses, not validated material properties.',
}

def validate(p):
    positive=['solar_luminosity_W','solar_radius_m','collector_radius_AU','receiver_radius_AU',
              'captured_power_W','field_aperture_radius_AU','receiver_tile_pitch_km',
              'primary_mass_per_real_m2','receiver_mass_per_m2','radiator_mass_per_emitting_m2',
              'radiator_K','mirror_background_K','study_horizon_years']
    for key in positive:
        if not np.isfinite(p[key]) or p[key]<=0:
            raise ValueError(f'{key} must be positive and finite')
    fractions=['receiver_active_fill','absorptance_initial','absorptance_EOL_limit','collector_availability',
               'louver_longitudinal_fill','radiator_emissivity','radiator_cold_view','conversion_efficiency',
               'laser_shaping_efficiency','propulsive_efficiency']
    for key in fractions:
        if not 0<p[key]<=1:
            raise ValueError(f'{key} must be in (0,1]')
    if p['transmission']<0 or p['non_target_scatter']<0 or p['transmission']+p['non_target_scatter']+p['absorptance_EOL_limit']>=1:
        raise ValueError('Absorption + transmission + non-target scatter must remain below 1')
    if not p['receiver_radius_AU']>p['collector_radius_AU']>p['solar_radius_m']/AU:
        raise ValueError('Require solar surface < collector < receiver radius')
    if not 0<p['captured_power_W']<p['solar_luminosity_W']:
        raise ValueError('Captured power must be below stellar luminosity')
    if not 0<p['min_turn_deg']<p['max_turn_deg']<90:
        raise ValueError('Require 0 < min turn < max turn < 90')
    if not 0<=p['limb_darkening']<=1 or not 0<p['compensation_exhaust_beta']<1:
        raise ValueError('Invalid limb or exhaust parameter')
    if not 10<=int(p['rays_log2'])<=22:
        raise ValueError('rays_log2 must be between 10 and 22')
    if int(p['field_count'])<2:
        raise ValueError('At least two receiving fields required')
    if p['maintenance_fraction']!=.1 or p['maintenance_period_years']!=40:
        raise ValueError('The requested fixed logistics requirement is 10% per 40 years')

def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)

def basis(u):
    a = np.zeros_like(u)
    a[:, 2] = 1
    a[np.abs(u[:, 2]) > 0.9] = [0, 1, 0]
    x = unit(np.cross(a, u))
    return (x, np.cross(u, x))

def targets(k):
    if k==2:
        return np.array([[0.0, 0, 1], [0, 0, -1.0]])
    if k==4:
        return unit(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]))
    if k==6:
        return np.r_[np.eye(3), -np.eye(3)]
    if k==8:
        return unit(np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]], dtype=float))
    if k==12:
        g = (1 + np.sqrt(5)) / 2
        return unit(np.array([(0,a,b*g) for a in [-1,1] for b in [-1,1]]+[(a,b*g,0) for a in [-1,1] for b in [-1,1]]+[(b*g,0,a) for a in [-1,1] for b in [-1,1]],dtype=float))
    j = np.arange(k)
    z = 1 - 2 * (j + 0.5) / k
    a = j * np.pi * (3 - np.sqrt(5))
    return np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]).T

def trace(p, log2=None, seed=None):
    """Weighted Sobol quadrature. Each sample is an incident solar ray at a mirror.
    Sampling directions uniformly in the projected apparent solar disk yields
    cos(theta) dOmega. The tilted-mirror projected-area factor is retained.
    Solar limb coefficient is an optional test scenario, not a spectral fit.
    """
    if 'receiver_direction_vectors' in p:
        directions = np.asarray(p['receiver_direction_vectors'], dtype=float)
        if directions.shape != (p['field_count'], 3) or not np.isfinite(directions).all():
            raise ValueError('Receiver direction array must have shape (field_count, 3)')
        if np.any(np.linalg.norm(directions, axis=1) == 0):
            raise ValueError('Receiver direction vectors must have nonzero length')
    nlog = p['rays_log2'] if log2 is None else log2
    if not isinstance(nlog, (int, np.integer)) or not 10 <= nlog <= 22:
        raise ValueError('Ray exponent must be an integer from 10 through 22')
    z = qmc.Sobol(6, scramble=True, seed=p['seed'] if seed is None else seed).random_base2(nlog)
    uz = 2 * z[:, 0] - 1
    az = 2 * np.pi * z[:, 1]
    u = np.array([np.sqrt(1 - uz * uz) * np.cos(az), np.sqrt(1 - uz * uz) * np.sin(az), uz]).T
    r = p['collector_radius_AU'] * AU
    R = p['receiver_radius_AU'] * AU
    s = p['solar_radius_m'] / r
    theta = np.arcsin(s)
    ts=unit(np.array(p['receiver_direction_vectors'],dtype=float)) if 'receiver_direction_vectors' in p else targets(p['field_count'])
    dots = u @ ts.T
    L = np.sqrt(R * R + r * r - 2 * R * r * dots)
    ds = np.arccos(np.clip((R * dots - r) / L, -1, 1))
    good = (ds >= np.deg2rad(p['min_turn_deg'])) & (ds <= np.deg2rad(p['max_turn_deg']))
    cost = np.abs(ds - np.deg2rad(p['target_turn_deg']))
    cost[~good] = 100.0
    ix = np.argmin(cost, axis=1)
    mask = cost[np.arange(len(u)), ix] < 99
    if not mask.any():
        raise ValueError('No mirror directions satisfy the requested turn bounds')
    fraction = mask.mean()
    Ntotal = len(u)
    u = u[mask]
    z = z[mask]
    ix = ix[mask]
    pos = r * u
    tc = ts[ix]
    d0 = unit(R * tc - pos)
    n0 = unit(u - d0)
    ci = np.sum(u * n0, axis=1)
    inc = np.arccos(np.clip(ci, -1, 1))
    # Local exact 2-D infinite parallel-slat clearance at solar rim.
    # Both incident shadow and post-reflection shadow are checked separately.
    cap_in = np.cos(inc) * np.cos(theta) / np.cos(inc - theta)
    cap_out = cap_in - 2 * np.cos(inc) ** 2
    cap = np.maximum(0, np.minimum(cap_in, cap_out))
    cap_global = cap.sum() / Ntotal
    if cap_global <= 0:
        raise ValueError('Finite-source louver clearance leaves no usable collecting area')
    a1, a2 = basis(u)
    rad = np.sqrt(z[:, 2]) * s
    phi = 2 * np.pi * z[:, 3]
    ki=u*np.sqrt(1-rad*rad)[:,None]+a1*(rad*np.cos(phi))[:,None]+a2*(rad*np.sin(phi))[:,None]
    n = n0.copy()
    slope = p['slope_rms_per_axis_rad']
    if slope:
        n1, n2 = basis(n0)
        g = np.sqrt(-2 * np.log(np.maximum(z[:, 4], 1e-15)))
        ph = 2 * np.pi * z[:, 5]
        n = unit(n0 + slope * g[:, None] * (np.cos(ph)[:, None] * n1 + np.sin(ph)[:, None] * n2))
    ld = p['limb_darkening']
    brightness = (1 - ld + ld * np.sqrt(1 - z[:, 2])) / (1 - ld / 3)
    # Physical hardware density is proportional to local safe louver fill.
    w = cap * brightness * np.sum(ki * n, axis=1) / (ci * np.sum(ki * u, axis=1))
    ko = ki - 2 * np.sum(ki * n, axis=1)[:, None] * n
    distance = (R - np.sum(pos * tc, axis=1)) / np.sum(ko * tc, axis=1)
    hit = pos + distance[:, None] * ko - R * tc
    rho = np.linalg.norm(hit, axis=1)
    ex, ey = basis(tc)
    xx = np.sum(hit * ex, axis=1)
    yy = np.sum(hit * ey, axis=1)
    out_radial = np.sum(ko * u, axis=1)
    momentum = np.linalg.norm(ki - ko, axis=1)
    area_ratio = float(np.sum(cap / ci) / np.sum(cap))
    order = np.argsort(rho)
    cdf = np.cumsum(w[order]) / np.sum(w)
    quant = {str(q): float(np.interp(q, cdf, rho[order])) for q in [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]}
    fc = p['captured_power_W'] / p['solar_luminosity_W']
    fill_fraction = fc / (cap_global * p['collector_availability'] * p['louver_longitudinal_fill'])
    return dict(rho=rho,weights=w,field=ix,x=xx,y=yy,ci=ci,
                delta_deg=180-2*np.rad2deg(inc),
                eligible_sky_fraction=float(fraction),
                max_louver_coverage=float(cap_global),louver_fill_utilization=float(fill_fraction),
                mirror_real_to_projected=area_ratio,quantiles_m=quant,
                any_inward_power_fraction=float(w[out_radial<=0].sum()/w.sum()),
                force_norm_per_P_over_c=float(np.average(momentum,weights=w)),
                ray_count=Ntotal,eligible_ray_count=len(w),
                reflection_norm_error=float(np.max(np.abs(np.linalg.norm(ko,axis=1)-1))),
                receiver_tile_pitch_m=p['receiver_tile_pitch_km']*1000.,receiver_active_fill=p['receiver_active_fill'],
                weight_sum=float(w.sum()))

def receiver_mask(d, b_m):
    pitch = d['receiver_tile_pitch_m']
    half = pitch * math.sqrt(d['receiver_active_fill']) / 2
    xx = (d['x'] + pitch / 2) % pitch - pitch / 2
    yy = (d['y'] + pitch / 2) % pitch - pitch / 2
    return (d['rho'] <= b_m) & (np.abs(xx) <= half) & (np.abs(yy) <= half)

def receiver_capture(d, b_m):
    return float(d['weights'][receiver_mask(d, b_m)].sum() / d['weights'].sum())

def budget(p, d, b_AU=None):
    b = (p['field_aperture_radius_AU'] if b_AU is None else b_AU) * AU
    F = p['solar_luminosity_W'] / (4 * np.pi * (p['collector_radius_AU'] * AU) ** 2)
    Aproj = p['captured_power_W'] / F
    Areal_active = Aproj * d['mirror_real_to_projected']
    # Duty reserve for excluded pointing regions is an explicit provision,
    # not a propagated orbital availability prediction.
    Areal_inst = Areal_active / (p['collector_availability'] * d['eligible_sky_fraction'])
    Arec = p['field_count'] * np.pi * b * b
    geom = receiver_capture(d, b)
    spec = 1 - p['absorptance_initial'] - p['transmission'] - p['non_target_scatter']
    Pin = p['captured_power_W']
    Pr = Pin * spec * geom
    eta = p['conversion_efficiency'] * p['laser_shaping_efficiency']
    out = Pr * eta
    user = out * (1 - p['post_shaping_network_reserve'])
    # Direct solar irradiation is conservatively counted as heat, not credit.
    direct=p['receiver_direct_solar_absorptance']*p['solar_luminosity_W']/(4*np.pi*(p['receiver_radius_AU']*AU)**2)*Arec
    Qconv = Pr * (1 - eta)
    Q = Qconv + direct
    qrad = p['radiator_emissivity'] * p['radiator_cold_view'] * SIGMA * p['radiator_K'] ** 4
    Arad = Q / qrad
    Mpri = Areal_inst * p['primary_mass_per_real_m2']
    Mrec = Arec * p['receiver_mass_per_m2']
    Mrad = Arad * p['radiator_mass_per_emitting_m2']
    Mtotal = Mpri + Mrec + Mrad + p['other_network_mass_kg']
    repl = Mtotal * p['maintenance_fraction'] / p['maintenance_period_years'] * p['study_horizon_years']
    # Conservative reserve: cancel magnitudes of ALL primary photon forces,
    # even though the steady radial part can be carried by an orbital change.
    force = d['force_norm_per_P_over_c'] * Pin / C
    beta = p['compensation_exhaust_beta']
    gamma = 1 / np.sqrt(1 - beta * beta)
    mdot = force / (gamma * beta * C)
    mprop = mdot * p['study_horizon_years'] * YEAR
    pprop = (gamma - 1) * mdot * C * C / p['propulsive_efficiency']
    cap=(p['total_mass_loss_allowance_solar']*MS-mprop)/(p['maintenance_fraction']/p['maintenance_period_years']*p['study_horizon_years'])
    rad_sigma_max = (cap - Mpri - Mrec - p['other_network_mass_kg']) / Arad
    return dict(receiver_geometric_capture=geom,
                disk_only_capture=float(d['weights'][d['rho']<=b].sum()/d['weights'].sum()),
                primary_specular_fraction=spec,
                useful_laser_W=out,post_reserve_laser_W=user,received_W=Pr,
                optics_absorbed_W=Pin*p['absorptance_initial'],transmitted_W=Pin*p['transmission'],
                scattered_W=Pin*p['non_target_scatter'],geometric_spill_W=Pin*spec*(1-geom),
                receiver_area_m2=Arec,receiver_mean_irradiance_W_m2=Pr/Arec,
                receiver_direct_solar_heat_W=direct,converter_heat_W=Qconv,
                radiator_heat_W=Q,radiator_area_m2=Arad,
                primary_active_real_area_m2=Areal_active,primary_installed_real_area_m2=Areal_inst,
                primary_projected_area_m2=Aproj,
                primary_mass_kg=Mpri,receiver_mass_kg=Mrec,radiator_mass_kg=Mrad,
                other_mass_kg=p['other_network_mass_kg'],total_mass_kg=Mtotal,
                replacement_10Gyr_solar=repl/MS,force_compensation_reserve_solar=mprop/MS,
                compensation_power_W=pprop,total_model_depletion_solar=(repl+mprop)/MS,
                radiator_areal_mass_max_kg_m2=rad_sigma_max,
                louver_fill_utilization=d['louver_fill_utilization'],
                louver_feasible=d['louver_fill_utilization']<=1,
                output_requirement_met=user>=p.get('required_delivered_W', 1e24),
                material_mass_allowance_met=(repl+mprop)<=p['total_mass_loss_allowance_solar']*MS)

def write_csv(path, rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def json_out(path, obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')

def thermal(p, d):
    F = p['solar_luminosity_W'] / (4 * np.pi * (p['collector_radius_AU'] * AU) ** 2)
    # Upper-incidence primary pixel; no credit for remote heat pipes or pumps.
    ci_max = float(np.max(d['ci']))
    q0 = p['mirror_aux_W_per_real_m2']
    e = 2 * p['mirror_IR_emissivity_per_face'] * p['mirror_cold_view_per_face']
    bg = p['mirror_background_K']
    kmax = math.log(p['absorptance_EOL_limit'] / p['absorptance_initial']) / 100
    rows = []
    for t in range(0,201):
        alpha = p['absorptance_initial'] * np.exp(kmax * t)
        T = (bg ** 4 + (F * ci_max * alpha + q0) / (e * SIGMA)) ** 0.25
        rows.append(dict(year=t,alpha_scenario=alpha,max_incidence_pixel_temperature_K=T,
                         optical_EOL_limit=p['absorptance_EOL_limit'],optical_pass=alpha<=p['absorptance_EOL_limit']*(1+1e-12)))
    alim = (e * SIGMA * (p['mirror_lifetime_design_limit_K'] ** 4 - bg ** 4) - q0) / (F * ci_max)
    return rows,dict(max_yearly_log_growth_for_40yr=math.log(3)/40,
                    max_yearly_log_growth_for_100yr=kmax,
                    min_doubling_years_40yr=40/math.log2(3),min_doubling_years_100yr=100/math.log2(3),
                    thermal_alpha_limit_at_design_temperature=alim,
                    requirement='Inverse ageing requirement; no measured material lifetime is claimed.',
                    temperature_K_0=rows[0]['max_incidence_pixel_temperature_K'],
                    temperature_K_40=rows[40]['max_incidence_pixel_temperature_K'],
                    temperature_K_100=rows[100]['max_incidence_pixel_temperature_K'])

def test_clearance(p):
    # Physical line segments in a common cross-section. Enumerate solar angles,
    # all positions along each facet, and neighbours. Not a framework collision test.
    tests = []
    theta = np.arcsin(p['solar_radius_m'] / (p['collector_radius_AU'] * AU))
    for delta in [30,40,50,60,70,78]:
        i = np.deg2rad((180 - delta) / 2)
        n = np.array([np.sin(i), np.cos(i)])
        v = np.array([np.cos(i), -np.sin(i)])
        cap = np.cos(i) * np.cos(theta) / np.cos(i - theta) - 2 * np.cos(i) ** 2
        width=np.cos(i) # unit real mirror length
        pitch = width / (0.99 * cap)
        collision = 0
        for ang in np.linspace(-theta,theta,31):
            ki = np.array([np.sin(ang), np.cos(ang)])
            ko = ki - 2 * np.dot(ki, n) * n
            for u0 in np.linspace(-.5,.5,41):
                src = v * u0
                for ray in [-ki,ko]:
                    for j in [-2,-1,1,2]:
                        center = np.array([j * pitch, 0.0])
                        den = np.dot(ray, n)
                        t = np.dot(center - src, n) / den
                        if t>1e-10:
                            hit = src + t * ray - center
                            if abs(np.dot(hit,v))<.5-1e-9:
                                collision += 1
        tests.append(dict(delta_deg=delta,pitch_over_projected_width=pitch/width,collision_count=collision))
    return tests

def full_study(p, o, d, b):
    """Run the original optical trade grids after the baseline ray trace."""
    summary = {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
    summary['budget'] = b
    conv = []
    for n in [14,16,18,20]:
        for seed in [11,37,101]:
            dd = trace(p, n, seed)
            bb = budget(p, dd)
            conv.append(dict(rays=2**n,seed=seed,capture=bb['receiver_geometric_capture'],q95_AU=dd['quantiles_m']['0.95']/AU,
                             mass_kg=bb['total_mass_kg'],packing_utilization=dd['louver_fill_utilization']))
    write_csv(o/'convergence.csv',conv)
    scan = []
    for k in [2,4,6,8,12,20]:
        for aim in [40,45,50,55,60,65]:
            pp = {**p, 'field_count': k, 'target_turn_deg': aim}
            dd = trace(pp, 16)
            for ra in [.06,.07,.075,.08,.0825,.085,.0875,.09,.0925,.095]:
                bb = budget(pp, dd, ra)
                scan.append(dict(fields=k,target_turn_deg=aim,receiver_aperture_radius_AU=ra,
                                 eligible_sky=dd['eligible_sky_fraction'],mirror_area_ratio=dd['mirror_real_to_projected'],**bb))
    write_csv(o/'design_scan.csv',scan)
    feasible=[r for r in scan if r['louver_feasible'] and r['output_requirement_met'] and r['material_mass_allowance_met'] and r['receiver_geometric_capture']>=.95]
    json_out(o/'lowest_mass_grid_candidate.json',min(feasible,key=lambda x:x['total_mass_kg']) if feasible else {})
    sens = []
    for T in [350,400,450,500,550,600]:
        for mu in [.25,.5,1.,2.]:
            for eta in [.10,.15,.20,.25,.30]:
                pp={**p,'radiator_K':T,'radiator_mass_per_emitting_m2':mu,'conversion_efficiency':eta}
                bb = budget(pp, d)
                sens.append(dict(radiator_K=T,radiator_mass_per_m2=mu,conversion_efficiency=eta,**bb))
    write_csv(o/'mass_thermal_sensitivity.csv',sens)
    beam = []
    alpha = math.asin(p['solar_radius_m'] / (p['collector_radius_AU'] * AU))
    for M in [1,1.25,1.5,2,3,4,8,16]:
        N = 1 if M == 1 else 2
        # Best-case receiving-field areas scale as M^-2. This is a lower-bound
        # comparator with zero aberration, zero telescope vignetting. The added
        # full-size output mirror has the same real/projection factor as primary.
        extra=0 if M==1 else p['primary_mass_per_real_m2']*b['primary_active_real_area_m2']*M*M/p['collector_availability']
        Arec = b['receiver_area_m2'] / M ** 2
        spec = b['primary_specular_fraction'] ** N
        recv = p['captured_power_W'] * spec * b['receiver_geometric_capture']
        eta = p['conversion_efficiency'] * p['laser_shaping_efficiency']
        direct = b['receiver_direct_solar_heat_W'] / M ** 2
        Arad=(recv*(1-eta)+direct)/(p['radiator_emissivity']*p['radiator_cold_view']*SIGMA*p['radiator_K']**4)
        Mtot=b['primary_mass_kg']+extra+Arec*p['receiver_mass_per_m2']+Arad*p['radiator_mass_per_emitting_m2']+p['other_network_mass_kg']
        beam.append(dict(angular_compression=M,minimum_reflections=N,
                         ideal_solar_halfangle_deg=math.degrees(math.asin(math.sin(alpha)/M)),
                         exit_pupil_area_multiple=M*M,added_optics_mass_kg=extra,
                         receiver_area_best_case_m2=Arec,total_mass_best_case_kg=Mtot,
                         finite_field_output_pupil_multiple=(M+2*(M-1)*math.tan(alpha))**2 if M>1 else 1,
                         total_mass_with_first_order_pupil_allowance_kg=Mtot+(extra*((M+2*(M-1)*math.tan(alpha))**2/M**2-1) if M>1 else 0),
                         useful_laser_best_case_W=recv*eta,
                         same_radius_exit_aperture_over_shell=(M*M*b['primary_projected_area_m2'])/(4*np.pi*(p['collector_radius_AU']*AU)**2)))
    write_csv(o/'afocal_best_case_trade.csv',beam)
    temp, tinfo = thermal(p, d)
    write_csv(o/'lifetime_scenario.csv',temp)
    json_out(o/'inverse_lifetime_requirements.json',tinfo)
    clear = test_clearance(p)
    write_csv(o/'local_louver_clearance.csv',clear)
    # Flat-mirror reflection is an orthogonal mapping; aperture power sums close.
    energy=b['optics_absorbed_W']+b['transmitted_W']+b['scattered_W']+b['received_W']+b['geometric_spill_W']
    n = np.array([np.sqrt(3) / 2, 0, 0.5])
    a = unit(np.array([[0.01, 0.02, 1], [-0.03, 0.04, 1.0]]))
    r = a - 2 * (a @ n)[:, None] * n
    tests=dict(ray_direction_norm_error=d['reflection_norm_error'],
               pairwise_angle_dot_error=abs(np.dot(a[0],a[1])-np.dot(r[0],r[1])),
               relative_energy_balance_error=abs(energy/p['captured_power_W']-1),
               outward_primary_fraction=1-d['any_inward_power_fraction'],
               louver_collision_total=sum(x['collision_count'] for x in clear),
               logistics_unchanged=(p['maintenance_fraction']==.1 and p['maintenance_period_years']==40),
               baseline_output_over_1e25=b['post_reserve_laser_W']>=1e25,
               baseline_depletion_under_half_sun=b['total_model_depletion_solar']<=.5)
    assert tests['ray_direction_norm_error']<1e-12
    assert tests['pairwise_angle_dot_error']<1e-12
    assert tests['relative_energy_balance_error']<1e-12
    assert tests['louver_collision_total']==0
    json_out(o/'legacy_comparator_checks.json',tests)
    # Receiver heat-flux histogram, one field, with aperture clipping.
    rad = p['field_aperture_radius_AU'] * AU
    sel = (d['field'] == 0) & receiver_mask(d, rad)
    hist,xe,ye=np.histogram2d(d['x'][sel],d['y'][sel],bins=48,range=[[-rad,rad],[-rad,rad]],weights=d['weights'][sel])
    hist *= p['captured_power_W'] * b['primary_specular_fraction'] / d['weight_sum']
    rows = []
    cell = (2 * rad / 48) ** 2
    for i in range(48):
        for j in range(48):
            rows.append(dict(x_m=(xe[i]+xe[i+1])/2,y_m=(ye[j]+ye[j+1])/2,power_W=float(hist[i,j]),irradiance_W_m2=float(hist[i,j]/cell)))
    write_csv(o/'receiver_0_flux_grid.csv',rows)
    sel = np.arange(0, len(d['rho']), max(1, len(d['rho']) // 10000))
    write_csv(o/'ray_sample.csv',[dict(field=int(d['field'][i]),x_m=d['x'][i],y_m=d['y'][i],weight=d['weights'][i],mirror_turn_deg=d['delta_deg'][i]) for i in sel])
    print(json.dumps(summary,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    print('LIFETIME',json.dumps(tinfo,indent=2))
    print('CHECKS',json.dumps(tests,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))


def orbit_screen(p, orbit_file, epochs=24, log2=16):
    """Propagate prescribed circular centre paths and retrace each sampled epoch."""
    orbit = json.loads(Path(orbit_file).read_text(encoding='utf-8'))
    position = np.asarray(orbit['initial_unit_position'], dtype=float)
    velocity = np.asarray(orbit['initial_unit_velocity'], dtype=float)
    if position.shape != velocity.shape or position.shape != (p["field_count"], 3):
        raise ValueError('Orbit vectors must match field_count')
    if not np.allclose(np.sum(position*velocity, axis=1), 0, atol=1e-6):
        raise ValueError('Circular-orbit position and velocity must be perpendicular')
    rows = []
    for phase in np.arange(epochs) / epochs:
        angle = 2 * np.pi * phase
        direction = position * np.cos(angle) + velocity * np.sin(angle)
        candidate = {**p, 'receiver_direction_vectors': direction.tolist()}
        rays = trace(candidate, log2=log2)
        ledger = budget(candidate, rays)
        rows.append({
            "orbital_phase": float(phase),
            "eligible_sky": rays["eligible_sky_fraction"],
            "packing_utilization": rays["louver_fill_utilization"],
            "capture": ledger["receiver_geometric_capture"],
            "primary_mass_kg": ledger["primary_mass_kg"],
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "rawdata/configs/optics_baseline.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/optics")
    parser.add_argument("--rays-log2", type=int)
    parser.add_argument("--full-study", action="store_true")
    parser.add_argument("--orbit-epochs", type=int, default=0)
    parser.add_argument("--orbit-rays-log2", type=int, default=16)
    parser.add_argument("--orbits", type=Path, default=ROOT / "rawdata/configs/receiver_center_orbits.json")
    args = parser.parse_args()
    if args.orbit_epochs < 0:
        parser.error("orbit-epochs must be nonnegative")
    p = {**DEFAULTS, **json.loads(args.config.read_text(encoding='utf-8'))}
    if args.rays_log2 is not None:
        p['rays_log2'] = args.rays_log2
    validate(p)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_out(out / "parameters_used.json", p)
    rays = trace(p)
    ledger = budget(p, rays)
    summary = {key: value for key, value in rays.items() if not isinstance(value, np.ndarray)}
    summary['budget'] = ledger
    summary["budget_scope"] = (
        "The optical budget retains the v0.4 simplified converter comparator. "
        "Use scientific.model for v2 coupled laser, heat-pump and lifetime closure."
    )
    json_out(out / "baseline_summary.json", summary)
    clearance = test_clearance(p)
    write_csv(out / "local_louver_clearance.csv", clearance)
    components = ["optics_absorbed_W", "transmitted_W", "scattered_W",
                  "received_W", "geometric_spill_W"]
    checks = {
        "reflection_norm_error": rays["reflection_norm_error"],
        "relative_energy_residual": abs(sum(ledger[key] for key in components) / p["captured_power_W"] - 1),
        "local_louver_collisions": sum(row["collision_count"] for row in clearance),
        "inward_power_fraction": rays["any_inward_power_fraction"],
    }
    json_out(out / "checks.json", checks)
    if args.orbit_epochs:
        epochs = orbit_screen(p, args.orbits, args.orbit_epochs, args.orbit_rays_log2)
        write_csv(out / "receiver_center_orbit_screen.csv", epochs)
        json_out(out / "orbit_summary.json", {
            "sampled_epochs": args.orbit_epochs,
            "rays_per_epoch": 2**args.orbit_rays_log2,
            "min_sampled_capture": min(row["capture"] for row in epochs),
            "max_sampled_packing_utilization": max(row["packing_utilization"] for row in epochs),
            "scope": "Prescribed circular field-centre paths and instantaneous ray geometry",
        })
    if args.full_study:
        full_study(p, out, rays, ledger)
    print(json.dumps(summary, indent=2, default=lambda value: value.item()))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
