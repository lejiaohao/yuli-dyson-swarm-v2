"""Write a parameter register for any supplied coupled-model JSON configuration."""
import argparse
import json
from pathlib import Path

from .model import export_csv, merged

ROOT = Path(__file__).resolve().parents[2]
MEANINGS = {
    "captured_W": "Stellar power intercepted by all collectors",
    "required_delivered_W": "Minimum laser power at the user after beam shaping and propagation",
    "collector_AU": "Reference orbital radius of the inner collectors",
    "receiver_AU": "Orbital radius of the receiver field centres",
    "star_L_W": "Stellar luminosity",
    "geometric_capture": "Adopted fraction of reflected light intercepted by active receivers across the sampled orbital epochs",
    "receiver_area_m2": "Total aperture area of the eight fields including gaps",
    "primary_mass_kg": "Installed mass of primary mirrors from the optical geometry",
    "receiver_kg_m2": "Mass of receiver and conversion equipment per unit geometric aperture area",
    "other_network_mass_kg": "Mass allowance for other fixed network equipment",
    "direct_receiver_solar_heat_W": "Additional heat absorbed from direct sunlight at the receivers",
    "mirror_alpha0": "Initial mirror absorptance averaged over the solar spectrum and incidence angles",
    "mirror_alpha_limit": "Maximum allowable mirror absorptance",
    "mirror_transmission": "Transmitted fraction of incident power",
    "mirror_scatter0": "Initial fraction scattered out of the specular beam",
    "mirror_scatter_per_year": "Annual linear increase in the scattered fraction",
    "mirror_log_damage_per_year": "Logarithmic growth rate of absorptance at the reference distance",
    "mirror_alpha_temperature_slope_per_K": "Exponential temperature coefficient of absorptance above 300 K",
    "mirror_emissivity_per_face": "Thermal infrared emissivity of each mirror face",
    "mirror_cold_view_per_face": "Effective view factor to cold space for each mirror face",
    "mirror_incidence_cosine": "Cosine of incidence angle for the mirror heat balance",
    "mirror_aux_W_m2": "Auxiliary heat load per unit mirror surface area",
    "mirror_background_K": "Effective radiative background temperature at the mirror",
    "mirror_temperature_limit_K": "Maximum allowable mirror temperature",
    "wavelength_nm": "Output wavelength after conversion from 1130 nm for the 565 nm design or direct emission at 1000 nm",
    "pv_temperature_K": "Controlled photovoltaic cell temperature",
    "laser_temperature_K": "Controlled temperature of the fundamental laser",
    "nonlinear_temperature_K": "Temperature of the frequency doubler and the absorbing elements of the beam shaper",
    "aux_temperature_K": "Temperature of the local auxiliary electronics",
    "radiator_design_K": "Rated radiator temperature used to size the installation",
    "radiator_max_K": "Upper bound in the search for radiator equilibrium",
    "pv_eta_ref": "Initial photovoltaic conversion efficiency at the reference temperature",
    "pv_eta_ref_K": "Reference temperature for photovoltaic efficiency",
    "pv_eta_slope_per_K": "Exponential temperature coefficient of photovoltaic efficiency loss",
    "laser_eta_ref_1000": "Initial reference electrical-to-optical efficiency at 1000 nm",
    "laser_eta_ref_1130": "Initial reference electrical-to-optical efficiency at 1130 nm",
    "laser_eta_ref_K": "Reference temperature for laser efficiency",
    "laser_eta_slope_per_K": "Exponential temperature coefficient of laser efficiency loss",
    "dc_efficiency": "DC power collection and distribution efficiency",
    "nonlinear_efficiency_ref": "Initial efficiency of frequency doubling to 565 nm",
    "nonlinear_absorptance0": "Initial fraction of fundamental power absorbed by the frequency doubler",
    "beam_shaping_efficiency0": "Initial fraction of target-wavelength power in the shaped beam",
    "beam_shaping_absorptance": "Fraction of incident target-wavelength power absorbed by the shaper",
    "downstream_link_efficiency": "Fraction of launched laser power delivered to the user",
    "network_electric_fraction": "Fraction of DC bus power reserved for network operations and transport",
    "network_local_heat_fraction": "Fraction of the operating reserve dissipated as local heat",
    "hp_second_law_fraction": "Heat-pump cooling coefficient of performance as a fraction of the Carnot value",
    "hp_cold_approach_K": "Temperature difference between the component and the evaporator",
    "hp_hot_approach_K": "Temperature difference between the condenser and the radiator",
    "hp_specific_input_W_kg": "Rated electrical input per unit mass of the heat-pump system",
    "hp_capacity_margin": "Sizing factor for heat-pump electrical input capacity",
    "radiator_emissivity0": "Initial radiator emissivity",
    "radiator_cold_view": "Effective view factor from radiators to cold space",
    "radiator_background_K": "Effective radiative background temperature at the radiators",
    "radiator_solar_parasitic_W_m2": "Additional absorbed solar flux per unit emitting area",
    "radiator_kg_m2": "Radiator mass per unit emitting area summed over all faces",
    "radiator_area_margin": "Sizing factor for installed radiator area",
    "design_life_years": "Service interval used for sizing at the rated radiator temperature",
    "pv_age_rate_per_year": "Logarithmic photovoltaic degradation rate at the ageing reference temperature",
    "pv_age_ref_K": "Reference temperature for photovoltaic ageing",
    "pv_age_Ea_eV": "Activation energy in the photovoltaic ageing model",
    "laser_age_rate_per_year": "Logarithmic laser degradation rate at the ageing reference temperature",
    "laser_age_ref_K": "Reference temperature for laser ageing",
    "laser_age_Ea_eV": "Activation energy in the laser ageing model",
    "nonlinear_age_rate_per_year": "Logarithmic degradation rate of frequency doubling at the ageing reference temperature",
    "nonlinear_age_ref_K": "Reference temperature for frequency-doubler ageing",
    "nonlinear_age_Ea_eV": "Activation energy in the frequency-doubler ageing model",
    "hp_age_rate_per_year": "Logarithmic rate of decline in heat-pump performance relative to Carnot",
    "radiator_emissivity_age_per_year": "Logarithmic rate of decline in radiator emissivity",
    "radiator_area_loss_per_year": "Logarithmic loss rate of effective emitting area",
    "beam_shape_age_per_year": "Logarithmic rate of decline in usable beam-shaper output",
    "age_severity": "Common multiplier for material damage rates",
    "maintenance_fraction": "Net deliveries per supply interval as a fraction of installed mass",
    "maintenance_period_years": "Reference interval for net deliveries",
    "resource_horizon_years": "Duration of the constant-rate resource calculation",
    "star_mass_fraction_allowance": "Maximum net withdrawal as a fraction of initial stellar mass",
    "compensation_reserve_solar": "Propellant reserved for mirror recoil compensation over the resource interval",
    "compensation_electric_W": "Electrical power for accelerating compensation propellant, excluding star lifting",
    "delivery_terminal_speed_m_s": "Terminal relative speed of cargo in the inner network",
    "delivery_exhaust_speed_m_s": "Exhaust speed for braking cargo in the inner network",
    "delivery_special_loss_fraction": "Additional losses as a fraction of gross dispatched mass",
    "delivery_drive_efficiency": "Efficiency of converting braking power into exhaust kinetic energy",
    "far_network_mass_kg": "Installed mass allocated to the outer network",
    "far_terminal_speed_m_s": "Terminal relative speed of cargo in the outer network",
    "far_exhaust_speed_m_s": "Exhaust speed for braking cargo in the outer network",
    "delivery_launch_efficiency": "Efficiency of converting launch power into cargo kinetic energy",
    "starlift_efficiency": "Efficiency of converting electrical energy into gravitational potential energy",
    "other_operations_W": "Electrical power for other network operations",
    "fresh_heavy_fraction_of_net_delivery": "Fraction of net delivery mass supplied as newly extracted heavy elements",
    "initial_hardware_heavy_fraction": "Heavy-element mass fraction of initial hardware",
    "stellar_heavy_fraction": "Heavy-element mass fraction of the host star",
    "max_radiator_area_fraction_shell": "Maximum emitting area relative to a sphere at the receiver orbital radius",
    "version": "Software version",
    "equation_version": "Version of the underlying equations",
    "remarks": "Notes on input assumptions",
}
REQUIREMENTS = {"captured_W", "required_delivered_W", "maintenance_fraction",
                "maintenance_period_years", "resource_horizon_years", "star_mass_fraction_allowance"}
GEOMETRY = {"collector_AU", "receiver_AU", "star_L_W", "geometric_capture", "receiver_area_m2",
            "primary_mass_kg", "direct_receiver_solar_heat_W", "mirror_incidence_cosine",
            "compensation_reserve_solar", "compensation_electric_W"}


def unit(key):
    for suffix, value in [
        ("_W_m2", "W/m²"), ("_W_kg", "W/kg"), ("_kg_m2", "kg/m²"),
        ("_m_s", "m/s"), ("_per_year", "yr⁻¹"), ("_per_K", "K⁻¹"),
        ("_years", "yr"), ("_solar", "M☉"), ("_eV", "eV"),
        ("_AU", "au"), ("_nm", "nm"), ("_m2", "m²"), ("_kg", "kg"),
        ("_K", "K"), ("_W", "W"),
    ]:
        if key.endswith(suffix):
            return value
    return "text" if key in {"version", "equation_version", "remarks"} else "1"


def generate(p):
    rows = []
    for key, value in p.items():
        category = "Engineering assumption"
        if key in REQUIREMENTS:
            category = "Design requirement"
        elif key in GEOMETRY:
            category = "Geometry and stellar parameters"
        elif key in {"version", "equation_version", "remarks"}:
            category = "Metadata"
        rows.append({
            "key": key, "value": value, "classification": category,
            "unit": unit(key), "meaning": MEANINGS.get(key, "User-defined parameter"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"rawdata/configs/baseline_565.json")
    parser.add_argument("--out", type=Path, default=ROOT/"results/parameter_register.csv")
    args = parser.parse_args()
    parameters = merged(json.loads(args.config.read_text(encoding="utf-8")))
    export_csv(args.out, generate(parameters))


if __name__ == "__main__":
    main()
