"""Reproduce selected designs, fixed-hardware ageing and parameter sensitivities."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from . import model as m

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = (
    "baseline_565",
    "baseline_1000",
    "cooler_lightweight_565",
    "warmer_margin_565",
)
SENSITIVITY_AXES = {
    "radiator_kg_m2": [.2, .3, .4, .5, .6, .8, 1., 1.5, 2.],
    "hp_second_law_fraction": [.25, .35, .45, .5, .55, .6, .65, .7, .75, .85, 1.],
    "hp_specific_input_W_kg": [500, 1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000],
    "pv_eta_ref": [.30, .34, .38, .40, .42, .44, .46, .48],
    "pv_eta_slope_per_K": [.0005, .001, .0015, .002, .0025, .003],
    "radiator_cold_view": [.4, .5, .6, .7, .8, .9, 1.],
    "downstream_link_efficiency": [.6, .7, .8, .85, .9, .95, 1.],
    "nonlinear_efficiency_ref": [.25, .35, .45, .50, .55, .60, .65, .70, .80],
    "age_severity": [.25, .5, .75, 1, 1.25, 1.5, 2],
    "fresh_heavy_fraction_of_net_delivery": [0, .001, .01, .02, .03, .04, .05, .1, 1],
}


def run(out: Path, config_dir: Path, include_scan: bool = False) -> dict:
    """Write the requested study only beneath out; configuration files are inputs."""
    out.mkdir(parents=True, exist_ok=True)
    scan_rows = m.run_scan(out) if include_scan else []
    summaries, configs, designs = [], {}, {}
    for name in SCENARIOS:
        p = m.merged(json.loads((config_dir / f"{name}.json").read_text(encoding="utf-8")))
        d = m.size_design(p, years=list(np.linspace(0, p["design_life_years"], 21)))
        configs[name], designs[name] = p, d
        m.export_json(out / f"{name}_parameters_used.json", p)
        m.export_json(out / f"{name}_design.json", d)
        if "radiator_area_m2" not in d:
            summaries.append({"name": name, **d})
            continue
        curve = [m.equilibrium(p, d, float(year)) for year in np.arange(0, 200.01, .5)]
        m.export_csv(out / f"{name}_lifetime.csv", curve)
        failure = next((state for state in curve if not state["pass_all"]), None)
        summary = {key: value for key, value in d.items() if key not in ["rated_states", "checks"]}
        summary.update(
            name=name,
            first_failed_sample_year=failure["year"] if failure else None,
            failure_reason=failure["status"] if failure else "not reached",
            sample_step_years=.5,
            pv_temperature_K=p["pv_temperature_K"],
            laser_temperature_K=p["laser_temperature_K"],
            radiator_design_K=p["radiator_design_K"],
            radiator_kg_m2=p["radiator_kg_m2"],
        )
        states = []
        for year in [0, 40, 100]:
            state = m.equilibrium(p, d, year)
            states.append(state)
            for key in ["delivered_W", "radiator_K", "hp_electric_W",
                        "network_reserved_W", "mirror_alpha", "mirror_temperature_K"]:
                summary[f"{key}_{year}"] = state.get(key)
        summaries.append(summary)
        m.export_json(out / f"{name}_states_0_40_100.json", states)
        print(
            f"{name}: feasible={d['feasible']}, "
            f"withdrawal={d['total_withdrawal_solar']:.9f} M_sun, "
            f"delivered at 100 yr={summary.get('delivered_W_100'):.8e} W, "
            f"first sampled failure={summary['first_failed_sample_year']} yr",
            flush=True,
        )
    m.export_csv(out / "selected_designs.csv", summaries)

    baseline, hardware = configs["baseline_565"], designs["baseline_565"]
    stress = []
    for severity in [.5, 1., 1.5, 2.]:
        p = {**baseline, "age_severity": severity}
        for year in range(201):
            state = m.equilibrium(p, hardware, float(year))
            state["age_severity"] = severity
            stress.append(state)
    m.export_csv(out / "fixed_hardware_age_stress.csv", stress)

    sensitivity = []
    for key, values in SENSITIVITY_AXES.items():
        for value in values:
            p = m.merged({**baseline, key: value})
            state = m.size_design(p)
            state.pop("rated_states", None)
            state.pop("checks", None)
            state.update(parameter=key, value=value)
            sensitivity.append(state)
    m.export_csv(out / "one_at_a_time_sensitivity.csv", sensitivity)
    m.export_csv(out / "inverse_mirror_age_bounds.csv", [
        {
            "required_years": years,
            "alpha0": baseline["mirror_alpha0"],
            "alpha_limit": baseline["mirror_alpha_limit"],
            "maximum_unheated_log_alpha_growth_year": math.log(3) / years,
            "minimum_doubling_years": years / math.log2(3),
        }
        for years in [40, 100]
    ])
    summary = {
        "package_version": "2.0.0",
        "scan_performed": include_scan,
        "scan_total": len(scan_rows),
        "feasible_565": sum(row["feasible"] and row["wavelength_nm"] == 565 for row in scan_rows),
        "feasible_1000": sum(row["feasible"] and row["wavelength_nm"] == 1000 for row in scan_rows),
        "feasible_also_1e25": sum(
            row["feasible"] and row.get("min_delivered_screen_W", 0) >= 1e25 for row in scan_rows
        ),
        "geometry_input": "Finite-source v0.4 geometry; conservative capture parameter 0.958",
        "logistics": "Net delivery of 10% of installed stock per 40 years",
        "selected_designs": summaries,
    }
    m.export_json(out / "study_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "rawdata/configs")
    parser.add_argument("--scan", action="store_true", help="Also run the 8,640-point design grid")
    args = parser.parse_args()
    run(args.out, args.config_dir, args.scan)


if __name__ == "__main__":
    main()
