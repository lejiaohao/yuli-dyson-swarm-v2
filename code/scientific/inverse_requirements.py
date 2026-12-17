"""One-at-a-time inverse thresholds at the rated temperature and design life."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.optimize import brentq

from . import model as m

ROOT = Path(__file__).resolve().parents[2]
AXES = {
    "pv_eta_ref": (.2, .6),
    "laser_eta_ref_1130": (.2, .8),
    "nonlinear_efficiency_ref": (.2, .9),
    "hp_second_law_fraction": (.2, 1),
    "pv_eta_slope_per_K": (.0001, .004),
    "downstream_link_efficiency": (.3, 1),
}


def thresholds(p: dict) -> list[dict]:
    """Each row varies one input while holding all other baseline inputs fixed."""
    hardware = m.size_design(p)
    if "radiator_area_m2" not in hardware:
        raise ValueError(f"The supplied baseline cannot be thermally sized: {hardware['reason']}")
    rows = []
    axes = dict(AXES)
    if p["wavelength_nm"] == 1000:
        axes.pop("laser_eta_ref_1130")
        axes.pop("nonlinear_efficiency_ref")
        axes["laser_eta_ref_1000"] = (.2, .8)
    for key, (lo, hi) in axes.items():

        def residual(value):
            candidate = {**p, key: value}
            state = m.flow(candidate, p["design_life_years"], p["radiator_design_K"])
            return state["delivered_W"] - p["required_delivered_W"]

        if residual(lo) * residual(hi) > 0:
            rows.append(dict(parameter=key, threshold=None, status="outside_search_bracket",
                             bracket_low=lo, bracket_high=hi))
            continue
        value = brentq(residual, lo, hi)
        state = m.flow({**p, key: value}, p["design_life_years"], p["radiator_design_K"])
        rows.append(dict(
            parameter=key,
            threshold=value,
            status="root_found",
            held_fixed="Other baseline inputs; rated radiator temperature and design life",
            eta_pv_EOL=state["eta_pv"],
            eta_laser_EOL=state["eta_laser"],
            eta_nonlinear_EOL=state["eta_nonlinear"],
        ))

    def mass_residual(view_factor):
        candidate = {**p, "radiator_cold_view": view_factor}
        result = m.size_design(candidate)
        return result["total_withdrawal_solar"] - p["star_mass_fraction_allowance"]

    lo, hi = .4, 1.
    value = brentq(mass_residual, lo, hi) if mass_residual(lo)*mass_residual(hi) <= 0 else None
    rows.append(dict(parameter="radiator_cold_view", threshold=value,
                     status="root_found" if value is not None else "outside_search_bracket",
                     held_fixed="Other baseline inputs; cumulative mass allowance"))
    for key, result in [
        ("radiator_kg_m2", "radiator_areal_mass_limit_kg_m2"),
        ("hp_specific_input_W_kg", "heat_pump_specific_input_min_W_kg"),
    ]:
        rows.append(dict(parameter=key, threshold=hardware[result], status="analytic_inverse",
                         held_fixed="Other baseline inputs; cumulative mass allowance"))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "rawdata/configs/baseline_565.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    p = m.merged(json.loads(args.config.read_text(encoding="utf-8")))
    rows = thresholds(p)
    m.export_csv(args.out / "inverse_requirements.csv", rows)
    m.export_json(args.out / "inverse_parameters_used.json", p)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
