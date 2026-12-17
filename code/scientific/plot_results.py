"""Plot the CSV outputs of scientific.run_study with Matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def generate(results: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=["#1B7B69", "#B66D31", "#395986", "#95596B", "#747349"]),
        "svg.fonttype": "none",
    })
    green = pd.read_csv(results/"baseline_565_lifetime.csv")
    infrared = pd.read_csv(results/"baseline_1000_lifetime.csv")
    stress = pd.read_csv(results/"fixed_hardware_age_stress.csv")
    sensitivity = pd.read_csv(results/"one_at_a_time_sensitivity.csv")

    def save(fig, name):
        fig.tight_layout()
        for suffix in ["png", "svg", "pdf"]:
            fig.savefig(out/f"{name}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for frame, label in [(green, "565 nm"), (infrared, "1000 nm")]:
        ax.plot(frame.year, frame.delivered_W/1e24, label=label, linewidth=2.2)
    ax.axhline(1, color="#666666", linestyle="--", label="Required delivery")
    for year in [40, 100]:
        ax.axvline(year, color="#999999", linestyle=":", linewidth=.9)
    ax.set(xlim=(0, 160), xlabel="Service time (yr)",
           ylabel=r"Delivered laser power ($10^{24}$ W)", title="Fixed-hardware ageing scenarios")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "01_delivered_power_lifetime")

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.plot(green.year, green.radiator_K, label="Radiator equilibrium", linewidth=2.2)
    ax.plot(green.year, green.mirror_temperature_K, label="Mean mirror temperature", linewidth=2.2)
    ax.axhline(560, linestyle="--", color="#395986", label="PV setpoint")
    ax.axhline(350, linestyle="--", color="#95596B", label="Laser setpoint")
    ax.axvline(100, linestyle=":", color="#999999")
    ax.set(xlim=(0, 130), xlabel="Service time (yr)", ylabel="Temperature (K)",
           title="Thermal balance of the 565 nm baseline")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "02_operating_temperatures")

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.plot(green.year, green.mirror_alpha, linewidth=2.2, label="Solar-weighted absorptance")
    ax.axhline(3e-5, linestyle="--", color="#666666", label="Optical acceptance limit")
    for year in [40, 100]:
        ax.axvline(year, linestyle=":", color="#999999", linewidth=.9)
    ax.set(xlim=(0, 180), xlabel="Service time (yr)", ylabel="Absorptance",
           title="Assumed mirror damage law with temperature feedback")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "03_mirror_optical_lifetime")

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for key, label in [
        ("eta_pv", "PV efficiency"),
        ("eta_laser", "1130 nm laser efficiency"),
        ("eta_nonlinear", "SHG efficiency"),
        ("epsilon", "Radiator emissivity"),
        ("hp_phi", "Heat-pump second-law fraction"),
    ]:
        ax.plot(green.year, green[key]/green[key].iloc[0], label=label, linewidth=2)
    ax.set(xlim=(0, 160), ylim=(.55, 1.02), xlabel="Service time (yr)",
           ylabel="Retention relative to year 0", title="Assumed component ageing functions")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "04_component_retention")

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for multiplier, frame in stress.groupby("age_severity"):
        ax.plot(frame.year, frame.delivered_W/1e24, label=f"Damage rate × {multiplier:g}", linewidth=2)
    ax.axhline(1, linestyle="--", color="#666666", label="Required delivery")
    ax.axvline(100, linestyle=":", color="#999999")
    ax.set(xlim=(0, 160), xlabel="Service time (yr)",
           ylabel=r"Delivered 565 nm power ($10^{24}$ W)",
           title="Damage sensitivity with a fixed installed radiator")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "05_damage_rate_stress")

    frame = sensitivity[sensitivity.parameter == "radiator_kg_m2"].sort_values("value")
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.plot(frame.value, frame.total_withdrawal_solar, marker="o", linewidth=2)
    ax.axhline(.5, linestyle="--", color="#666666", label=r"Mass allowance $0.5\,M_\odot$")
    ax.set(xlabel=r"Radiator mass per emitting area (kg m$^{-2}$)",
           ylabel=r"10 Gyr cumulative withdrawal ($M_\odot$)",
           title="Fixed net delivery of 10% of stock per 40 years")
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, "06_radiator_mass_constraint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--out", type=Path, default=ROOT/"results/figures")
    args = parser.parse_args()
    generate(args.results, args.out)
    print(f"Saved six figures in PNG, SVG and PDF under {args.out}")


if __name__ == "__main__":
    main()
