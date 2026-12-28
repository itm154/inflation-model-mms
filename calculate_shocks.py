from __future__ import annotations

import argparse
import csv
import shutil
import tomllib
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

#the index starts from 0 here, but still applies the same logic as in the report
CATEGORY_MAP = [
    (0, "1", "Food and Beverages"),
    (1, "13", "Personal Care (proxy for Groceries and Necessities)"),
    (2, "4", "Housing and Utilities"),
    (3, "7", "Transportation"),
    (4, "8", "Information and Communication"),
]

BEGIN = "Creates DOSM monthly shock scenarios for 2022"
END = "Ends shock creation"


#checks for any duplicated blocks and removes them
def strip_generated_block(source: str) -> str:
    """Allow repeated runs without duplicating the generated TOML sections."""
    start = source.find(BEGIN)
    finish = source.find(END)
    if (start == -1) != (finish == -1):
        raise ValueError("Found only one generated-block marker; restore the TOML backup.")
    if start == -1:
        return source.rstrip() + "\n"
    if finish < start or source.find(BEGIN, start + len(BEGIN)) != -1:
        raise ValueError("Malformed or duplicated generated-block markers.")
    finish += len(END)
    return (source[:start] + source[finish:]).rstrip() + "\n"


#checks for missing parent scenarios and circular inheritance
def resolve_parameter(scenarios: dict, scenario_name: str, field: str):
    """Follow 'base' inheritance exactly as the project's TOML loader does."""
    seen = set()
    while True:
        if scenario_name in seen:
            raise ValueError("Circular inheritance in scenarios.toml")
        seen.add(scenario_name)
        if scenario_name not in scenarios:
            raise ValueError(f"Missing parent scenario: {scenario_name!r}")
        cfg = scenarios[scenario_name]
        if field in cfg:
            return cfg[field]
        scenario_name = cfg.get("base")
        if not scenario_name:
            raise ValueError(f"Could not resolve {field!r} through scenario inheritance")


#reads the value of each month from each categfory form the DOSM CSV file and returs the value in a form of (month,divsiosn) -> (MoM %, ToT %)
def read_monthly_rates(csv_path: Path, year: int):
    """Return (month, division) -> (MoM %, YoY %) from source DOSM CSV."""
    needed = {division for _, division, _ in CATEGORY_MAP}
    observations = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"date", "division", "inflation_mom"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV needs columns: {', '.join(sorted(required))}")
        for row in reader:
            division = row["division"].strip()
            if division not in needed:
                continue
            # DOSM.csv uses FIRST DAY / MONTH / YEAR, e.g. '1/6/2022'.
            try:
                date = datetime.strptime(row["date"].strip(), "%d/%m/%Y")
            except ValueError as exc:
                raise ValueError(f"Invalid source date: {row['date']!r}") from exc
            if date.year != year:
                continue
            key = (date.month, division)
            if key in observations:
                raise ValueError(f"Duplicate DOSM observation: month={date.month}, division={division}")
            if not row["inflation_mom"].strip():
                raise ValueError(f"Missing MoM rate for month {date.month}, division {division}")
            mom_pct = float(row["inflation_mom"])
            yoy_text = row.get("inflation_yoy", "").strip()
            yoy_pct = float(yoy_text) if yoy_text else None
            if not (-100.0 < mom_pct < 100.0):
                raise ValueError(f"Implausible MoM rate {mom_pct} for {key}")
            observations[key] = (mom_pct, yoy_pct)

    missing = [(month, d) for month in range(1, 13) for d in needed if (month, d) not in observations]
    if missing:
        raise ValueError(f"Missing {len(missing)} month/category observations: {missing[:10]}")
    return observations

#calcualtes shock value for each category and month based on the annual delta
def calculate(observations: dict, delta: list[float], year: int):
    """Create model-ready shocks, and an auditable 60-row calculation table."""
    if len(delta) != 5 or any(x <= -1 for x in delta):
        raise ValueError("Expected five valid effective annual inflation rates")

    shock_entries = []
    audit = []
    for month in range(1, 13):
        for idx, division, label in CATEGORY_MAP:
            annual_delta = float(delta[idx])
            monthly_base = (1.0 + annual_delta) ** (1.0 / 12.0) - 1.0
            mom_pct, yoy_pct = observations[(month, division)]
            monthly_observed = mom_pct / 100.0
            shock = monthly_observed - monthly_base
            # Critical verification: the model's realized monthly growth MUST
            # reproduce the observed MoM rate, not add MoM on top of the base.
            assert abs((monthly_base + shock) - monthly_observed) < 1e-12
            shock_entries.append((month, idx, shock))
            audit.append({
                "year": year,
                "month": month,
                "model_category_index": idx,
                "model_category_label": label,
                "dosm_division_code": division,
                "dosm_yoy_percent": "" if yoy_pct is None else yoy_pct,
                "dosm_mom_percent": mom_pct,
                "annual_delta_decimal": annual_delta,
                "baseline_monthly_decimal": monthly_base,
                "shock_decimal": shock,
                "reconstructed_mom_percent": (monthly_base + shock) * 100.0,
            })
    return shock_entries, audit


#displays the generated scenarios for the TOML

def render_scenarios(year: int, entries: list) -> str:
    """Generate two shock scenarios using the calculated DOSM rates."""

    result = [
        f"# {BEGIN}",
        f"# Monthly shocks derived from DOSM {year} MoM rates",
        "# Shock = observed monthly rate - baseline monthly rate",
    ]

    for name, parent in [
        (
            f"Baseline - {year} Monthly Shocks",
            f"Baseline - {year} Inflation",
        ),
        (
            f"Low Budget - {year} Monthly Shocks",
            f"Low Budget - {year} Inflation",
        ),
    ]:
        result += [
            "",
            f'[scenario."{name}"]',
            f'base = "{parent}"',
            "shocks = [",
        ]

        for month, idx, shock in entries:
            result.append(
                f"  {{ month = {month}, category = {idx}, "
                f"rate = {shock:.12f} }},"
            )

        result += ["]"]

    result += [f"# {END}"]

    return "\n".join(result) + "\n"



def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2022 DOSM CPI shocks in scenarios.toml")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "DOSM.csv")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "scenarios.toml")
    parser.add_argument("--audit", type=Path, default=PROJECT_ROOT / "data" / "DOSM_2022_shock_audit.csv")
    parser.add_argument("--year", type=int, default=2022)
    args = parser.parse_args()

    if args.year != 2022:
        raise ValueError("This project's configured scenario parents are for 2022; use --year 2022.")

    original = args.config.read_text(encoding="utf-8")
    clean = strip_generated_block(original)
    cfg = tomllib.loads(clean)
    scenarios = cfg.get("scenario", {})

    baseline_parent = "Baseline - 2022 Inflation"
    low_budget_parent = "Low Budget - 2022 Inflation"
    for parent in (baseline_parent, low_budget_parent):
        if parent not in scenarios:
            raise ValueError(f"Required parent scenario is missing: {parent}")
        if int(resolve_parameter(scenarios, parent, "T")) != 12:
            raise ValueError(f"This DOSM calendar-year dataset requires T=12 for {parent}")

    delta1 = list(resolve_parameter(scenarios, baseline_parent, "delta"))
    delta2 = list(resolve_parameter(scenarios, low_budget_parent, "delta"))
    if delta1 != delta2:
        raise ValueError("The two parent scenarios must use the same 2022 annual delta")

    generated_names = ("Baseline - 2022 Monthly Shocks", "Low Budget - 2022 Monthly Shocks")
    for name in generated_names:
        if name in scenarios:
            raise ValueError(f"{name!r} already exists outside the generated block; rename/remove it first")

    observations = read_monthly_rates(args.csv, args.year)
    entries, audit = calculate(observations, delta1, args.year)
    generated = clean.rstrip() + "\n\n" + render_scenarios(args.year, entries)
    parsed = tomllib.loads(generated)
    if len(parsed["scenario"][generated_names[0]]["shocks"]) != 60:
        raise AssertionError("Expected exactly 60 calculated category/month shocks")

    backup_path = args.config.with_suffix(args.config.suffix + ".bak")
    if not backup_path.exists():
        shutil.copy2(args.config, backup_path)

    args.config.write_text(generated, encoding="utf-8")
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)

    print(f"Generated 60 shocks for {args.year} (reused in 2 scenarios).")
    print(f"Updated: {args.config}")
    print(f"Backup:  {backup_path}")
    print(f"Audit:   {args.audit}")
    june_food = next(r for r in audit if r["month"] == 6 and r["model_category_index"] == 0)
    print(f"June food: observed MoM {june_food['dosm_mom_percent']:.1f}%, "
          f"generated deviation {june_food['shock_decimal']:.8f}.")


if __name__ == "__main__":
    main()
