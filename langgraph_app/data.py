"""Data loading and lookup helpers for Second Life AI."""

from functools import lru_cache
from pathlib import Path
import pandas as pd
from langgraph_app.config import DATA_DIR


@lru_cache(maxsize=1)
def load_devices() -> pd.DataFrame:
    """Load devices.csv."""
    path = DATA_DIR / "devices.csv"
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_depreciation() -> pd.DataFrame:
    """Load depreciation.csv."""
    path = DATA_DIR / "depreciation.csv"
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_repair_costs() -> pd.DataFrame:
    """Load repair_costs.csv."""
    path = DATA_DIR / "repair_costs.csv"
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_partners() -> pd.DataFrame:
    """Load partners.csv."""
    path = DATA_DIR / "partners.csv"
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_hazards() -> pd.DataFrame:
    """Load hazards.csv."""
    path = DATA_DIR / "hazards.csv"
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_parts() -> pd.DataFrame:
    """Load parts.csv."""
    path = DATA_DIR / "parts.csv"
    return pd.read_csv(path)


def get_device_info(device_class: str | None) -> dict | None:
    """Get device specifications by device_class."""
    if not device_class:
        return None
    df = load_devices()
    match = df[df["device_class"] == device_class]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


def get_age_multiplier(age_years: float | None) -> float:
    """Return depreciation multiplier for given age in years.

    Age bands:
    - under 1 year: 0.70
    - 1 to under 2: 0.55
    - 2 to under 3: 0.40
    - 3 to under 5: 0.25
    - 5 and above: 0.10
    """
    if age_years is None:
        age_years = 2.0  # reasonable default if missing

    if age_years < 1.0:
        key = "under_1_yr"
    elif age_years < 2.0:
        key = "1_to_2_yr"
    elif age_years < 3.0:
        key = "2_to_3_yr"
    elif age_years < 5.0:
        key = "3_to_5_yr"
    else:
        key = "5_plus_yr"

    df = load_depreciation()
    match = df[(df["factor_type"] == "age") & (df["key"] == key)]
    if not match.empty:
        return float(match.iloc[0]["multiplier"])
    return 0.10


def get_grade_multiplier(grade: str | None) -> float:
    """Return condition multiplier for given grade letter (A to E)."""
    if not grade:
        return 0.05
    letter = grade.strip().upper()[:1]
    df = load_depreciation()
    match = df[(df["factor_type"] == "grade") & (df["key"].str.startswith(f"{letter}_"))]
    if not match.empty:
        return float(match.iloc[0]["multiplier"])
    return 0.05


def get_repairable_faults_for_category(category: str | None) -> dict[str, dict]:
    """Return a mapping of fault -> {cost_min, cost_max, grade_after_repair} for a category."""
    if not category:
        return {}
    df = load_repair_costs()
    cat_df = df[df["category"] == category.lower()]
    result = {}
    for _, row in cat_df.iterrows():
        result[row["fault"]] = {
            "cost_min": int(row["cost_min_inr"]),
            "cost_max": int(row["cost_max_inr"]),
            "grade_after_repair": str(row["grade_after_repair"]).strip().upper()[:1],
        }
    return result


def get_part_info(part_name: str | None) -> dict | None:
    """Lookup part details from parts.csv."""
    if not part_name:
        return None
    df = load_parts()
    match = df[df["part"] == part_name]
    if match.empty:
        return None
    row = match.iloc[0].to_dict()
    row["visible_in_photo"] = str(row["visible_in_photo"]).strip().lower() == "yes"
    row["salvage_value_inr"] = int(row["salvage_value_inr"])
    return row


def get_parts_for_category(category: str | None) -> list[dict]:
    """Return all parts from parts.csv that fit the given category."""
    if not category:
        return []
    df = load_parts()
    match = df[df["fits"] == category.lower()]
    parts = []
    for _, row in match.iterrows():
        d = row.to_dict()
        d["visible_in_photo"] = str(d["visible_in_photo"]).strip().lower() == "yes"
        d["salvage_value_inr"] = int(d["salvage_value_inr"])
        parts.append(d)
    return parts


def get_hazard_info(hazard_type: str | None) -> dict | None:
    """Lookup hazard signs and advice from hazards.csv."""
    if not hazard_type or hazard_type == "none":
        return None
    df = load_hazards()
    match = df[df["hazard"] == hazard_type]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


def get_hazard_advice(hazard_type: str | None) -> str | None:
    """Lookup hazard advice from hazards.csv."""
    info = get_hazard_info(hazard_type)
    return info["advice"] if info else None


def get_weight_kg(device_class: str | None, category: str | None = None) -> float:
    """Get weight in kg from devices.csv."""
    if device_class:
        info = get_device_info(device_class)
        if info and "weight_kg" in info:
            return float(info["weight_kg"])
    if category:
        df = load_devices()
        match = df[df["category"] == category.lower()]
        if not match.empty:
            return float(match.iloc[0]["weight_kg"])
    return 0.19  # default average e-waste weight

