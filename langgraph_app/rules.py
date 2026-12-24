"""Pure-Python valuation and decision rules for Second Life AI.

Core design rule: The LLM perceives, the rules decide.
All prices, values, and path decisions are computed here with pure Python.
"""

from dataclasses import dataclass, field
from typing import Any
from langgraph_app.data import (
    get_device_info,
    get_age_multiplier,
    get_grade_multiplier,
    get_repairable_faults_for_category,
    get_parts_for_category,
    get_part_info,
    load_partners,
)

GRADE_RANKS = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}
RANK_TO_GRADE = {5: "A", 4: "B", 3: "C", 2: "D", 1: "E"}


@dataclass
class ValuationResult:
    """Detailed intermediate and final valuation result."""
    path: str
    estimates: dict[str, int | None]
    harvest: dict[str, Any]
    partner_ids: list[str]
    action_type: str
    rule_reason: str


def match_partners(path: str, category: str | None, input_type: str = "device") -> list[str]:
    """Pure-Python partner matching based on path, category and input type.

    - repair -> first repair_shop whose accepts includes category
    - donate -> first ngo whose accepts includes category
    - recycle -> first recycler
    - harvest_parts -> the parts_buyer for parts + first recycler for shell
    - resell (loose part) -> parts_buyer
    - resell (whole device) -> no partner ([])
    """
    df = load_partners()
    cat_lower = (category or "").lower().strip()
    # Normalize category plural search terms
    plural_terms = [cat_lower]
    if cat_lower == "phone":
        plural_terms.extend(["phones", "phone parts"])
    elif cat_lower == "laptop":
        plural_terms.extend(["laptops", "laptop parts"])
    elif cat_lower == "tablet":
        plural_terms.extend(["tablets"])
    elif cat_lower == "accessory":
        plural_terms.extend(["accessories", "all e-waste"])

    if path == "repair":
        shops = df[df["type"] == "repair_shop"]
        for _, row in shops.iterrows():
            accepts = str(row["accepts"]).lower()
            if any(term in accepts for term in plural_terms):
                return [str(row["partner_id"])]
        return [str(shops.iloc[0]["partner_id"])] if not shops.empty else []

    elif path == "donate":
        ngos = df[df["type"] == "ngo"]
        for _, row in ngos.iterrows():
            accepts = str(row["accepts"]).lower()
            if any(term in accepts for term in plural_terms):
                return [str(row["partner_id"])]
        return [str(ngos.iloc[0]["partner_id"])] if not ngos.empty else []

    elif path == "recycle":
        recyclers = df[df["type"] == "recycler"]
        return [str(recyclers.iloc[0]["partner_id"])] if not recyclers.empty else []

    elif path == "harvest_parts":
        buyers = df[df["type"] == "parts_buyer"]
        recyclers = df[df["type"] == "recycler"]
        partners = []
        if not buyers.empty:
            partners.append(str(buyers.iloc[0]["partner_id"]))
        if not recyclers.empty:
            partners.append(str(recyclers.iloc[0]["partner_id"]))
        return partners

    elif path == "resell":
        if input_type == "part":
            buyers = df[df["type"] == "parts_buyer"]
            return [str(buyers.iloc[0]["partner_id"])] if not buyers.empty else []
        return []

    return []


def get_action_type(path: str) -> str:
    """Return the standardized action type string for the path."""
    mapping = {
        "repair": "repair_shortlist",
        "resell": "resale_listing",
        "donate": "ngo_match",
        "harvest_parts": "parts_harvest_list",
        "recycle": "recycler_pickup",
    }
    return mapping.get(path, "recycler_pickup")


def calculate_valuation(
    input_type: str,
    category: str | None,
    device_class: str | None,
    part_type: str | None,
    age_years: float | None,
    grade: str,
    faults: list[str] | None = None,
    damaged_parts: list[str] | None = None,
    hazard_present: bool = False,
    hazard_type: str | None = None,
) -> ValuationResult:
    """Execute decision rules 1 to 10 in pure Python."""
    faults = faults or []
    damaged_parts = damaged_parts or []
    grade_letter = (grade or "E").strip().upper()[:1]

    # Rule 1: If a hazard is present -> path = recycle, stop
    if hazard_present and hazard_type and hazard_type != "none":
        partner_ids = match_partners("recycle", category, input_type)
        return ValuationResult(
            path="recycle",
            estimates={
                "as_is_value_inr": None,
                "repair_cost_inr": None,
                "after_repair_value_inr": None,
                "net_gain_inr": None,
                "part_value_inr": None,
            },
            harvest={"parts": [], "total_value_inr": None},
            partner_ids=partner_ids,
            action_type="recycler_pickup",
            rule_reason=f"Hazard detected ({hazard_type}). Must be safely recycled immediately.",
        )

    # Rule 2: Loose part (input_type == "part")
    if input_type == "part":
        part_info = get_part_info(part_type)
        salvage_val = part_info["salvage_value_inr"] if part_info else 0
        grade_mult = get_grade_multiplier(grade_letter)
        part_val = int(round(salvage_val * grade_mult))

        if grade_letter in ["A", "B", "C"] and part_val >= 300:
            path = "resell"
            reason = f"Loose component in grade {grade_letter} with estimated value Rs {part_val:,} meets resale floor (>= Rs 300)."
        else:
            path = "recycle"
            reason = f"Loose component in grade {grade_letter} with estimated value Rs {part_val:,} is below resale floor (Rs 300) or damaged."

        partner_ids = match_partners(path, category, input_type="part")
        return ValuationResult(
            path=path,
            estimates={
                "as_is_value_inr": None,
                "repair_cost_inr": None,
                "after_repair_value_inr": None,
                "net_gain_inr": None,
                "part_value_inr": part_val,
            },
            harvest={"parts": [], "total_value_inr": None},
            partner_ids=partner_ids,
            action_type=get_action_type(path),
            rule_reason=reason,
        )

    # Whole device valuation
    dev_info = get_device_info(device_class)
    new_price = int(dev_info["new_price_inr"]) if dev_info else 10000
    cat = (dev_info["category"] if dev_info else category or "phone").lower()

    age_mult = get_age_multiplier(age_years)
    current_grade_mult = get_grade_multiplier(grade_letter)

    # Rule 3: as_is_value = new_price * age_multiplier * current_grade_multiplier
    as_is_value = int(round(new_price * age_mult * current_grade_mult))

    # Rule 4: Repairable faults
    repair_costs_table = get_repairable_faults_for_category(cat)
    has_unrepairable = any(f == "other_unrepairable" or f not in repair_costs_table for f in faults)

    repair_cost = None
    after_repair_value = None
    net_gain = None

    # Rule 5: If there are repairable faults and no unrepairable ones
    if faults and not has_unrepairable and all(f in repair_costs_table for f in faults):
        total_midpoint = 0.0
        worst_rank = 5  # Start from A
        for f in faults:
            entry = repair_costs_table[f]
            midpoint = (entry["cost_min"] + entry["cost_max"]) / 2.0
            total_midpoint += midpoint
            fault_grade = entry["grade_after_repair"]
            fault_rank = GRADE_RANKS.get(fault_grade, 4)
            if fault_rank < worst_rank:
                worst_rank = fault_rank

        repair_cost = int(round(total_midpoint))
        grade_after_repair = RANK_TO_GRADE.get(worst_rank, "B")
        grade_after_repair_mult = get_grade_multiplier(grade_after_repair)
        after_repair_value = int(round(new_price * age_mult * grade_after_repair_mult))
        net_gain = int(round(after_repair_value - repair_cost - as_is_value))

    # Pre-calculate harvest value for parts salvage
    cat_parts = get_parts_for_category(cat)
    harvest_parts_list = []
    total_harvest_val = 0
    for p in cat_parts:
        if p["part"] not in damaged_parts:
            val = p["salvage_value_inr"]
            is_tested = bool(p["visible_in_photo"])
            harvest_parts_list.append({
                "part": p["part"],
                "value_inr": val,
                "tested": is_tested,
            })
            total_harvest_val += val

    # Rule 6: If net_gain >= 500 -> repair
    if net_gain is not None and net_gain >= 500:
        path = "repair"
        reason = f"Repairing faults costs Rs {repair_cost:,} and yields an after-repair value of Rs {after_repair_value:,}, generating a net gain of Rs {net_gain:,} over as-is value (>= Rs 500)."

    # Rule 7: Else if grade is A, B or C and as_is_value >= 3000 -> resell
    elif grade_letter in ["A", "B", "C"] and as_is_value >= 3000:
        path = "resell"
        reason = f"Working device in grade {grade_letter} with as-is value Rs {as_is_value:,} meets the resale threshold (>= Rs 3,000)."

    # Rule 8: Else if grade is A, B or C (device still works) -> donate
    elif grade_letter in ["A", "B", "C"]:
        path = "donate"
        reason = f"Working device in grade {grade_letter} with as-is value Rs {as_is_value:,} is below resale floor, making it ideal for social donation."

    # Rule 9: Else if grade is D or E and harvest_value >= 1000 -> harvest_parts
    elif grade_letter in ["D", "E"] and total_harvest_val >= 1000:
        path = "harvest_parts"
        reason = f"Non-working device in grade {grade_letter} has Rs {total_harvest_val:,} in salvageable components (>= Rs 1,000)."

    # Rule 10: Else -> recycle
    else:
        path = "recycle"
        reason = f"Device in grade {grade_letter} with minimal salvage value is routed to certified material recycling."

    # Harvest data is only populated for harvest_parts cases per Section 10
    harvest_data = {
        "parts": harvest_parts_list if path == "harvest_parts" else [],
        "total_value_inr": total_harvest_val if path == "harvest_parts" else None,
    }

    partner_ids = match_partners(path, cat, input_type="device")

    return ValuationResult(
        path=path,
        estimates={
            "as_is_value_inr": as_is_value,
            "repair_cost_inr": repair_cost,
            "after_repair_value_inr": after_repair_value,
            "net_gain_inr": net_gain,
            "part_value_inr": None,
        },
        harvest=harvest_data,
        partner_ids=partner_ids,
        action_type=get_action_type(path),
        rule_reason=reason,
    )
