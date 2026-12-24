"""Unit tests for Second Life AI valuation and decision rules."""

import pytest
from langgraph_app.rules import calculate_valuation, match_partners


def test_tc1_repair():
    """TC1: Mid-range phone, 2.5 years, cracked screen, touch patchy -> repair."""
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_mid",
        part_type=None,
        age_years=2.5,
        grade="D",
        faults=["screen_crack"],
        damaged_parts=["phone_screen"],
    )

    assert result.path == "repair"
    assert result.estimates["as_is_value_inr"] == 2400
    assert result.estimates["repair_cost_inr"] == 2000
    assert result.estimates["after_repair_value_inr"] == 6800
    assert result.estimates["net_gain_inr"] == 2400
    assert result.partner_ids == ["P01"]


def test_tc2_donate():
    """TC2: Budget laptop, ~8 years, broken hinge, slow storage -> donate."""
    result = calculate_valuation(
        input_type="device",
        category="laptop",
        device_class="laptop_budget",
        part_type=None,
        age_years=8.0,
        grade="C",
        faults=["hinge_broken", "slow_storage"],
        damaged_parts=[],
    )

    assert result.path == "donate"
    assert result.estimates["as_is_value_inr"] == 2100
    assert result.estimates["repair_cost_inr"] == 4850
    assert result.estimates["after_repair_value_inr"] == 2975
    assert result.estimates["net_gain_inr"] == -3975
    assert result.partner_ids == ["P03"]


def test_tc5_harvest_parts():
    """TC5: Budget laptop, ~6 years, liquid spill (unrepairable), screen & charger intact -> harvest_parts."""
    result = calculate_valuation(
        input_type="device",
        category="laptop",
        device_class="laptop_budget",
        part_type=None,
        age_years=6.0,
        grade="E",
        faults=["other_unrepairable"],
        damaged_parts=[],
    )

    assert result.path == "harvest_parts"
    assert result.harvest["total_value_inr"] == 4400
    assert result.partner_ids == ["P07", "P05"]

    # Verify untested flag
    untested_parts = {p["part"]: p["tested"] for p in result.harvest["parts"]}
    assert untested_parts["ram_stick"] is False
    assert untested_parts["ssd"] is False
    assert untested_parts["laptop_battery"] is False
    assert untested_parts["laptop_charger"] is True
    assert untested_parts["laptop_screen"] is True


def test_tc6_loose_part_resell():
    """TC6: Loose laptop RAM stick, clean, grade B -> resell (spare part)."""
    result = calculate_valuation(
        input_type="part",
        category="laptop",
        device_class=None,
        part_type="ram_stick",
        age_years=None,
        grade="B",
    )

    assert result.path == "resell"
    assert result.estimates["part_value_inr"] == 680  # 800 * 0.85
    assert result.estimates["as_is_value_inr"] is None
    assert result.partner_ids == ["P07"]


def test_hazard_always_recycle():
    """Hazard presence forces immediate path = recycle with null estimates."""
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_budget",
        part_type=None,
        age_years=1.0,
        grade="A",
        hazard_present=True,
        hazard_type="swollen_battery",
    )

    assert result.path == "recycle"
    assert result.estimates["as_is_value_inr"] is None
    assert result.estimates["repair_cost_inr"] is None
    assert result.partner_ids == ["P05"]


def test_unrepairable_fault_removes_repair_option():
    """Any fault not in repair_costs removes repair option."""
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_flagship",
        part_type=None,
        age_years=0.5,
        grade="D",
        faults=["screen_crack", "other_unrepairable"],
    )

    assert result.estimates["repair_cost_inr"] is None
    assert result.estimates["net_gain_inr"] is None
    assert result.path != "repair"


def test_damaged_visible_part_omitted_from_harvest():
    """Visible parts identified as damaged are excluded from harvest value."""
    result = calculate_valuation(
        input_type="device",
        category="laptop",
        device_class="laptop_budget",
        part_type=None,
        age_years=6.0,
        grade="E",
        faults=["other_unrepairable"],
        damaged_parts=["laptop_screen"],
    )

    # 4400 total - 1500 screen = 2900
    assert result.path == "harvest_parts"
    assert result.harvest["total_value_inr"] == 2900
    harvested_names = [p["part"] for p in result.harvest["parts"]]
    assert "laptop_screen" not in harvested_names


def test_low_value_harvest_goes_to_recycle():
    """Grade D device whose salvageable parts total < 1000 goes to recycle."""
    # phone parts: screen(900), battery(250), camera(400), charger(150)
    # If screen is damaged, total remaining = 800 < 1000
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_budget",
        part_type=None,
        age_years=4.0,
        grade="D",
        faults=["other_unrepairable"],
        damaged_parts=["phone_screen"],
    )

    assert result.path == "recycle"
    assert result.partner_ids == ["P05"]


def test_tc3_hazard_swollen_battery():
    """TC3: Budget phone with swollen battery -> recycle, safety alert, null estimates."""
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_budget",
        part_type=None,
        age_years=1.0,
        grade="E",
        hazard_present=True,
        hazard_type="swollen_battery",
    )
    assert result.path == "recycle"
    assert result.estimates["as_is_value_inr"] is None
    assert result.estimates["repair_cost_inr"] is None
    assert result.estimates["after_repair_value_inr"] is None
    assert result.estimates["net_gain_inr"] is None
    assert result.estimates["part_value_inr"] is None
    assert result.partner_ids == ["P05"]
    assert result.action_type == "recycler_pickup"


def test_tc4_accessory_donate():
    """TC4: Electronic accessory (earbuds/power bank), 3 yrs, grade C -> donate."""
    result = calculate_valuation(
        input_type="device",
        category="accessory",
        device_class="earbuds",
        part_type=None,
        age_years=3.0,
        grade="C",
        faults=[],
        damaged_parts=[],
    )
    # earbuds: new_price 3000 * 0.25 (3-5yr) * 0.60 (grade C) = 450 < 3000 -> donate
    assert result.path == "donate"
    assert result.estimates["as_is_value_inr"] == 450
    assert result.estimates["repair_cost_inr"] is None
    assert result.partner_ids == ["P03"] or len(result.partner_ids) > 0


@pytest.mark.parametrize("hazard", [
    "swollen_battery",
    "leaking_battery",
    "cracked_crt",
    "broken_mercury_lamp",
    "burn_marks"
])
def test_all_hazards_route_to_recycle(hazard):
    """Every hazard in hazards.csv forces immediate path = recycle."""
    result = calculate_valuation(
        input_type="device",
        category="laptop",
        device_class="laptop_budget",
        part_type=None,
        age_years=0.5,
        grade="A",
        hazard_present=True,
        hazard_type=hazard,
    )
    assert result.path == "recycle"
    assert result.estimates["as_is_value_inr"] is None
    assert result.partner_ids == ["P05"]


def test_loose_part_low_value_recycle():
    """Loose part with salvage * grade < 300 routes to recycle."""
    # phone_charger: salvage 150 * grade B 0.85 = 128 < 300
    result = calculate_valuation(
        input_type="part",
        category="phone",
        device_class=None,
        part_type="phone_charger",
        age_years=None,
        grade="B",
    )
    assert result.path == "recycle"
    assert result.estimates["part_value_inr"] == 128
    assert result.partner_ids == ["P05"]


def test_loose_part_grade_e_recycle():
    """Loose part in grade D or E routes to recycle regardless of value."""
    # ssd: salvage 1200 * grade D 0.30 = 360 (>= 300), but grade is D -> recycle
    result = calculate_valuation(
        input_type="part",
        category="laptop",
        device_class=None,
        part_type="ssd",
        age_years=None,
        grade="D",
    )
    assert result.path == "recycle"
    assert result.estimates["part_value_inr"] == 360
    assert result.partner_ids == ["P05"]


def test_device_resell_path():
    """Device in grade A/B/C with as_is >= 3000 and no repair needed routes to resell."""
    # phone_flagship: 60000 * 0.70 (<1yr) * 1.00 (grade A) = 42000 >= 3000 -> resell
    result = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_flagship",
        part_type=None,
        age_years=0.5,
        grade="A",
        faults=[],
    )
    assert result.path == "resell"
    assert result.estimates["as_is_value_inr"] == 42000
    assert result.partner_ids == []  # Direct user resale (no partner)


def test_repair_net_gain_boundary():
    """Net gain >= 500 routes to repair; net gain < 500 does not route to repair."""
    # phone_mid: new_price 20000, age 2.5 (0.40).
    # screen_crack: cost midpoint (1200+2800)/2 = 2000. grade_after = B (0.85).
    # after_repair_value = 20000 * 0.40 * 0.85 = 6800.
    # grade D (0.30): as_is = 20000 * 0.40 * 0.30 = 2400.
    # net_gain = 6800 - 2000 - 2400 = 2400 >= 500 -> repair
    res_repair = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_mid",
        part_type=None,
        age_years=2.5,
        grade="D",
        faults=["screen_crack"],
    )
    assert res_repair.path == "repair"
    assert res_repair.estimates["net_gain_inr"] == 2400

    # If grade was B initially: as_is = 20000 * 0.40 * 0.85 = 6800.
    # net_gain = 6800 - 2000 - 6800 = -2000 < 500 -> resell (as_is 6800 >= 3000)
    res_no_repair = calculate_valuation(
        input_type="device",
        category="phone",
        device_class="phone_mid",
        part_type=None,
        age_years=2.5,
        grade="B",
        faults=["screen_crack"],
    )
    assert res_no_repair.path == "resell"


def test_partner_matching():
    """Test pure-Python partner matching for all paths."""
    from langgraph_app.rules import match_partners, get_action_type

    assert match_partners("repair", "phone") == ["P01"]
    assert match_partners("repair", "laptop") == ["P02"]
    assert match_partners("donate", "laptop") == ["P03"]
    assert match_partners("donate", "phone") == ["P04"]
    assert match_partners("recycle", "phone") == ["P05"]
    assert match_partners("harvest_parts", "laptop") == ["P07", "P05"]
    assert match_partners("resell", "laptop", input_type="part") == ["P07"]
    assert match_partners("resell", "phone", input_type="device") == []

    assert get_action_type("repair") == "repair_shortlist"
    assert get_action_type("resell") == "resale_listing"
    assert get_action_type("donate") == "ngo_match"
    assert get_action_type("harvest_parts") == "parts_harvest_list"
    assert get_action_type("recycle") == "recycler_pickup"

