"""Unit tests for checklists, data helpers, routing, and schema validation."""

import pytest
from langgraph_app.checklists import get_checklist
from langgraph_app.data import (
    get_device_info,
    get_age_multiplier,
    get_grade_multiplier,
    get_repairable_faults_for_category,
    get_parts_for_category,
    get_part_info,
    get_hazard_advice,
    get_weight_kg,
)
from langgraph_app.schemas import SecondLifeOutput
from langgraph_app.graph import (
    route_identify,
    route_safety,
    route_decision,
    route_approval,
)


def test_age_multipliers_all_bands():
    """Verify depreciation multipliers across all age bands."""
    assert get_age_multiplier(0.5) == 0.70   # under 1 yr
    assert get_age_multiplier(1.5) == 0.55   # 1 to 2 yr
    assert get_age_multiplier(2.5) == 0.40   # 2 to 3 yr
    assert get_age_multiplier(4.0) == 0.25   # 3 to 5 yr
    assert get_age_multiplier(6.0) == 0.10   # 5+ yr


def test_grade_multipliers_all_grades():
    """Verify condition grade multipliers."""
    assert get_grade_multiplier("A") == 1.00
    assert get_grade_multiplier("B") == 0.85
    assert get_grade_multiplier("C") == 0.60
    assert get_grade_multiplier("D") == 0.30
    assert get_grade_multiplier("E") == 0.05


def test_device_info_lookup():
    """Verify device info returns correct spec from devices.csv."""
    info = get_device_info("phone_flagship")
    assert info is not None
    assert info["new_price_inr"] == 60000
    assert info["category"] == "phone"

    assert get_device_info("nonexistent_device") is None


def test_part_info_lookup():
    """Verify part lookup from parts.csv."""
    ram = get_part_info("ram_stick")
    assert ram is not None
    assert ram["salvage_value_inr"] == 800
    assert ram["visible_in_photo"] is False

    screen = get_part_info("laptop_screen")
    assert screen is not None
    assert screen["salvage_value_inr"] == 1500
    assert screen["visible_in_photo"] is True


def test_hazard_advice():
    """Verify hazard advice lookup."""
    advice = get_hazard_advice("swollen_battery")
    assert advice is not None
    assert "Stop charging" in advice

    assert get_hazard_advice("none") is None
    assert get_hazard_advice(None) is None


def test_checklists():
    """Verify category checklists."""
    phone_chk = get_checklist("phone", path="donate")
    assert any("factory reset" in item.lower() for item in phone_chk)
    assert any("sim" in item.lower() for item in phone_chk)

    laptop_chk = get_checklist("laptop", path="resell")
    assert any("wipe" in item.lower() or "drive" in item.lower() for item in laptop_chk)
    assert any("back up" in item.lower() for item in laptop_chk)

    part_chk = get_checklist("laptop", input_type="part", part_type="ssd")
    assert any("wipe" in item.lower() or "drive" in item.lower() for item in part_chk)

    other_part_chk = get_checklist("laptop", input_type="part", part_type="ram_stick")
    assert any("no personal data" in item.lower() for item in other_part_chk)


def test_route_identify():
    """Low confidence (<0.6) with count < 2 routes to clarify; otherwise to safety_check."""
    state_low = {"device": {"confidence": 0.4}, "clarify_count": 0}
    assert route_identify(state_low) == "clarify"

    state_high = {"device": {"confidence": 0.8}, "clarify_count": 0}
    assert route_identify(state_high) == "safety_check"

    state_max_clarify = {"device": {"confidence": 0.4}, "clarify_count": 2}
    assert route_identify(state_max_clarify) == "safety_check"


def test_route_safety():
    """Hazard present routes directly to action_recycle; otherwise assess."""
    hazard_state = {"hazard": {"present": True, "type": "swollen_battery"}}
    assert route_safety(hazard_state) == "action_recycle"

    clean_state = {"hazard": {"present": False, "type": "none"}}
    assert route_safety(clean_state) == "assess"


def test_route_decision():
    """Decision path routes to corresponding action draft node."""
    assert route_decision({"decision": {"path": "repair"}}) == "action_repair"
    assert route_decision({"decision": {"path": "donate"}}) == "action_donate"
    assert route_decision({"decision": {"path": "resell"}}) == "action_resell"
    assert route_decision({"decision": {"path": "harvest_parts"}}) == "action_harvest"
    assert route_decision({"decision": {"path": "recycle"}}) == "action_recycle"


def test_route_approval():
    """Approval status determines next node."""
    assert route_approval({"approval": {"status": "approved"}}) == "impact"
    assert route_approval({"approval": {"status": "rejected"}}) == "impact"
    assert route_approval({"approval": {"status": "pending"}, "decision": {"path": "repair"}}) == "action_repair"
    assert route_approval({"approval": {"status": "pending"}, "decision": {"path": "donate"}}) == "action_donate"
    assert route_approval({"approval": {"status": "pending"}, "decision": {"path": "resell"}}) == "action_resell"
    assert route_approval({"approval": {"status": "pending"}, "decision": {"path": "harvest_parts"}}) == "action_harvest"
    assert route_approval({"approval": {"status": "pending"}, "decision": {"path": "recycle"}}) == "action_recycle"


def test_rejected_case_saves_output(tmp_path, monkeypatch):
    """Verify that a rejected case saves final JSON output with status='rejected'."""
    from langgraph_app.nodes import node_impact
    import langgraph_app.nodes as nodes_module

    monkeypatch.setattr(nodes_module, "OUTPUTS_DIR", tmp_path)

    state = {
        "case_id": "TC_REJECT_TEST",
        "input_type": "device",
        "device": {
            "category": "phone",
            "device_class": "phone_budget",
            "part_type": None,
            "age_years": 1.0,
            "confidence": 0.95,
        },
        "hazard": {"present": False, "type": None, "advice": None},
        "condition": {"grade": "C", "faults": [], "damaged_parts": []},
        "estimates": {"as_is_value_inr": 1000},
        "harvest": {"parts": [], "total_value_inr": None},
        "decision": {"path": "donate", "reason": "Test donation"},
        "action": {"type": "ngo_match", "partner_ids": ["P04"], "draft": "Draft"},
        "approval": {"status": "rejected"},
    }

    res = node_impact(state)
    assert res["approval"]["status"] == "rejected"
    out_file = tmp_path / "TC_REJECT_TEST.json"
    assert out_file.exists()


def test_second_life_output_schema():
    """Verify complete SecondLifeOutput schema validation."""
    data = {
        "case_id": "TC_TEST",
        "input_type": "device",
        "device": {
            "category": "phone",
            "device_class": "phone_budget",
            "part_type": None,
            "age_years": 1.0,
            "confidence": 0.95,
        },
        "hazard": {
            "present": False,
            "type": None,
            "advice": None,
        },
        "condition": {
            "grade": "B",
            "faults": [],
            "damaged_parts": [],
        },
        "estimates": {
            "as_is_value_inr": 5950,
            "repair_cost_inr": None,
            "after_repair_value_inr": None,
            "net_gain_inr": None,
            "part_value_inr": None,
        },
        "harvest": {
            "parts": [],
            "total_value_inr": None,
        },
        "decision": {
            "path": "resell",
            "reason": "Working device in grade B with as-is value Rs 5,950 meets the resale threshold.",
        },
        "action": {
            "type": "resale_listing",
            "partner_ids": [],
            "draft": "Sample listing draft text.",
        },
        "data_safety_checklist": ["Factory reset device", "Remove SIM card"],
        "approval": {
            "status": "approved",
        },
        "impact": {
            "weight_diverted_kg": 0.19,
        },
    }
    validated = SecondLifeOutput.model_validate(data)
    assert validated.case_id == "TC_TEST"
    assert validated.decision.path == "resell"


def test_node_impact_sanitizes_case_id_and_clears_image(tmp_path, monkeypatch):
    """Verify path-traversal case_id is sanitized and image_b64 is cleared after completion."""
    from langgraph_app.nodes import node_impact
    import langgraph_app.nodes as nodes_module

    monkeypatch.setattr(nodes_module, "OUTPUTS_DIR", tmp_path)

    state = {
        "case_id": "../../evil_path",
        "image_b64": "ZmFrZV9pbWFnZQ==",
        "input_type": "device",
        "device": {
            "category": "phone",
            "device_class": "phone_budget",
            "part_type": None,
            "age_years": 1.0,
            "confidence": 0.95,
        },
        "hazard": {"present": False, "type": None, "advice": None},
        "condition": {"grade": "C", "faults": [], "damaged_parts": []},
        "estimates": {"as_is_value_inr": 1000},
        "harvest": {"parts": [], "total_value_inr": None},
        "decision": {"path": "donate", "reason": "Test donation"},
        "action": {"type": "ngo_match", "partner_ids": ["P04"], "draft": "Draft"},
        "approval": {"status": "approved"},
    }

    res = node_impact(state)
    assert res["image_b64"] == ""
    saved_files = list(tmp_path.glob("*.json"))
    assert len(saved_files) == 1
    assert saved_files[0].resolve().is_relative_to(tmp_path.resolve())
    assert "evil_path" in saved_files[0].name
    assert not (tmp_path.parent.parent / "evil_path.json").exists()
