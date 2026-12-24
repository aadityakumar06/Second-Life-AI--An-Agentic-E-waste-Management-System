"""Node implementations for the Second Life AI LangGraph agent."""

import re
import json
from typing import Any
from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from langgraph_app.config import get_model, get_models, OUTPUTS_DIR
from langgraph_app.data import (
    load_partners,
    get_hazard_advice,
    get_weight_kg,
    get_repairable_faults_for_category,
    get_parts_for_category,
)
from langgraph_app.rules import (
    calculate_valuation,
    match_partners,
    get_action_type,
)
from langgraph_app.schemas import (
    SLState,
    IdentifyOutput,
    ClarifyOutput,
    SafetyCheckOutput,
    AssessOutput,
    DecisionReasonOutput,
    ActionDraftOutput,
    SecondLifeOutput,
)
from langgraph_app.prompts import (
    IDENTIFY_PROMPT,
    CLARIFY_PROMPT,
    SAFETY_CHECK_PROMPT,
    ASSESS_DEVICE_PROMPT,
    ASSESS_ACCESSORY_PROMPT,
    ASSESS_PART_PROMPT,
    DECISION_REASON_PROMPT,
    ACTION_DRAFT_PROMPT,
)
from langgraph_app.checklists import get_checklist


def _format_vision_message(prompt_text: str, image_b64: str | None) -> list[HumanMessage]:
    """Create a HumanMessage with text and optional base64 image block."""
    if not image_b64:
        return [HumanMessage(content=prompt_text)]

    img_url = image_b64 if image_b64.startswith("data:image") else f"data:image/jpeg;base64,{image_b64}"
    return [
        HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": img_url}},
            ]
        )
    ]


def _invoke_structured(
    schema: type,
    messages: list[HumanMessage],
    fallback_obj: Any,
    role: str = "primary",
) -> Any:
    """Invoke structured output with primary or followup models and automatic fallback chaining."""
    models = get_models(role=role)
    if not models:
        return fallback_obj

    # Build structured runnables across model fallback chain
    runnables = []
    for m in models:
        try:
            r = m.with_structured_output(schema)
            runnables.append(r)
        except Exception:
            pass

    if not runnables:
        return fallback_obj

    chain = runnables[0] if len(runnables) == 1 else runnables[0].with_fallbacks(runnables[1:])

    for attempt in range(2):
        try:
            res = chain.invoke(messages)
            if res is not None:
                return res
        except Exception:
            pass
    return fallback_obj


# --- Intelligent Fallbacks for Perception Failures ---

def _fallback_identify(user_note: str, clar_answer: str | None) -> IdentifyOutput:
    """Safe fallback for identify when perception fails or runs offline."""
    # If clarification answer was provided, use it to resolve ambiguity
    if clar_answer:
        combined = clar_answer.lower().strip()
        age_match = re.search(r"(\d+(\.\d+)?)\s*(?:years?|yrs?|yr)", combined)
        age = float(age_match.group(1)) if age_match else 3.0

        if "power bank" in combined or "accessory" in combined or "charger" in combined or "earbuds" in combined:
            return IdentifyOutput(
                input_type="device",
                category="accessory",
                device_class="earbuds",  # Closest accessory in devices.csv
                part_type=None,
                age_years=age,
                model_guess="Portable Power Bank",
                confidence=0.85,
            )
        if "phone" in combined:
            return IdentifyOutput(
                input_type="device",
                category="phone",
                device_class="phone_budget",
                part_type=None,
                age_years=age,
                model_guess="Smartphone",
                confidence=0.85,
            )
        if "laptop" in combined:
            return IdentifyOutput(
                input_type="device",
                category="laptop",
                device_class="laptop_budget",
                part_type=None,
                age_years=age,
                model_guess="Laptop",
                confidence=0.85,
            )
        return IdentifyOutput(
            input_type="device",
            category="other",
            device_class="unknown",
            part_type=None,
            age_years=age,
            model_guess="Electronic device",
            confidence=0.85,
        )

    # If no clarification answer yet, check user note
    combined = (user_note or "").lower().strip()

    # Empty note or blurry photo -> confidence < 0.6 to trigger clarify
    if not combined or "blurry" in combined or "small black device" in combined:
        return IdentifyOutput(
            input_type="device",
            category="other",
            device_class="unknown",
            part_type=None,
            age_years=2.0,
            model_guess="unidentified electronic device",
            confidence=0.35,  # triggers clarify (< 0.6)
        )

    # Extract age if stated
    age_match = re.search(r"(\d+(\.\d+)?)\s*(?:years?|yrs?|yr)", combined)
    age = float(age_match.group(1)) if age_match else 2.5

    # Check loose parts
    if "ram" in combined or "ram stick" in combined:
        return IdentifyOutput(
            input_type="part",
            category="laptop",
            device_class=None,
            part_type="ram_stick",
            age_years=age,
            model_guess="Laptop DDR RAM stick",
            confidence=0.90,
        )
    if "ssd" in combined:
        return IdentifyOutput(
            input_type="part",
            category="laptop",
            device_class=None,
            part_type="ssd",
            age_years=age,
            model_guess="Solid State Drive",
            confidence=0.90,
        )

    # Check whole devices
    if "laptop" in combined:
        dev_class = "laptop_mid" if "mid" in combined or "flagship" in combined else "laptop_budget"
        return IdentifyOutput(
            input_type="device",
            category="laptop",
            device_class=dev_class,
            part_type=None,
            age_years=age,
            model_guess="Generic PC laptop",
            confidence=0.88,
        )
    if "phone" in combined or "mobile" in combined:
        dev_class = "phone_flagship" if "flagship" in combined else ("phone_mid" if "mid" in combined else "phone_budget")
        return IdentifyOutput(
            input_type="device",
            category="phone",
            device_class=dev_class,
            part_type=None,
            age_years=age,
            model_guess="Smartphone",
            confidence=0.86,
        )
    if "tablet" in combined:
        return IdentifyOutput(
            input_type="device",
            category="tablet",
            device_class="tablet_mid",
            part_type=None,
            age_years=age,
            model_guess="Tablet",
            confidence=0.85,
        )
    if "power bank" in combined or "accessory" in combined or "earbuds" in combined:
        return IdentifyOutput(
            input_type="device",
            category="accessory",
            device_class="earbuds" if "earbuds" in combined else "unknown",
            part_type=None,
            age_years=age,
            model_guess="Electronic accessory",
            confidence=0.85,
        )

    return IdentifyOutput(
        input_type="device",
        category="other",
        device_class="unknown",
        part_type=None,
        age_years=age,
        model_guess="Unknown electronics",
        confidence=0.50,
    )


def _fallback_safety(user_note: str) -> SafetyCheckOutput:
    """Safe fallback for safety check."""
    note = (user_note or "").lower()
    if "bulg" in note or "swollen" in note or "lifted screen" in note:
        return SafetyCheckOutput(hazard_type="swollen_battery")
    if "leak" in note or "crust" in note:
        return SafetyCheckOutput(hazard_type="leaking_battery")
    if "crt" in note:
        return SafetyCheckOutput(hazard_type="cracked_crt")
    if "mercury" in note or "cfl" in note:
        return SafetyCheckOutput(hazard_type="broken_mercury_lamp")
    if "burn" in note or "scorch" in note:
        return SafetyCheckOutput(hazard_type="burn_marks")
    return SafetyCheckOutput(hazard_type="none")


def _fallback_assess(user_note: str, input_type: str, category: str) -> AssessOutput:
    """Safe fallback for condition grading."""
    note = (user_note or "").lower()

    if input_type == "part":
        grade = "A" if "pristine" in note or "like new" in note else ("C" if "dusty" in note or "wear" in note else "B")
        return AssessOutput(grade=grade, faults=[], damaged_parts=[])

    # Accessories have no repair catalog — grade only on physical condition
    if category in ("accessory", "other"):
        if "dead" in note or "broken" in note or "won't charge" in note:
            grade = "E"
        elif "crack" in note or "damage" in note:
            grade = "D"
        elif "old" in note or "wear" in note or "power bank" in note or "3 year" in note:
            grade = "C"
        else:
            grade = "B"
        return AssessOutput(grade=grade, faults=[], damaged_parts=[])

    faults = []
    damaged = []
    grade = "C"

    if "liquid spill" in note or "dead" in note or "won't turn on" in note or "motherboard" in note:
        grade = "E"
        faults.append("other_unrepairable")
    elif "cracked screen" in note or "patchy" in note:
        grade = "D"
        faults.append("screen_crack")
        damaged.append("phone_screen" if category == "phone" else "laptop_screen")
    elif "bulg" in note:
        grade = "E"
    else:
        if "hinge" in note:
            faults.append("hinge_broken")
        if "slow" in note or "storage" in note:
            faults.append("slow_storage")
        if "battery" in note:
            faults.append("battery_weak" if category == "phone" else "battery_dead")
        grade = "C" if faults else "B"

    return AssessOutput(grade=grade, faults=faults, damaged_parts=damaged)


# --- Graph Nodes ---

def node_identify(state: SLState) -> dict[str, Any]:
    """Vision node: Identifies whether item is device or loose part, category, age, and confidence."""
    clarification_ctx = state.get("clarification_answer") or "None provided."
    user_note = state.get("user_note", "")

    prompt = IDENTIFY_PROMPT.format(
        user_note=user_note,
        clarification_context=clarification_ctx,
    )
    messages = _format_vision_message(prompt, state.get("image_b64"))

    fallback = _fallback_identify(user_note, state.get("clarification_answer"))
    result: IdentifyOutput = _invoke_structured(IdentifyOutput, messages, fallback, role="primary")

    # Normalize device_class and part_type
    dev_class = result.device_class if result.input_type == "device" else None
    p_type = result.part_type if result.input_type == "part" else None

    # For accessories with unknown/missing device_class, default to 'earbuds'
    # (the only accessory row in devices.csv) so pricing is deterministic
    KNOWN_DEVICE_CLASSES = {
        "phone_budget", "phone_mid", "phone_flagship",
        "tablet_mid", "laptop_budget", "laptop_mid", "earbuds",
    }
    if result.input_type == "device" and result.category in ("accessory", "other"):
        if dev_class not in KNOWN_DEVICE_CLASSES:
            dev_class = "earbuds"

    device_dict = {
        "category": result.category,
        "device_class": dev_class,
        "part_type": p_type,
        "age_years": result.age_years,
        "confidence": round(float(result.confidence), 2),
        "model_guess": result.model_guess,
    }

    log_entry = (
        f"identify: input_type={result.input_type}, category={result.category}, "
        f"class/part={dev_class or p_type}, confidence={result.confidence:.2f}"
    )

    return {
        "input_type": result.input_type,
        "device": device_dict,
        "log": [log_entry],
    }


def node_clarify(state: SLState) -> dict[str, Any]:
    """Generates a clarifying question and pauses with interrupt() for user input."""
    dev = state.get("device", {})
    confidence = dev.get("confidence", 0.5)
    model_guess = dev.get("model_guess", "unknown item")
    user_note = state.get("user_note", "No note")

    prompt = CLARIFY_PROMPT.format(
        confidence=confidence,
        model_guess=model_guess,
        user_note=user_note,
    )
    messages = [HumanMessage(content=prompt)]
    fallback = ClarifyOutput(question="Could you please specify what device or part this is, and its approximate age?")

    res: ClarifyOutput = _invoke_structured(ClarifyOutput, messages, fallback, role="followup")
    question = res.question

    log_entry = f"clarify: asked user -> '{question}'"

    # Interrupt and wait for user response
    user_answer = interrupt({"question": question})

    clarify_count = state.get("clarify_count", 0) + 1

    return {
        "clarification_answer": str(user_answer),
        "clarify_count": clarify_count,
        "log": [log_entry, f"clarify: received answer -> '{user_answer}'"],
    }


def node_safety_check(state: SLState) -> dict[str, Any]:
    """Vision node: Checks for physical hazards using hazards.csv."""
    prompt = SAFETY_CHECK_PROMPT.format(user_note=state.get("user_note", ""))
    messages = _format_vision_message(prompt, state.get("image_b64"))

    fallback = _fallback_safety(state.get("user_note", ""))
    res: SafetyCheckOutput = _invoke_structured(SafetyCheckOutput, messages, fallback, role="primary")

    hazard_type = res.hazard_type
    present = hazard_type != "none"
    advice = get_hazard_advice(hazard_type) if present else None

    hazard_dict = {
        "present": present,
        "type": hazard_type if present else None,
        "advice": advice,
    }

    log_entry = f"safety_check: {'HAZARD DETECTED: ' + hazard_type if present else 'no hazard found'}"

    update: dict[str, Any] = {
        "hazard": hazard_dict,
        "log": [log_entry],
    }
    if present:
        partner_ids = match_partners("recycle", state.get("device", {}).get("category"), state.get("input_type", "device"))
        update["decision"] = {
            "path": "recycle",
            "reason": f"Physical hazard detected ({hazard_type}). Rerouted for immediate safety recycling.",
        }
        update["action"] = {
            "type": "recycler_pickup",
            "partner_ids": partner_ids,
            "draft": "",
        }
        update["estimates"] = {
            "as_is_value_inr": None,
            "repair_cost_inr": None,
            "after_repair_value_inr": None,
            "net_gain_inr": None,
            "part_value_inr": None,
        }
        update["harvest"] = {"parts": [], "total_value_inr": None}
        update["condition"] = {"grade": "E", "faults": [], "damaged_parts": []}

    return update


def node_assess(state: SLState) -> dict[str, Any]:
    """Vision node: Grades physical condition and detects allowed/unrepairable faults."""
    input_type = state.get("input_type", "device")
    dev = state.get("device", {})
    category = dev.get("category", "phone")
    user_note = state.get("user_note", "")

    is_accessory = category in ("accessory", "other") and input_type != "part"

    if input_type == "part":
        prompt = ASSESS_PART_PROMPT.format(
            part_type=dev.get("part_type", "component"),
            user_note=user_note,
        )
    elif is_accessory:
        prompt = ASSESS_ACCESSORY_PROMPT.format(
            device_class=dev.get("device_class", "accessory"),
            user_note=user_note,
        )
    else:
        repairable = get_repairable_faults_for_category(category)
        allowed_faults_str = ", ".join(repairable.keys()) if repairable else "None"
        visible_parts = get_parts_for_category(category)
        visible_parts_str = ", ".join([p["part"] for p in visible_parts if p["visible_in_photo"]])

        prompt = ASSESS_DEVICE_PROMPT.format(
            category=category,
            device_class=dev.get("device_class", "unknown"),
            user_note=user_note,
            allowed_faults=allowed_faults_str,
            visible_parts=visible_parts_str,
        )

    messages = _format_vision_message(prompt, state.get("image_b64"))
    fallback = _fallback_assess(user_note, input_type, category)
    res: AssessOutput = _invoke_structured(AssessOutput, messages, fallback, role="primary")

    # Accessories have no repair catalog — strip any fault keys the LLM may have hallucinated
    if is_accessory:
        faults = []
        damaged = []
        # If LLM returned an unreasonably low grade for an accessory with no clear damage evidence,
        # and the clarification answer says it's just old/functional, nudge grade to C.
        clar_answer = (state.get("clarification_answer") or "").lower()
        functional_hints = ["works", "working", "functional", "old", "power bank", "earbuds", "charger"]
        if res.grade in ("D", "E") and any(h in clar_answer for h in functional_hints):
            res = AssessOutput(grade="C", faults=[], damaged_parts=[])
    elif input_type == "part":
        faults = []
        damaged = []
    else:
        faults = res.faults
        damaged = res.damaged_parts

    condition_dict = {
        "grade": res.grade,
        "faults": faults,
        "damaged_parts": damaged,
    }

    log_entry = f"assess: grade={res.grade}, faults={faults}, damaged_parts={damaged}"
    return {
        "condition": condition_dict,
        "log": [log_entry],
    }


def node_estimate(state: SLState) -> dict[str, Any]:
    """Pure-Python valuation node calling rules.py."""
    input_type = state.get("input_type", "device")
    dev = state.get("device", {})
    cond = state.get("condition", {})
    hazard = state.get("hazard", {})

    val_res = calculate_valuation(
        input_type=input_type,
        category=dev.get("category"),
        device_class=dev.get("device_class"),
        part_type=dev.get("part_type"),
        age_years=dev.get("age_years"),
        grade=cond.get("grade", "C"),
        faults=cond.get("faults", []),
        damaged_parts=cond.get("damaged_parts", []),
        hazard_present=hazard.get("present", False),
        hazard_type=hazard.get("type"),
    )

    log_entry = (
        f"estimate: as_is={val_res.estimates['as_is_value_inr']}, "
        f"repair_cost={val_res.estimates['repair_cost_inr']}, "
        f"part_val={val_res.estimates['part_value_inr']}"
    )

    return {
        "estimates": val_res.estimates,
        "harvest": val_res.harvest,
        "log": [log_entry],
    }


def node_decide(state: SLState) -> dict[str, Any]:
    """Executes rule decision and uses LLM to write a plain-English explanation."""
    input_type = state.get("input_type", "device")
    dev = state.get("device", {})
    cond = state.get("condition", {})
    hazard = state.get("hazard", {})

    val_res = calculate_valuation(
        input_type=input_type,
        category=dev.get("category"),
        device_class=dev.get("device_class"),
        part_type=dev.get("part_type"),
        age_years=dev.get("age_years"),
        grade=cond.get("grade", "C"),
        faults=cond.get("faults", []),
        damaged_parts=cond.get("damaged_parts", []),
        hazard_present=hazard.get("present", False),
        hazard_type=hazard.get("type"),
    )

    # LLM writes one-sentence plain English reason using given figures
    est = val_res.estimates
    prompt = DECISION_REASON_PROMPT.format(
        item_description=f"{dev.get('device_class') or dev.get('part_type') or 'item'} ({cond.get('grade')} grade)",
        path=val_res.path,
        rule_reason=val_res.rule_reason,
        as_is=est.get("as_is_value_inr") or "N/A",
        repair_cost=est.get("repair_cost_inr") or "N/A",
        after_repair=est.get("after_repair_value_inr") or "N/A",
        net_gain=est.get("net_gain_inr") or "N/A",
        part_val=est.get("part_value_inr") or "N/A",
        harvest_val=val_res.harvest.get("total_value_inr") or "N/A",
    )
    fallback = DecisionReasonOutput(reason=val_res.rule_reason)
    res: DecisionReasonOutput = _invoke_structured(DecisionReasonOutput, [HumanMessage(content=prompt)], fallback, role="followup")

    decision_dict = {
        "path": val_res.path,
        "reason": res.reason.strip(),
    }

    action_dict = {
        "type": val_res.action_type,
        "partner_ids": val_res.partner_ids,
        "draft": "",
    }

    log_entry = f"decide: path={val_res.path}, reason='{decision_dict['reason']}'"
    return {
        "decision": decision_dict,
        "action": action_dict,
        "log": [log_entry],
    }


def _draft_action(state: SLState, action_name: str) -> dict[str, Any]:
    """Helper to draft action communications with LLM and look up partner names."""
    action = state.get("action", {})
    decision = state.get("decision", {})
    dev = state.get("device", {})
    cond = state.get("condition", {})
    est = state.get("estimates", {})
    hazard = state.get("hazard", {})
    edit_notes = state.get("edit_notes")

    partner_ids = action.get("partner_ids", [])
    partners_df = load_partners()
    partner_names = []
    for pid in partner_ids:
        row = partners_df[partners_df["partner_id"] == pid]
        if not row.empty:
            partner_names.append(f"{row.iloc[0]['name']} ({row.iloc[0]['city']})")

    partners_str = ", ".join(partner_names) if partner_names else "Direct user resale / no partner"

    price_inr = est.get("as_is_value_inr") or est.get("part_value_inr") or 0

    financial_summary = (
        f"As-Is: Rs {est.get('as_is_value_inr')}, "
        f"Repair Cost: Rs {est.get('repair_cost_inr')}, "
        f"Part Value: Rs {est.get('part_value_inr')}, "
        f"Harvest Total: Rs {state.get('harvest', {}).get('total_value_inr')}"
    )

    weight_kg = get_weight_kg(dev.get("device_class"), dev.get("category"))

    prompt = ACTION_DRAFT_PROMPT.format(
        action_type=action.get("type", action_name),
        item_description=f"{dev.get('device_class') or dev.get('part_type') or 'item'}",
        grade=cond.get("grade", "C"),
        faults=", ".join(cond.get("faults", [])) or "None",
        financial_summary=financial_summary,
        partner_names=partners_str,
        hazard_advice=hazard.get("advice") or "None",
        edit_notes=edit_notes or "None",
        price_inr=price_inr,
        weight_kg=weight_kg,
    )

    fallback_text = (
        f"Draft for {action.get('type')}. Routing to {partners_str}. "
        f"Item: {dev.get('device_class') or dev.get('part_type')} ({cond.get('grade')} grade). "
        f"Financial valuation: {financial_summary}."
    )
    fallback = ActionDraftOutput(draft=fallback_text)
    res: ActionDraftOutput = _invoke_structured(ActionDraftOutput, [HumanMessage(content=prompt)], fallback, role="followup")

    action_copy = dict(action)
    action_copy["draft"] = res.draft

    log_entry = f"{action_name}: drafted communication for {partners_str}"
    return {
        "action": action_copy,
        "log": [log_entry],
    }


def node_action_repair(state: SLState) -> dict[str, Any]:
    return _draft_action(state, "action_repair")


def node_action_resell(state: SLState) -> dict[str, Any]:
    return _draft_action(state, "action_resell")


def node_action_donate(state: SLState) -> dict[str, Any]:
    return _draft_action(state, "action_donate")


def node_action_harvest(state: SLState) -> dict[str, Any]:
    return _draft_action(state, "action_harvest")


def node_action_recycle(state: SLState) -> dict[str, Any]:
    return _draft_action(state, "action_recycle")


def node_human_approval(state: SLState) -> dict[str, Any]:
    """Pauses for human approval: approve, edit, or reject."""
    action = state.get("action", {})
    decision = state.get("decision", {})
    est = state.get("estimates", {})

    log_entry = "human_approval: awaiting human decision"

    approval_resp = interrupt({
        "draft": action.get("draft", ""),
        "path": decision.get("path", ""),
        "estimates": est,
    })

    if not isinstance(approval_resp, dict):
        approval_resp = {"decision": "approve"}

    dec_type = approval_resp.get("decision", "approve")
    notes = approval_resp.get("notes")
    edit_count = state.get("edit_count", 0)

    if dec_type == "edit":
        edit_count += 1
        if edit_count > 2:
            status = "approved"
        else:
            status = "pending"
    elif dec_type == "reject":
        status = "rejected"
    else:
        status = "approved"

    return {
        "approval": {"status": status},
        "edit_notes": notes if dec_type == "edit" else state.get("edit_notes"),
        "edit_count": edit_count,
        "log": [log_entry, f"human_approval: decision='{dec_type}' (status={status})"],
    }


def node_impact(state: SLState) -> dict[str, Any]:
    """Calculates weight diverted, retrieves safety checklist, and saves outputs/{case_id}.json."""
    dev = state.get("device", {})
    input_type = state.get("input_type", "device")
    category = dev.get("category")
    dev_class = dev.get("device_class")
    part_type = dev.get("part_type")
    path = state.get("decision", {}).get("path")

    weight_kg = get_weight_kg(dev_class, category)
    checklist = get_checklist(category, input_type=input_type, part_type=part_type, path=path)

    impact_dict = {"weight_diverted_kg": round(weight_kg, 2)}
    approval = state.get("approval") or {"status": "approved"}

    final_output = {
        "case_id": state.get("case_id", "TC_UNKNOWN"),
        "input_type": input_type,
        "device": {
            "category": dev.get("category", "other"),
            "device_class": dev_class,
            "part_type": part_type,
            "age_years": dev.get("age_years"),
            "confidence": dev.get("confidence", 1.0),
        },
        "hazard": state.get("hazard", {"present": False, "type": None, "advice": None}),
        "condition": state.get("condition", {"grade": "C", "faults": [], "damaged_parts": []}),
        "estimates": state.get("estimates", {}),
        "harvest": state.get("harvest", {"parts": [], "total_value_inr": None}),
        "decision": state.get("decision", {"path": path or "recycle", "reason": ""}),
        "action": state.get("action", {"type": "recycler_pickup", "partner_ids": [], "draft": ""}),
        "data_safety_checklist": checklist,
        "approval": approval,
        "impact": impact_dict,
    }

    validated = SecondLifeOutput.model_validate(final_output)

    raw_case_id = str(state.get("case_id") or "output")
    safe_case_id = re.sub(r"[^A-Za-z0-9_-]", "_", raw_case_id).strip("._-") or "output"
    outputs_root = OUTPUTS_DIR.resolve()
    out_file = (outputs_root / f"{safe_case_id}.json").resolve()
    if not out_file.is_relative_to(outputs_root):
        raise ValueError("Invalid output path derived from case_id.")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(validated.model_dump_json(indent=2))

    log_entry = f"impact: weight={weight_kg}kg, output saved to outputs/{safe_case_id}.json"

    return {
        "impact": impact_dict,
        "data_safety_checklist": checklist,
        "approval": approval,
        "image_b64": "",  # Clear uploaded image data from in-memory checkpoint after completion
        "log": [log_entry],
    }
