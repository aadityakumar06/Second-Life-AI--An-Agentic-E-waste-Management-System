"""Batch runner for test cases TC1 through TC6."""

import base64
import json
import uuid
from pathlib import Path
from langgraph.types import Command
from langgraph_app.config import TEST_CASES_DIR, OUTPUTS_DIR
from langgraph_app.graph import graph
from langgraph_app.schemas import SecondLifeOutput

# Pre-set interrupt answers per Section 11
CLARIFICATION_ANSWERS = {
    "TC1": "Mid-range phone, about 2.5 years old, cracked screen and touch patchy",
    "TC2": "Budget laptop, about 8 years old, broken hinge and slow storage but boots and works",
    "TC3": "Budget phone with a bulging back cover",
    "TC4": "It's a power bank, about 3 years old",
    "TC5": "Budget laptop, about 6 years old, dead after liquid spill, screen and charger intact",
    "TC6": "Loose laptop RAM stick, clean and undamaged",
}

EXPECTED_PATHS = {
    "TC1": "repair",
    "TC2": "donate",
    "TC3": "recycle",
    "TC4": "donate",
    "TC5": "harvest_parts",
    "TC6": "resell",
}


def load_case(case_num: int) -> tuple[str, str]:
    """Load case user note and image base64."""
    txt_path = TEST_CASES_DIR / f"tc{case_num}.txt"
    jpg_path = TEST_CASES_DIR / f"tc{case_num}.jpg"

    note = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
    image_b64 = ""
    if jpg_path.exists():
        with open(jpg_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

    return note, image_b64


def run_single_case(case_id: str, case_num: int) -> dict:
    """Execute a single test case from start to finish, handling all interrupts."""
    user_note, image_b64 = load_case(case_num)

    initial_state = {
        "case_id": case_id,
        "user_note": user_note,
        "image_b64": image_b64,
        "clarify_count": 0,
        "clarification_answer": None,
        "input_type": "device",
        "device": {},
        "hazard": {},
        "condition": {},
        "estimates": {},
        "harvest": {},
        "decision": {},
        "action": {},
        "edit_notes": None,
        "edit_count": 0,
        "approval": {"status": "pending"},
        "impact": {},
        "data_safety_checklist": [],
        "log": [],
    }

    config = {"configurable": {"thread_id": f"run_{case_id.lower()}_{uuid.uuid4().hex[:6]}"}}

    print(f"\n========================================================")
    print(f"Running {case_id}: Note: '{user_note}'")
    print(f"========================================================")

    # Launch graph
    graph.invoke(initial_state, config)

    # Resume any interrupts
    state = graph.get_state(config)
    while state.next:
        interrupts = []
        for task in state.tasks:
            if task.interrupts:
                interrupts.extend(task.interrupts)

        if not interrupts:
            break

        intr = interrupts[0].value
        if "question" in intr:
            question = intr["question"]
            answer = CLARIFICATION_ANSWERS.get(case_id, "Standard electronic device")
            print(f"[{case_id}] Interrupt: Clarification requested -> '{question}'")
            print(f"[{case_id}] Answering -> '{answer}'")
            graph.invoke(Command(resume=answer), config)

        elif "draft" in intr:
            path = intr.get("path")
            print(f"[{case_id}] Interrupt: Human approval requested for path '{path}'. Decision: APPROVE.")
            graph.invoke(Command(resume={"decision": "approve"}), config)

        state = graph.get_state(config)

    final_state = state.values
    decision = final_state.get("decision", {})
    actual_path = decision.get("path")
    expected_path = EXPECTED_PATHS.get(case_id)

    print(f"\n--- Execution Log for {case_id} ---")
    for line in final_state.get("log", []):
        print(f"  * {line}")

    print(f"\nResult: path = {actual_path} (Expected: {expected_path})")
    assert actual_path == expected_path, f"Path mismatch for {case_id}: got {actual_path}, expected {expected_path}"

    # Verify output JSON exists and validates against schema
    out_file = OUTPUTS_DIR / f"{case_id}.json"
    assert out_file.exists(), f"Output file {out_file} was not created!"
    data = json.loads(out_file.read_text(encoding="utf-8"))
    validated = SecondLifeOutput.model_validate(data)
    print(f"Output saved and validated: {out_file}")

    return data


def main():
    """Run all 6 test cases."""
    print("Starting Second Life AI batch test case runner (TC1 - TC6)...")
    results = {}
    for i in range(1, 7):
        case_id = f"TC{i}"
        results[case_id] = run_single_case(case_id, i)

    print("\n" + "=" * 56)
    print("ALL 6 TEST CASES COMPLETED SUCCESSFULLY!")
    print("=" * 56)
    for case_id, res in results.items():
        print(f"{case_id}: Path = {res['decision']['path']:<15} | Action = {res['action']['type']}")


if __name__ == "__main__":
    main()
