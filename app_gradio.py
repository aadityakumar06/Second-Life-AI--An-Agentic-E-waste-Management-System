"""Interactive Gradio demonstration application for Second Life AI."""

import base64
import io
import uuid
from typing import Generator
import gradio as gr
from PIL import Image
from langgraph.types import Command

from langgraph_app.graph import graph
from langgraph_app.data import load_partners


def pil_to_base64(img: Image.Image | None) -> str:
    """Convert PIL image to base64 jpeg string."""
    if img is None:
        return ""
    buffered = io.BytesIO()
    img.convert("RGB").save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def format_financials(est: dict, harvest: dict) -> str:
    """Format intermediate numbers cleanly."""
    lines = []
    if est.get("as_is_value_inr") is not None:
        lines.append(f"As-Is Value: Rs {est['as_is_value_inr']:,}")
    if est.get("repair_cost_inr") is not None:
        lines.append(f"Estimated Repair Cost: Rs {est['repair_cost_inr']:,}")
    if est.get("after_repair_value_inr") is not None:
        lines.append(f"After-Repair Value: Rs {est['after_repair_value_inr']:,}")
    if est.get("net_gain_inr") is not None:
        lines.append(f"Net Gain from Repair: Rs {est['net_gain_inr']:,}")
    if est.get("part_value_inr") is not None:
        lines.append(f"Component Value: Rs {est['part_value_inr']:,}")
    if harvest.get("total_value_inr") is not None:
        lines.append(f"Total Harvest Salvage Value: Rs {harvest['total_value_inr']:,}")
    return " | ".join(lines) if lines else "No financial figures applicable (Hazard / Recycling)."


def format_result_card(final_state: dict) -> tuple[str, list[list]]:
    """Format final result markdown and parts table."""
    decision = final_state.get("decision", {})
    action = final_state.get("action", {})
    impact = final_state.get("impact", {})
    dev = final_state.get("device", {})
    cond = final_state.get("condition", {})
    harvest = final_state.get("harvest", {})
    checklist = final_state.get("data_safety_checklist", [])
    approval = final_state.get("approval", {})

    partner_ids = action.get("partner_ids", [])
    partners_df = load_partners()
    partner_names = []
    for pid in partner_ids:
        row = partners_df[partners_df["partner_id"] == pid]
        if not row.empty:
            partner_names.append(f"**{row.iloc[0]['name']}** ({row.iloc[0]['city']})")
    partners_str = ", ".join(partner_names) if partner_names else "Direct user resale (No partner)"

    checklist_md = "\n".join([f"- [ ] {item}" for item in checklist]) if checklist else "None"

    status_badge = "✅ Approved" if approval.get("status") == "approved" else "❌ Rejected"

    card = f"""
## 🌿 Decision Outcome: **{decision.get('path', 'recycle').upper()}** ({status_badge})

**Item Identified:** {dev.get('device_class') or dev.get('part_type') or 'Electronic Item'} (Condition Grade: **{cond.get('grade', 'C')}**)  
**Algorithmic Reason:** {decision.get('reason')}  
**Assigned Partner(s):** {partners_str}  
**Environmental Impact:** Diverted **{impact.get('weight_diverted_kg', 0.19)} kg** of e-waste from landfill.

---
### 📝 Drafted Communication / Manifest
```text
{action.get('draft', '')}
```

---
### 🔒 Data Safety & Preparation Checklist
{checklist_md}
"""

    parts_rows = []
    if harvest.get("parts"):
        for p in harvest["parts"]:
            status_test = "Visual Check (Pass)" if p.get("tested") else "Untested (Check at buyer)"
            parts_rows.append([p.get("part"), f"Rs {p.get('value_inr'):,}", status_test])

    return card, parts_rows


def run_pipeline(image: Image.Image | None, note: str, thread_id: str):
    """Start or restart the LangGraph pipeline from initial inputs."""
    new_thread_id = f"session_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": new_thread_id}}

    image_b64 = pil_to_base64(image)
    initial_state = {
        "case_id": f"UI_{uuid.uuid4().hex[:4].upper()}",
        "user_note": note or "",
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

    log_acc = []

    # Stream graph updates
    for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_update in chunk.items():
            if "log" in node_update:
                for line in node_update["log"]:
                    log_acc.append(f"[{node_name}] {line}")
            yield (
                "\n".join(log_acc),
                gr.update(visible=False),  # clarify box
                gr.update(visible=False),  # approval box
                gr.update(visible=False),  # result box
                "",                        # question
                "",                        # approval path
                "",                        # approval numbers
                "",                        # approval draft
                "",                        # result markdown
                [],                        # parts data
                gr.update(visible=False),  # parts table
                new_thread_id,
            )

    # Check paused state
    state = graph.get_state(config)
    if state.next:
        interrupts = []
        for task in state.tasks:
            if task.interrupts:
                interrupts.extend(task.interrupts)

        if interrupts:
            intr = interrupts[0].value
            if "question" in intr:
                yield (
                    "\n".join(log_acc),
                    gr.update(visible=True),   # show clarify
                    gr.update(visible=False),
                    gr.update(visible=False),
                    intr["question"],
                    "",
                    "",
                    "",
                    "",
                    [],
                    gr.update(visible=False),
                    new_thread_id,
                )
                return

            if "draft" in intr:
                est = intr.get("estimates", {})
                harv = state.values.get("harvest", {})
                num_str = format_financials(est, harv)
                yield (
                    "\n".join(log_acc),
                    gr.update(visible=False),
                    gr.update(visible=True),   # show approval
                    gr.update(visible=False),
                    "",
                    f"Recommended Path: {intr.get('path', '').upper()}",
                    num_str,
                    intr.get("draft", ""),
                    "",
                    [],
                    gr.update(visible=False),
                    new_thread_id,
                )
                return

    # Finished without pauses
    card, parts_rows = format_result_card(state.values)
    show_table = bool(parts_rows)
    yield (
        "\n".join(log_acc),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        "",
        "",
        "",
        "",
        card,
        parts_rows,
        gr.update(visible=show_table),
        new_thread_id,
    )


def handle_clarify(answer: str, thread_id: str, current_log: str):
    """Resume graph from clarification question interrupt."""
    config = {"configurable": {"thread_id": thread_id}}
    log_acc = current_log.split("\n") if current_log else []

    for chunk in graph.stream(Command(resume=answer), config=config, stream_mode="updates"):
        for node_name, node_update in chunk.items():
            if "log" in node_update:
                for line in node_update["log"]:
                    log_acc.append(f"[{node_name}] {line}")
            yield (
                "\n".join(log_acc),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                "",
                "",
                "",
                "",
                [],
                gr.update(visible=False),
            )

    state = graph.get_state(config)
    if state.next:
        interrupts = []
        for task in state.tasks:
            if task.interrupts:
                interrupts.extend(task.interrupts)

        if interrupts:
            intr = interrupts[0].value
            if "draft" in intr:
                est = intr.get("estimates", {})
                harv = state.values.get("harvest", {})
                num_str = format_financials(est, harv)
                yield (
                    "\n".join(log_acc),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    "",
                    f"Recommended Path: {intr.get('path', '').upper()}",
                    num_str,
                    intr.get("draft", ""),
                    "",
                    [],
                    gr.update(visible=False),
                )
                return

    card, parts_rows = format_result_card(state.values)
    show_table = bool(parts_rows)
    yield (
        "\n".join(log_acc),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        "",
        "",
        "",
        "",
        card,
        parts_rows,
        gr.update(visible=show_table),
    )


def handle_approval(decision_type: str, notes: str, thread_id: str, current_log: str):
    """Resume graph from human approval interrupt."""
    config = {"configurable": {"thread_id": thread_id}}
    log_acc = current_log.split("\n") if current_log else []

    resume_payload = {"decision": decision_type, "notes": notes}

    for chunk in graph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
        for node_name, node_update in chunk.items():
            if "log" in node_update:
                for line in node_update["log"]:
                    log_acc.append(f"[{node_name}] {line}")
            yield (
                "\n".join(log_acc),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                "",
                "",
                "",
                "",
                [],
                gr.update(visible=False),
            )

    state = graph.get_state(config)
    # If edit cycled back to approval
    if state.next:
        interrupts = []
        for task in state.tasks:
            if task.interrupts:
                interrupts.extend(task.interrupts)
        if interrupts:
            intr = interrupts[0].value
            if "draft" in intr:
                est = intr.get("estimates", {})
                harv = state.values.get("harvest", {})
                num_str = format_financials(est, harv)
                yield (
                    "\n".join(log_acc),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    "",
                    f"Recommended Path: {intr.get('path', '').upper()} (Revision)",
                    num_str,
                    intr.get("draft", ""),
                    "",
                    [],
                    gr.update(visible=False),
                )
                return

    card, parts_rows = format_result_card(state.values)
    show_table = bool(parts_rows)
    yield (
        "\n".join(log_acc),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        "",
        "",
        "",
        "",
        card,
        parts_rows,
        gr.update(visible=show_table),
    )


# --- Build Gradio Interface ---

with gr.Blocks(title="Second Life AI - E-Waste Decision System") as demo:
    thread_state = gr.State("")

    gr.Markdown("# 🔄 Second Life AI: Agentic E-Waste Decision System")
    gr.Markdown(
        "Upload a photograph and a brief description of an old or broken device or loose electronic component. "
        "The system visually inspects the item, verifies safety hazards, evaluates repair & salvage economics, and drafts actionable recovery workflows."
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Item Photo")
            input_note = gr.Textbox(
                label="Item Note",
                placeholder="e.g. Mid-range phone, ~2.5 years, cracked screen, touch patchy",
                lines=2,
            )
            run_btn = gr.Button("🚀 Run Decision Flow", variant="primary", size="lg")

        with gr.Column(scale=1):
            log_panel = gr.Textbox(label="Agent Live Execution Log", lines=12, interactive=False)

    # --- Clarification Panel ---
    with gr.Group(visible=False) as clarify_group:
        gr.Markdown("### ❓ Step 2: Agent Clarification Required")
        clarify_q = gr.Textbox(label="Agent Question", interactive=False)
        clarify_a = gr.Textbox(label="Your Clarification Answer", placeholder="e.g. It's a power bank, about 3 years old")
        send_clarify_btn = gr.Button("Send Answer to Agent", variant="primary")

    # --- Human Approval Panel ---
    with gr.Group(visible=False) as approval_group:
        gr.Markdown("### ⏸️ Step 8: Human Review & Approval")
        approval_path_txt = gr.Textbox(label="Decision Path", interactive=False)
        approval_num_txt = gr.Textbox(label="Valuation & Cost Breakdown", interactive=False)
        approval_draft_txt = gr.Textbox(label="Drafted Communication / Listing", lines=5, interactive=False)
        edit_notes_box = gr.Textbox(label="Edit Notes (Required only if editing)", placeholder="e.g. Mention that charging cable is included")

        with gr.Row():
            approve_btn = gr.Button("✅ Approve Action", variant="primary")
            edit_btn = gr.Button("✏️ Request Edit with Notes")
            reject_btn = gr.Button("❌ Reject Action", variant="stop")

    # --- Final Outcome Panel ---
    with gr.Group(visible=False) as result_group:
        result_display = gr.Markdown()
        harvest_table = gr.DataFrame(
            headers=["Part", "Salvage Value (INR)", "Tested in Photo"],
            label="Salvageable Parts Manifest",
            visible=False,
        )

    gr.Markdown("--- \n*All prices and partners are simulated for demonstration. Nothing is booked.*")

    # Wire event handlers
    run_btn.click(
        fn=run_pipeline,
        inputs=[input_image, input_note, thread_state],
        outputs=[
            log_panel,
            clarify_group,
            approval_group,
            result_group,
            clarify_q,
            approval_path_txt,
            approval_num_txt,
            approval_draft_txt,
            result_display,
            harvest_table,
            harvest_table,
            thread_state,
        ],
    )

    send_clarify_btn.click(
        fn=handle_clarify,
        inputs=[clarify_a, thread_state, log_panel],
        outputs=[
            log_panel,
            clarify_group,
            approval_group,
            result_group,
            clarify_q,
            approval_path_txt,
            approval_num_txt,
            approval_draft_txt,
            result_display,
            harvest_table,
            harvest_table,
        ],
    )

    approve_btn.click(
        fn=lambda t, l: handle_approval("approve", "", t, l),
        inputs=[thread_state, log_panel],
        outputs=[
            log_panel,
            clarify_group,
            approval_group,
            result_group,
            clarify_q,
            approval_path_txt,
            approval_num_txt,
            approval_draft_txt,
            result_display,
            harvest_table,
            harvest_table,
        ],
    )

    edit_btn.click(
        fn=lambda n, t, l: handle_approval("edit", n, t, l),
        inputs=[edit_notes_box, thread_state, log_panel],
        outputs=[
            log_panel,
            clarify_group,
            approval_group,
            result_group,
            clarify_q,
            approval_path_txt,
            approval_num_txt,
            approval_draft_txt,
            result_display,
            harvest_table,
            harvest_table,
        ],
    )

    reject_btn.click(
        fn=lambda t, l: handle_approval("reject", "", t, l),
        inputs=[thread_state, log_panel],
        outputs=[
            log_panel,
            clarify_group,
            approval_group,
            result_group,
            clarify_q,
            approval_path_txt,
            approval_num_txt,
            approval_draft_txt,
            result_display,
            harvest_table,
            harvest_table,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
