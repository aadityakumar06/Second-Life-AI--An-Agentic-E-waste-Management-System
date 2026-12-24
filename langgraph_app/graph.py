"""Graph construction, routing edges, checkpointer, and visualization."""

from pathlib import Path
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langgraph_app.schemas import SLState
from langgraph_app.config import OUTPUTS_DIR
from langgraph_app.nodes import (
    node_identify,
    node_clarify,
    node_safety_check,
    node_assess,
    node_estimate,
    node_decide,
    node_action_repair,
    node_action_resell,
    node_action_donate,
    node_action_harvest,
    node_action_recycle,
    node_human_approval,
    node_impact,
)


def route_identify(state: SLState) -> Literal["clarify", "safety_check"]:
    """Conditional edge from identify: ask clarifying question if low confidence."""
    dev = state.get("device", {})
    confidence = dev.get("confidence", 1.0)
    clarify_count = state.get("clarify_count", 0)

    if confidence < 0.6 and clarify_count < 2:
        return "clarify"
    return "safety_check"


def route_safety(state: SLState) -> Literal["action_recycle", "assess"]:
    """Conditional edge from safety_check: skip directly to recycle if hazard found."""
    hazard = state.get("hazard", {})
    if hazard.get("present", False):
        return "action_recycle"
    return "assess"


def route_decision(
    state: SLState,
) -> Literal["action_repair", "action_resell", "action_donate", "action_harvest", "action_recycle"]:
    """Conditional edge from decide: route to specific action draft node."""
    path = state.get("decision", {}).get("path", "recycle")
    mapping = {
        "repair": "action_repair",
        "resell": "action_resell",
        "donate": "action_donate",
        "harvest_parts": "action_harvest",
        "recycle": "action_recycle",
    }
    return mapping.get(path, "action_recycle")


def route_approval(
    state: SLState,
) -> Literal["impact", "action_repair", "action_resell", "action_donate", "action_harvest", "action_recycle"]:
    """Conditional edge from human_approval: route to impact if approved/rejected, or back to action for edit."""
    approval = state.get("approval", {})
    status = approval.get("status", "approved")

    if status == "rejected":
        # Route to impact to ensure outputs/{case_id}.json is saved before END
        return "impact"

    if status == "pending":
        # Edit requested (and edit_count <= 2)
        path = state.get("decision", {}).get("path", "recycle")
        mapping = {
            "repair": "action_repair",
            "resell": "action_resell",
            "donate": "action_donate",
            "harvest_parts": "action_harvest",
            "recycle": "action_recycle",
        }
        return mapping.get(path, "action_recycle")

    return "impact"


def build_graph(with_checkpointer: bool = True):
    """Build and compile the Second Life AI StateGraph."""
    workflow = StateGraph(SLState)

    # Add all nodes
    workflow.add_node("identify", node_identify)
    workflow.add_node("clarify", node_clarify)
    workflow.add_node("safety_check", node_safety_check)
    workflow.add_node("assess", node_assess)
    workflow.add_node("estimate", node_estimate)
    workflow.add_node("decide", node_decide)
    workflow.add_node("action_repair", node_action_repair)
    workflow.add_node("action_resell", node_action_resell)
    workflow.add_node("action_donate", node_action_donate)
    workflow.add_node("action_harvest", node_action_harvest)
    workflow.add_node("action_recycle", node_action_recycle)
    workflow.add_node("human_approval", node_human_approval)
    workflow.add_node("impact", node_impact)

    # Define edges
    # START -> identify
    workflow.add_edge(START, "identify")

    # identify -> clarify (if confidence < 0.6 and count < 2) else safety_check
    workflow.add_conditional_edges("identify", route_identify)

    # clarify -> identify
    workflow.add_edge("clarify", "identify")

    # safety_check -> action_recycle (if hazard present) else assess
    workflow.add_conditional_edges("safety_check", route_safety)

    # assess -> estimate -> decide
    workflow.add_edge("assess", "estimate")
    workflow.add_edge("estimate", "decide")

    # decide -> action nodes
    workflow.add_conditional_edges("decide", route_decision)

    # action nodes -> human_approval
    workflow.add_edge("action_repair", "human_approval")
    workflow.add_edge("action_resell", "human_approval")
    workflow.add_edge("action_donate", "human_approval")
    workflow.add_edge("action_harvest", "human_approval")
    workflow.add_edge("action_recycle", "human_approval")

    # human_approval -> impact or back to action for edit
    workflow.add_conditional_edges("human_approval", route_approval)

    # impact -> END
    workflow.add_edge("impact", END)

    if with_checkpointer:
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    return workflow.compile()


# Standard instances
graph = build_graph(with_checkpointer=True)
studio_graph = build_graph(with_checkpointer=False)


def export_graph_diagram() -> Path:
    """Export graph diagram as outputs/graph.png (or Mermaid markdown if image generation fails)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUTS_DIR / "graph.png"
    mmd_path = OUTPUTS_DIR / "graph.mmd"

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open(png_path, "wb") as f:
            f.write(png_bytes)
        return png_path
    except Exception:
        # Fall back to saving Mermaid text
        mermaid_syntax = graph.get_graph().draw_mermaid()
        with open(mmd_path, "w", encoding="utf-8") as f:
            f.write(mermaid_syntax)
        return mmd_path


if __name__ == "__main__":
    saved = export_graph_diagram()
    print(f"Graph diagram exported to {saved}")

