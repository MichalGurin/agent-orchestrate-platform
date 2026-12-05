"""Top-level LangGraph orchestration graph."""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from core.hitl import approval_gate, prepare_approval, route_after_approval
from core.router import router_node
from core.state import PlatformState
from lanes.code import coder_node, planner_node, pr_node, reviewer_node
from lanes.content.crew_node import content_crew_node
from lanes.content.publisher import publisher_node

GLOBAL_MAX_ITERATIONS = 10


def build_graph(checkpointer: BaseCheckpointSaver[Any]) -> CompiledStateGraph[PlatformState]:
    """Build the top-level LangGraph orchestration graph."""
    graph = StateGraph(PlatformState)
    # Nodes
    graph.add_node("router", router_node)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("content_crew", content_crew_node)
    graph.add_node("prepare_approval", prepare_approval)
    graph.add_node("approval", approval_gate)
    graph.add_node("pr", pr_node)
    graph.add_node("publisher", publisher_node)
    # Entry routing
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        lambda s: "planner" if s["task_type"] == "code" else "content_crew",
        {"planner": "planner", "content_crew": "content_crew"},
    )
    # Code lane loop -> HITL before PR (enforces max_auto_reviews=3 and global cap=10)
    graph.add_edge("planner", "coder")
    graph.add_edge("coder", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        lambda s: (
            "prepare_approval"
            if (s.get("review_verdict") and s["review_verdict"].passed)
            or s.get("auto_review_iterations", 0) >= s.get("max_auto_reviews", 3)
            or s.get("total_iterations", 0) >= GLOBAL_MAX_ITERATIONS
            else "coder"
        ),
        {"prepare_approval": "prepare_approval", "coder": "coder"},
    )
    # Content lane -> HITL before Publish
    graph.add_edge("content_crew", "prepare_approval")
    # Record the pause, then interrupt for the human decision
    graph.add_edge("prepare_approval", "approval")
    # HITL Gate routes to side-effect nodes, back into the lane, or END
    graph.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "pr": "pr",
            "publisher": "publisher",
            "coder": "coder",
            "content_crew": "content_crew",
            "end": END,
        },
    )
    graph.add_edge("pr", END)
    graph.add_edge("publisher", END)
    # interrupt() is handled natively inside approval_gate
    return graph.compile(checkpointer=checkpointer)
