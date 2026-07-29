"""Graph wiring. This file is the answer to "why LangGraph and not a chain?".

    ingest -> retrieve -> supervisor -=[Send]=> {security?, performance?, style}
                              ^                              |
                              |                              v
                              +------ needs_more_context -- aggregate -> report -> END

Two things a plain LangChain chain cannot express:

* the fan-out set is computed at runtime. `Send` dispatches only the specialists the
  supervisor chose, in parallel, in one superstep - not a fixed sequence with
  if-statements buried inside each node.
* the aggregate -> retrieve back-edge is a real cycle with a bounded counter in state,
  so the critic can ask for more context and re-run, which a DAG cannot do.
"""
from __future__ import annotations

from pr_sentinel.config import get_settings
from pr_sentinel.graph.nodes.aggregate import aggregate_node
from pr_sentinel.graph.nodes.ingest import ingest_node
from pr_sentinel.graph.nodes.retrieve import retrieve_node
from pr_sentinel.graph.nodes.reviewers import performance_node, security_node, style_node
from pr_sentinel.graph.nodes.supervisor import supervisor_node
from pr_sentinel.report import report_node
from pr_sentinel.state import ReviewState

NODE_FOR = {"security": "security_reviewer",
            "performance": "performance_reviewer",
            "style": "style_reviewer"}


def _after_ingest(state: ReviewState) -> str:
    return "report" if not state.get("diff_files") else "retrieve"


def _fan_out(state: ReviewState):
    """Dynamic parallel dispatch. Returns a list of Send() objects, one per chosen
    specialist. This is the line that makes the routing 'dynamic' in a way that is
    inspectable rather than hidden in a prompt."""
    from langgraph.types import Send

    route = state.get("route")
    chosen = route.reviewers if route else ["style"]
    return [Send(NODE_FOR[r], state) for r in chosen if r in NODE_FOR]


def _after_aggregate(state: ReviewState) -> str:
    cfg = get_settings()
    if state.get("needs_more_context") and state.get("retrieval_rounds", 1) < cfg.max_retrieval_rounds:
        return "retrieve"
    return "report"


def build_graph(checkpointer=None):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(ReviewState)

    g.add_node("ingest", ingest_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("security_reviewer", security_node)
    g.add_node("performance_reviewer", performance_node)
    g.add_node("style_reviewer", style_node)
    g.add_node("aggregate", aggregate_node)
    g.add_node("report", report_node)

    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", _after_ingest, {"retrieve": "retrieve", "report": "report"})
    g.add_edge("retrieve", "supervisor")
    g.add_conditional_edges("supervisor", _fan_out, list(NODE_FOR.values()))

    for node in NODE_FOR.values():
        g.add_edge(node, "aggregate")

    g.add_conditional_edges("aggregate", _after_aggregate,
                            {"retrieve": "retrieve", "report": "report"})
    g.add_edge("report", END)

    return g.compile(checkpointer=checkpointer)


def initial_state(raw_diff: str, repo_path: str = ".", pr_ref: str = "(local diff)") -> ReviewState:
    return {
        "repo_path": repo_path,
        "pr_ref": pr_ref,
        "raw_diff": raw_diff,
        "findings": [],
        "traces": [],
        "errors": [],
        "retrieval_rounds": 0,
    }
