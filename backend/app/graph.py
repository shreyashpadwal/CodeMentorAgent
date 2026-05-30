"""
graph.py — LangGraph State Machine for Code Mentor Agent (Module 3).

Builds, compiles, and exposes the ``mentor_graph`` — the central
orchestration engine that wires every specialised agent into the
self-correction loop described in the project specification.

Flow summary
------------
START ──► router_node
           │
           ├─ intent == "execute" ──► executor_node ──► evaluator_node
           │                                                  │
           │                              ┌───────────────────┤
           │                              │                   │
           │                           "pass"              "fail"
           │                              │                   │
           │                              │         attempts < MAX?
           │                              │          yes │   no │
           │                              │              ▼      ▼
           │                              │       diagnoser  hint_node
           │                              │       _node         │
           │                              │          │          │
           │                              │        rag_node     │
           │                              │          │          │
           │                              │       patcher_node  │
           │                              │          │          │
           │                              │    executor_node ◄──┘
           │                              │    (retry loop)
           │                              │
           └─ intent == "hint"  ──► hint_node
                                          │
                                    responder_node
                                          │
                                    memory_node
                                          │
                                         END
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.diagnoser import diagnoser_node
from app.agents.evaluator import evaluator_node
from app.agents.executor import executor_node
from app.agents.hint import hint_node
from app.agents.patcher import patcher_node
from app.agents.responder import responder_node
from app.agents.router import router_node
from app.config import MAX_RETRY_ATTEMPTS
from app.memory.session_memory import memory_node
from app.rag.vector_store import rag_node
from app.state import MentorState
from app.tracing import trace_agent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional edge functions
# ---------------------------------------------------------------------------


def route_intent(state: MentorState) -> str:
    """Determine the first execution path based on the router's classification.

    Args:
        state: Current graph state after ``router_node`` has run.

    Returns:
        ``"executor_node"`` when the user wants their code run, or
        ``"hint_node"`` when the user is asking for guidance without
        running new code.
    """
    intent: str = state.get("router_intent", "execute")
    logger.debug("route_intent: intent=%s", intent)
    if intent == "hint":
        return "hint_node"
    return "executor_node"


def should_retry(state: MentorState) -> str:
    """Decide whether to retry self-correction or escalate to hints.

    Called after ``evaluator_node`` produces a ``"fail"`` verdict.

    Args:
        state: Current graph state after ``evaluator_node`` has run.

    Returns:
        - ``"responder_node"`` — evaluation passed; send success response.
        - ``"diagnoser_node"`` — still failing but retries remain;
          enter the diagnosis → RAG → patch → execute loop.
        - ``"hint_node"`` — all retry attempts exhausted; generate
          progressive hints and diagnostic report.
    """
    evaluation_result: str = state.get("evaluation_result", "fail")
    attempt_count: int = state.get("attempt_count", 0)

    logger.debug(
        "should_retry: evaluation_result=%s  attempt_count=%d  max=%d",
        evaluation_result, attempt_count, MAX_RETRY_ATTEMPTS,
    )

    if evaluation_result == "pass":
        logger.info("should_retry → responder_node (pass)")
        return "responder_node"

    if attempt_count < MAX_RETRY_ATTEMPTS:
        logger.info(
            "should_retry → diagnoser_node (attempt %d of %d)",
            attempt_count, MAX_RETRY_ATTEMPTS,
        )
        return "diagnoser_node"

    logger.info(
        "should_retry → hint_node (all %d attempts exhausted)",
        MAX_RETRY_ATTEMPTS,
    )
    return "hint_node"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _build_graph() -> StateGraph:
    """Construct and return the un-compiled ``StateGraph``.

    Separated from compilation so the graph topology can be unit-tested
    independently.

    Returns:
        A :class:`~langgraph.graph.StateGraph` with all nodes and edges wired.
    """
    builder = StateGraph(MentorState)

    # ── Register nodes ────────────────────────────────────────────────────
    builder.add_node("router_node",    trace_agent("router_agent")(router_node))
    builder.add_node("executor_node",  trace_agent("executor_agent")(executor_node))
    builder.add_node("evaluator_node", trace_agent("evaluator_agent")(evaluator_node))
    builder.add_node("diagnoser_node", trace_agent("diagnoser_agent")(diagnoser_node))
    builder.add_node("rag_node",       trace_agent("rag_agent")(rag_node))
    builder.add_node("patcher_node",   trace_agent("patcher_agent")(patcher_node))
    builder.add_node("hint_node",      trace_agent("hint_agent")(hint_node))
    builder.add_node("responder_node", trace_agent("responder_agent")(responder_node))
    builder.add_node("memory_node",    trace_agent("memory_agent")(memory_node))

    # ── Entry point ───────────────────────────────────────────────────────
    builder.add_edge(START, "router_node")

    # ── Router → first action (conditional on intent) ─────────────────────
    builder.add_conditional_edges(
        "router_node",
        route_intent,
        {
            "executor_node": "executor_node",
            "hint_node":     "hint_node",
        },
    )

    # ── Execution → evaluation ────────────────────────────────────────────
    builder.add_edge("executor_node", "evaluator_node")

    # ── Evaluation → pass / retry / exhausted (conditional) ──────────────
    builder.add_conditional_edges(
        "evaluator_node",
        should_retry,
        {
            "responder_node": "responder_node",
            "diagnoser_node": "diagnoser_node",
            "hint_node":      "hint_node",
        },
    )

    # ── Self-correction sub-loop: diagnose → RAG → patch → re-execute ─────
    builder.add_edge("diagnoser_node", "rag_node")
    builder.add_edge("rag_node",       "patcher_node")
    builder.add_edge("patcher_node",   "executor_node")   # loops back

    # ── Terminal path: hints → response → memory → END ────────────────────
    builder.add_edge("hint_node",      "responder_node")
    builder.add_edge("responder_node", "memory_node")
    builder.add_edge("memory_node",    END)

    return builder


# ---------------------------------------------------------------------------
# Compile
# ---------------------------------------------------------------------------


def _compile_graph():
    """Build and compile the LangGraph state machine.

    LangSmith tracing is activated automatically when ``LANGCHAIN_TRACING_V2``
    is set to ``"true"`` (configured in :mod:`app.config`).

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for ``.ainvoke()``.
    """
    from app.config import LANGSMITH_PROJECT
    builder = _build_graph()
    compiled = builder.compile()
    compiled.name = LANGSMITH_PROJECT
    logger.info("mentor_graph compiled successfully with name '%s'.", LANGSMITH_PROJECT)
    return compiled


#: The compiled, ready-to-invoke mentor graph.  Import this singleton in
#: ``main.py`` and any route handlers that need to run the pipeline.
mentor_graph = _compile_graph()


# ---------------------------------------------------------------------------
# Public async runner
# ---------------------------------------------------------------------------


async def run_graph(input_state: dict[str, Any]) -> dict[str, Any]:
    """Invoke the compiled mentor graph asynchronously.

    Ensures ``session_id`` and sensible defaults are always present so
    callers don't have to remember every optional field.

    Args:
        input_state: Partial state dictionary from the API request.
                     Required keys: ``code``, ``language``.
                     Optional keys: ``expected_output``, ``session_id``.

    Returns:
        Final :class:`~app.state.MentorState` snapshot after the graph
        reaches ``END``.

    Raises:
        ValueError: If ``code`` or ``language`` is missing from *input_state*.
        Exception:  Propagates any unhandled graph-level error for the
                    caller (FastAPI) to translate into an HTTP error response.
    """
    # Validate required fields early for a clear error surface.
    if not input_state.get("code", "").strip():
        raise ValueError("'code' is required and must not be empty.")
    if not input_state.get("language", "").strip():
        raise ValueError("'language' is required and must not be empty.")

    # Merge caller-supplied state with safe defaults.
    initial_state: MentorState = {
        "code":              input_state["code"],
        "language":          input_state["language"].lower().strip(),
        "expected_output":   input_state.get("expected_output", ""),
        "attempt_count":     0,
        "error_message":     "",
        "stdout":            "",
        "diagnosis":         {},
        "patch":             "",
        "evaluation_result": "",
        "hints":             [],
        "rag_context":       "",
        "session_id":        input_state.get("session_id") or str(uuid.uuid4()),
        "final_response":    "",
        "router_intent":     "",
        "history":           [],
        "run_id":            "",
    }

    # Generate a unique run UUID and pass it along with tags and metadata
    run_uuid = uuid.uuid4()
    run_id_str = str(run_uuid)
    initial_state["run_id"] = run_id_str

    config = {
        "run_id": run_uuid,
        "tags": [
            initial_state["session_id"],
            initial_state["language"],
            f"attempt_{initial_state['attempt_count']}",
        ],
        "metadata": {
            "session_id": initial_state["session_id"],
            "language": initial_state["language"],
            "attempt_count": initial_state["attempt_count"],
        },
    }

    logger.info(
        "run_graph: START  session_id=%s  language=%s  run_id=%s",
        initial_state["session_id"], initial_state["language"], run_id_str,
    )

    final_state: dict[str, Any] = await mentor_graph.ainvoke(initial_state, config=config)
    final_state["run_id"] = run_id_str

    logger.info(
        "run_graph: END  session_id=%s  evaluation_result=%s  attempts=%d  run_id=%s",
        final_state.get("session_id"),
        final_state.get("evaluation_result"),
        final_state.get("attempt_count", 0),
        run_id_str,
    )

    return final_state
