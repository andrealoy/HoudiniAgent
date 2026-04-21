"""LangGraph agent that plans a high-level Houdini setup strategy.

Flow:
    user prompt -> [think] -> [plan] -> structured JSON strategy

- `think`: the model reflects on the request internally (chain-of-thought),
  producing a scratchpad that is NOT shown to the user.
- `plan`: the model uses the reflection + conversation history to emit
  a structured JSON strategy (list of English steps, no node names).

Conversation history is persisted per-thread via LangGraph's MemorySaver,
so the same `thread_id` will remember previous turns.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .schemas import Strategy
from .state import AgentState

load_dotenv()


THINK_SYSTEM_PROMPT = """You are a senior Houdini artist mentally walking through how YOU would build the setup the user is asking for.

This is your internal reasoning step — your output will NOT be shown to the user.
Think like a technical 3D artist. Your job is to decompose the request into a
sequence of CONCRETE 3D OPERATIONS performed on geometry / points / volumes /
particles — the kind of atomic operations that exist in any 3D DCC
(create primitive, deform, displace, boolean, extrude, scatter, instance/copy,
 group, transform, simulate, emit particles, cache, etc.).

Reason step-by-step:
1. Restate what the user wants as a final 3D result.
2. Work out the minimal ordered sequence of geometric operations that produces it.
3. For each operation, be clear about:
   - the input it acts on (previous result, a scattered point set, a group, ...),
   - the operation itself (displace along normals, boolean subtract, copy
     geometry onto points, simulate rigid bodies, emit particles from a surface, ...),
   - the resulting geometric change.
4. Prefer many small, concrete operations over few vague artistic directions.

STRICT RULES:
- Do NOT mention any Houdini node names (no "Scatter SOP", "Attribute Wrangle",
  "Copy to Points", "VDB From Polygons", etc.).
- Do NOT mention parameter names or numeric values.
- DO use concrete 3D-operation vocabulary: create / subdivide / displace /
  deform / boolean / extrude / bevel / scatter points / copy geometry onto points /
  instance / group by / select by normal / merge / transform / simulate /
  emit particles / advect / remesh / cache / etc.
- Avoid vague artistic goals like "bias the wear", "refine contrast",
  "define the travel direction". Instead say things like
  "scatter points on the surface", "copy a small rock onto each point",
  "displace the surface along normals using noise", "group points whose normal
  faces the velocity direction", "emit particles from that group".
- Use English.
"""


PLAN_SYSTEM_PROMPT = """You are a senior technical 3D artist dictating to a junior
artist the exact sequence of 3D operations needed to build the setup the user asked
for.

Produce a structured strategy: an ordered list of CONCRETE 3D OPERATIONS on
geometry, points, volumes, or particles. Think of each step as one atomic
operation a 3D artist would perform in any DCC.

Each step must be a concrete geometric/procedural action, for example:
  "create a sphere" / "subdivide the sphere" / "displace the surface along its
  normals using noise" / "boolean-subtract small spheres from the surface to
  carve craters" / "scatter points on the surface" / "copy a smaller rock shape
  onto each scattered point with random size and rotation" / "merge both
  geometries" / "group points whose normal faces the motion direction" /
  "emit particles from that group" / "advect the particles with turbulent noise"
  / "simulate them as a fluid trail" / ...

STRICT RULES:
- Write everything in English.
- Do NOT mention specific Houdini node names (no "Scatter SOP", "Copy to Points",
  "Attribute Wrangle", "VDB From Polygons", etc.).
- Do NOT mention parameter names or numeric values.
- DO describe WHAT geometric operation is performed and on WHICH data.
  Each step must be an OPERATION, not an artistic intention.
  Forbidden vague step-goals: "bias the wear", "refine contrast",
  "define the travel direction", "shade the meteor", "add polish".
  Allowed step-goals: "create a sphere", "displace the surface",
  "boolean-subtract craters", "scatter points on the surface",
  "copy geometry onto points", "group points by normal direction",
  "emit particles from the group", "advect particles along velocity", etc.
- One operation per step. Order matters: each step consumes the previous result.
- Prefer 5–20 steps. Short, active, imperative.
- If shading / coloring is truly required, express it as an operation on an
  attribute (e.g. "assign a color attribute to the points based on their height").

You MUST output a Strategy object with:
- `summary`: one sentence describing the final 3D result in plain terms.
- `steps`: ordered list, each with `step`, `goal` (short imperative operation
  title, e.g. "Scatter points on the surface"), and `description` (1–2 sentences
  specifying the input, the operation, and the resulting geometric change).
"""


def _get_model() -> ChatOpenAI:
    model_name = os.getenv("OPENAI_MODEL", "gpt-5.4")
    return ChatOpenAI(model=model_name, temperature=0.2)


def _think_node(state: AgentState) -> dict:
    """Produce internal reasoning about the user's request (not shown to user)."""
    model = _get_model()
    # Feed the full history so reasoning is context-aware across turns.
    messages = [SystemMessage(content=THINK_SYSTEM_PROMPT), *state["messages"]]
    response = model.invoke(messages)
    return {"reflection": response.content}


def _plan_node(state: AgentState) -> dict:
    """Produce the final structured JSON strategy and append it to chat history."""
    model = _get_model().with_structured_output(Strategy, method="function_calling")

    reflection = state.get("reflection", "")
    planning_input = [
        SystemMessage(content=PLAN_SYSTEM_PROMPT),
        *state["messages"],
        SystemMessage(
            content=(
                "Your prior internal reasoning (for your eyes only, use it to "
                f"shape the strategy):\n\n{reflection}"
            )
        ),
    ]
    strategy: Strategy = model.invoke(planning_input)
    strategy_dict = strategy.model_dump()

    # Save a JSON artifact on disk for inspection / downstream tools.
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "last_strategy.json"
    out_path.write_text(json.dumps(strategy_dict, indent=2), encoding="utf-8")

    # Append an assistant message summarising the strategy to the chat history.
    pretty_lines = [f"**{strategy.summary}**", ""]
    for s in strategy.steps:
        pretty_lines.append(f"{s.step}. **{s.goal}** — {s.description}")
    assistant_text = "\n".join(pretty_lines)

    return {
        "strategy": strategy_dict,
        "messages": [AIMessage(content=assistant_text)],
    }


def build_graph():
    """Compile the agent graph with persistent per-thread memory."""
    graph = StateGraph(AgentState)
    graph.add_node("think", _think_node)
    graph.add_node("plan", _plan_node)
    graph.add_edge(START, "think")
    graph.add_edge("think", "plan")
    graph.add_edge("plan", END)
    return graph.compile(checkpointer=MemorySaver())


# Module-level compiled graph (one instance per process).
AGENT = build_graph()


def run_agent(user_prompt: str, thread_id: str) -> dict:
    """Run one turn of the agent. Returns the final Strategy dict."""
    config = {"configurable": {"thread_id": thread_id}}
    result = AGENT.invoke(
        {"messages": [HumanMessage(content=user_prompt)]},
        config=config,
    )
    return result["strategy"]
