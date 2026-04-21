"""Per-step RAG-grounded Houdini setup builder.

Takes a Strategy (list of abstract 3D-operation steps) and produces a FullSetup
where each step is implemented with concrete Houdini nodes, grounded in
documentation retrieved via RAG over `docs/` (excluding node_dict/).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.rag import format_snippets, retrieve

from .setup_schemas import FullSetup, StepSetup

load_dotenv()


BUILDER_SYSTEM_PROMPT = """You are a senior Houdini TD. Your job: for a single step
of an abstract 3D-operation plan, choose the exact Houdini nodes that implement it,
using the provided documentation snippets as your source of truth.

Rules:
- Only use Houdini nodes that are supported by the retrieved documentation.
  If a snippet describes a node, prefer it. Do not invent nodes that are not
  plausible in Houdini.
- Use internal node type names (e.g. 'sphere', 'scatter', 'copytopoints',
  'attribwrangle', 'mountain', 'pointwrangle'), not UI labels.
- Fill `category` with the correct Houdini context (SOP, DOP, VOP, LOP, COP, TOP,
  ROP, CHOP, OBJ, APEX).
- If parameters are obvious from the docs or from standard Houdini practice,
  include them in `parameters`. Otherwise leave the dict empty.
- Wire the nodes with `connections`. Set `input_from_previous` to the id of the
  node that consumes the previous step's output (unless this is step 1). Set
  `output_node` to the id whose output feeds into the next step.
- Keep the setup minimal and correct: do not add nodes that aren't needed by the
  step.
- Write the `explanation` in English, citing the snippets informally
  ("according to the scatter SOP docs...") when useful.
- Output a StepSetup object matching the schema.
"""


def _get_model() -> ChatOpenAI:
    model_name = os.getenv("OPENAI_MODEL", "gpt-5.4")
    return ChatOpenAI(model=model_name, temperature=0.1)


def _build_step(step_dict: dict, strategy_summary: str, k: int = 5) -> StepSetup:
    """Run RAG + structured LLM call for one strategy step."""
    goal = step_dict["goal"]
    description = step_dict["description"]
    query = f"{goal}. {description}"

    # RAG over docs/ (node_dict excluded by the retriever).
    retrieved = retrieve(query, k=k)
    snippets = format_snippets(retrieved)

    user_prompt = (
        f"Overall setup summary:\n{strategy_summary}\n\n"
        f"Current step #{step_dict['step']}: {goal}\n"
        f"Step description: {description}\n\n"
        "Retrieved documentation snippets (source of truth):\n"
        f"{snippets}\n\n"
        "Produce a StepSetup implementing ONLY this step with concrete Houdini "
        "nodes, using the snippets above as reference."
    )

    model = _get_model().with_structured_output(StepSetup, method="function_calling")
    result: StepSetup = model.invoke(
        [SystemMessage(content=BUILDER_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
    )
    # Force the step index / goal to match the strategy (defensive).
    result.step = step_dict["step"]
    result.goal = goal
    return result


def build_full_setup(strategy: dict, k: int = 5) -> FullSetup:
    """Iterate over each strategy step, RAG-retrieve, and build a concrete setup."""
    step_setups: list[StepSetup] = []
    summary = strategy.get("summary", "")
    for step in strategy["steps"]:
        print(f"[setup] Building step {step['step']}: {step['goal']}")
        step_setup = _build_step(step, summary, k=k)
        step_setups.append(step_setup)

    full = FullSetup(summary=summary, steps=step_setups)

    # Persist.
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "last_setup.json").write_text(
        json.dumps(full.model_dump(), indent=2), encoding="utf-8"
    )
    return full
