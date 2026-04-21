"""Pydantic schemas for the per-step concrete Houdini setup."""
from __future__ import annotations

from pydantic import BaseModel, Field


class HoudiniNode(BaseModel):
    """One concrete Houdini node in the setup for a given step."""

    id: str = Field(description="Unique id for this node within the step (e.g. 'n1').")
    node_type: str = Field(
        description=(
            "Houdini node type name as it appears in Houdini, e.g. 'sphere', "
            "'scatter', 'copytopoints', 'attribnoise', 'mountain'. Use the "
            "internal identifier, not the UI label."
        )
    )
    category: str = Field(
        description="Houdini context category: SOP, DOP, VOP, LOP, COP, TOP, ROP, CHOP, OBJ, or APEX."
    )
    name: str = Field(description="Human-friendly name for this node instance.")
    purpose: str = Field(
        description="One-sentence explanation of why this node is used in this step."
    )
    parameters: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Key parameters to set on this node (parm_name -> value as string). "
            "Only include parameters that matter for the step; leave empty if none."
        ),
    )


class HoudiniConnection(BaseModel):
    """A wire between two nodes: from_node.output -> to_node.input."""

    from_node: str = Field(description="id of the source node.")
    from_output: int = Field(default=0, description="Source output index.")
    to_node: str = Field(description="id of the destination node.")
    to_input: int = Field(default=0, description="Destination input index.")


class StepSetup(BaseModel):
    """Concrete Houdini node setup implementing one strategy step."""

    step: int = Field(description="Index of the strategy step this setup implements.")
    goal: str = Field(description="Goal title of the step (copied from the strategy).")
    explanation: str = Field(
        description=(
            "Short explanation of how the chosen nodes implement the step, "
            "referencing the retrieved documentation where relevant."
        )
    )
    nodes: list[HoudiniNode] = Field(
        description="Concrete Houdini nodes used in this step."
    )
    connections: list[HoudiniConnection] = Field(
        default_factory=list,
        description="Wires between the nodes of this step.",
    )
    input_from_previous: str | None = Field(
        default=None,
        description=(
            "If this step consumes the output of the previous step, id of the "
            "node in this step that receives it. Null for the first step."
        ),
    )
    output_node: str | None = Field(
        default=None,
        description="id of the node whose output becomes the input of the next step.",
    )


class FullSetup(BaseModel):
    """Complete Houdini setup: one StepSetup per strategy step, in order."""

    summary: str = Field(description="One-sentence overview of the full setup.")
    steps: list[StepSetup] = Field(
        description="Per-step concrete Houdini setups, in strategy order."
    )
