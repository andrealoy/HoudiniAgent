"""Pydantic schema for the structured strategy output."""
from __future__ import annotations

from pydantic import BaseModel, Field


class StrategyStep(BaseModel):
    """A single high-level step in the Houdini setup strategy.

    Steps describe the general flow only — no node names, no parameters,
    just what needs to happen conceptually at this stage.
    """

    step: int = Field(description="1-based index of this step in the sequence.")
    goal: str = Field(
        description="Short title describing the goal of this step (English)."
    )
    description: str = Field(
        description=(
            "Detailed description of what this step achieves conceptually, "
            "in English. Do NOT reference any specific Houdini node names, "
            "parameters, or technical identifiers — only the general intent."
        )
    )


class Strategy(BaseModel):
    """Top-level strategy: an ordered list of high-level steps."""

    summary: str = Field(
        description="One-sentence summary of the overall approach (English)."
    )
    steps: list[StrategyStep] = Field(
        description="Ordered list of high-level steps describing the general flow."
    )
