"""Agent state shared between nodes."""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State of the strategy-planning agent.

    - `messages`: full chat history (user + assistant turns, plus tool scratchpads).
    - `reflection`: internal reasoning produced by the think node (not shown to user).
    - `strategy`: final structured JSON strategy (list of high-level steps).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    reflection: str
    strategy: dict
