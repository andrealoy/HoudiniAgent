"""Gradio chat UI for the Houdini strategy-planning agent.

Run with:
    uv run main.py
"""
from __future__ import annotations

import json
import uuid

import gradio as gr
from langchain_core.messages import HumanMessage

from src.agent import AGENT, build_full_setup


def _format_strategy_markdown(strategy: dict) -> str:
    lines = [f"**Summary:** {strategy['summary']}", ""]
    for s in strategy["steps"]:
        lines.append(f"**{s['step']}. {s['goal']}**  \n{s['description']}")
        lines.append("")
    return "\n".join(lines)


def chat_fn(user_message: str, history: list, thread_id: str, last_strategy: dict | None):
    """Gradio chat callback.

    Returns (updated_history, strategy_json, thread_id, last_strategy_state,
             build_button_visibility_update).
    """
    if not user_message.strip():
        return history, "", thread_id, last_strategy, gr.update()

    if not thread_id:
        thread_id = str(uuid.uuid4())

    config = {"configurable": {"thread_id": thread_id}}
    result = AGENT.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    strategy = result["strategy"]
    assistant_md = _format_strategy_markdown(strategy)
    json_str = json.dumps(strategy, indent=2)

    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_md},
    ]
    return history, json_str, thread_id, strategy, gr.update(interactive=True)


def build_setup_fn(last_strategy: dict | None, history: list):
    """Iterate over each strategy step, run RAG, build the concrete Houdini setup."""
    if not last_strategy:
        return history, "", gr.update()

    history = history + [
        {
            "role": "assistant",
            "content": (
                "Building the concrete Houdini setup by running RAG over the docs "
                "for each step…"
            ),
        }
    ]

    full_setup = build_full_setup(last_strategy)
    setup_dict = full_setup.model_dump()
    json_str = json.dumps(setup_dict, indent=2)

    lines = [f"**Setup built.** {setup_dict['summary']}", ""]
    for s in setup_dict["steps"]:
        node_names = ", ".join(f"`{n['node_type']}`" for n in s["nodes"]) or "—"
        lines.append(f"**Step {s['step']}. {s['goal']}** → {node_names}")
    history = history + [{"role": "assistant", "content": "\n".join(lines)}]

    return history, json_str, gr.update()


def new_conversation():
    return [], "", "", str(uuid.uuid4()), None, gr.update(interactive=False)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Houdini Strategy Planner") as demo:
        gr.Markdown(
            "# Houdini Strategy Planner\n"
            "Describe what you want to build. The agent reflects and returns a "
            "high-level strategy (no node names). Then press **Build setup** to "
            "run RAG over the docs and generate concrete Houdini nodes per step."
        )

        thread_state = gr.State(value=str(uuid.uuid4()))
        strategy_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    height=500,
                    label="Conversation",
                )
                msg = gr.Textbox(
                    placeholder="e.g. I want to scatter rocks on a terrain and add wind animation…",
                    label="Your request",
                    lines=2,
                )
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary")
                    build_btn = gr.Button("Build setup (RAG)", interactive=False)
                    reset_btn = gr.Button("New conversation")

            with gr.Column(scale=1):
                strategy_json = gr.Code(
                    label="Latest strategy (JSON)",
                    language="json",
                    lines=20,
                )
                setup_json = gr.Code(
                    label="Concrete setup (JSON, after RAG)",
                    language="json",
                    lines=20,
                )

        send_btn.click(
            chat_fn,
            inputs=[msg, chatbot, thread_state, strategy_state],
            outputs=[chatbot, strategy_json, thread_state, strategy_state, build_btn],
        ).then(lambda: "", None, msg)

        msg.submit(
            chat_fn,
            inputs=[msg, chatbot, thread_state, strategy_state],
            outputs=[chatbot, strategy_json, thread_state, strategy_state, build_btn],
        ).then(lambda: "", None, msg)

        build_btn.click(
            build_setup_fn,
            inputs=[strategy_state, chatbot],
            outputs=[chatbot, setup_json, build_btn],
        )

        reset_btn.click(
            new_conversation,
            outputs=[chatbot, strategy_json, setup_json, thread_state, strategy_state, build_btn],
        )

    return demo


if __name__ == "__main__":
    build_ui().launch()

