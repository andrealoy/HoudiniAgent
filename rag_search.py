"""Standalone Gradio UI for direct search over the Houdini docs RAG index.

Type a query, press Enter, see the top-k most relevant documentation snippets.
Press "Best match" to let the LLM pick the single most relevant result.

Run with:
    uv run rag_search.py
"""
from __future__ import annotations

import os

import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.rag import CATEGORIES, retrieve

load_dotenv()

_LAST_DOCS: list = []  # module-level cache of last retrieved docs for best-match


BEST_MATCH_SYSTEM = """You are a Houdini documentation expert.
The user has a query. You are given a numbered list of documentation snippets retrieved
from the Houdini docs. Your job: identify the SINGLE snippet that best answers or is
most directly relevant to the user's query.

Reply with:
1. The number of the best snippet (e.g. "Best match: #3").
2. A short explanation (2–4 sentences) of why it is the most relevant.
3. The full content of that snippet.

Be concise and direct.
"""


def _get_model() -> ChatOpenAI:
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)


def search(query: str, k: int, selected_categories: list[str]):
    global _LAST_DOCS
    if not query.strip():
        _LAST_DOCS = []
        return "_Type a query and press Enter._", gr.update(interactive=False)

    cats = selected_categories if selected_categories else ["ALL"]
    docs = retrieve(query, k=int(k), categories=cats)
    _LAST_DOCS = docs

    if not docs:
        return "_No results._", gr.update(interactive=False)

    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "?")
        cat = d.metadata.get("category", "?")
        name = d.metadata.get("name", "?")
        body = d.page_content.strip()
        parts.append(
            f"### {i}. `{name}` — {cat}\n"
            f"**Source:** `{src}`\n\n"
            f"{body}"
        )
    return "\n\n---\n\n".join(parts), gr.update(interactive=True)


def best_match(query: str):
    global _LAST_DOCS
    if not _LAST_DOCS or not query.strip():
        return "_Run a search first._"

    numbered = []
    for i, d in enumerate(_LAST_DOCS, 1):
        src = d.metadata.get("source", "?")
        cat = d.metadata.get("category", "?")
        name = d.metadata.get("name", "?")
        body = d.page_content.strip()[:1500]
        numbered.append(f"[{i}] ({cat}) {name} — {src}\n{body}")
    snippets_text = "\n\n---\n\n".join(numbered)

    user_msg = (
        f"User query: {query}\n\n"
        f"Retrieved snippets:\n\n{snippets_text}"
    )
    model = _get_model()
    response = model.invoke(
        [SystemMessage(content=BEST_MATCH_SYSTEM), HumanMessage(content=user_msg)]
    )
    return response.content


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Houdini Docs RAG Search") as demo:
        gr.Markdown(
            "# Houdini Docs RAG Search\n"
            "Search the Houdini documentation. Filter by context, set Top K, press Enter.\n"
            "Then press **Best match** to let the LLM pick the most relevant result."
        )

        with gr.Row():
            query = gr.Textbox(
                placeholder="e.g. scatter points on a surface, copy geometry to points, turbulent noise…",
                label="Query",
                scale=5,
            )
            k_slider = gr.Slider(
                minimum=1, maximum=20, value=5, step=1, label="Top K", scale=1
            )

        category_filter = gr.CheckboxGroup(
            choices=CATEGORIES,
            value=["ALL"],
            label="Context filter (select one or more — ALL = no filter)",
        )

        with gr.Row():
            best_btn = gr.Button("Best match (LLM)", variant="secondary", interactive=False)

        results = gr.Markdown(label="Results")
        best_output = gr.Markdown(label="Best match (LLM)")

        query.submit(
            search,
            inputs=[query, k_slider, category_filter],
            outputs=[results, best_btn],
        )
        best_btn.click(
            best_match,
            inputs=[query],
            outputs=best_output,
        )

    return demo


if __name__ == "__main__":
    build_ui().launch()
