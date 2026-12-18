"""``save_note``: lets the agent keep intermediate findings that feed the final synthesis."""

from __future__ import annotations

from typing import Any

from research_agent.llm.base import ToolSpec
from research_agent.tools.registry import Tool, ToolError
from research_agent.tools.state import ResearchState


def make_notes_tool(state: ResearchState) -> Tool:
    """Create the ``save_note`` tool bound to ``state``."""

    async def handler(args: dict[str, Any]) -> str:
        text = str(args["text"]).strip()
        if not text:
            raise ToolError("The note must not be empty.")
        index = state.add_note(text)
        return f"Note #{index} saved."

    spec = ToolSpec(
        name="save_note",
        description=(
            "Save a short note: a finding with its source number, a contradiction between "
            "sources, or an open question. Notes are shown to you again when writing the report."
        ),
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The note text."}},
            "required": ["text"],
        },
    )
    return Tool(spec, handler)
