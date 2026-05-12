"""
=============================================================================
  deep_research_agent/agent.py
  Deep Research Paper Agent — Google ADK implementation
=============================================================================

ADK integration pattern
────────────────────────
This module follows the same BaseAgent subclass pattern used by the
System_Monitoring_Agent (HealthBaseAgent / HybridHealthAgent).

  User message (via adk web / Runner.run_async)
        │
        ▼
  DeepResearchAgent (_run_async_impl)
        │  calls
        ▼
  DSPy MultiHopResearcher.forward(question)
        │
        ├─ HOP 1: GenerateSearchQuery → WikipediaRetriever → passages_1
        ├─ HOP 2: GenerateSearchQuery → WikipediaRetriever → passages_2
        └─ FINAL: GenerateAnswer(passages_1 + passages_2) → answer
        │
        ▼
  ADK Event (formatted answer + agentic trail)
        │
        ▼
  adk web / Runner / Streamlit UI

Discovery
─────────
ADK's `adk web` command looks for a `root_agent` variable at module scope.
We expose `root_agent = DeepResearchAgent(...)` at the bottom of this file,
and the `__init__.py` does `from . import agent` so the package is importable.

Run via ADK web UI:
    adk web deep_research_agent

Run via CLI (main.py):
    python main.py --question "How does CRISPR work?"
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import sys
import asyncio
from typing import AsyncGenerator

# Force UTF-8 output on Windows so special characters print without errors
if sys.platform == "win32":
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── Google ADK ────────────────────────────────────────────────────────────────
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

# =============================================================================
# HELPERS
# =============================================================================

def _make_event(ctx: InvocationContext, author: str, text: str) -> Event:
    """Wrap plain text into an ADK Event the runner understands."""
    return Event(
        invocation_id=ctx.invocation_id,
        author=author,
        branch=ctx.branch,
        content=types.Content(
            role="model",
            parts=[types.Part(text=text)],
        ),
    )

# =============================================================================
# ADK AGENT
# =============================================================================

class DeepResearchAgent(BaseAgent):
    """
    Google ADK BaseAgent that wraps the DSPy Multi-Hop RAG pipeline.

    Follows the same pattern as HealthBaseAgent in System_Monitoring_Agent:
      - Subclasses BaseAgent (not LlmAgent), giving full control over logic
      - Implements _run_async_impl as an async generator of ADK Events
      - Exposes intermediate reasoning (hop queries) as a structured message
        before streaming the final answer

    The agent understands:
      - Any research question → runs full 2-hop pipeline
      - "help" → returns usage instructions
    """

    # ── Pydantic field (required by ADK BaseAgent) ────────────────────────────
    # Store num_passages as a regular field so it's serializable.
    num_passages: int = 3

    def model_post_init(self, __context) -> None:
        """
        Called by Pydantic after __init__.
        Initialise DSPy + the MultiHopResearcher here so it's ready to use.
        """
        # Import here to defer until the agent is actually instantiated
        import sys as _sys
        import os as _os
        # Make sure the parent directory is on the path so dspy_pipeline is found
        _parent = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if _parent not in _sys.path:
            _sys.path.insert(0, _parent)

        # Configure DSPy (LM + retriever)
        from dspy_pipeline import configure_dspy, MultiHopResearcher, ColBERTWithFallback
        configure_dspy()

        self._researcher = MultiHopResearcher(num_passages=self.num_passages)

    # ─────────────────────────────────────────────────────────────────────────
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """
        Main ADK execution hook — called by Runner.run_async for every user turn.

        Flow
        ────
        1. Extract the user's text from the invocation context.
        2. Handle meta-commands (help, etc.).
        3. Run the DSPy Multi-Hop pipeline synchronously in a thread pool
           so we don't block the async event loop.
        4. Stream back two Events:
             a. The "reasoning trail" (hop queries + passage count)
             b. The final synthesised answer
        """
        # ── Extract user text ─────────────────────────────────────────────────
        user_text = ""
        if ctx.user_content and ctx.user_content.parts:
            for part in ctx.user_content.parts:
                if part.text:
                    user_text += part.text
        user_text = user_text.strip()

        if not user_text:
            yield _make_event(
                ctx, self.name,
                "Please ask a research question. Type 'help' for usage info."
            )
            return

        # ── Help command ──────────────────────────────────────────────────────
        if user_text.lower() in ("help", "h", "?"):
            yield _make_event(ctx, self.name, self._help_text())
            return

        # ── Run DSPy pipeline (blocking) in a thread so we stay async ─────────
        # DSPy and its LiteLLM backend are synchronous. We use
        # asyncio.to_thread (Python 3.9+) to avoid blocking the event loop.
        try:
            # Call the DSPy module as a callable (not .forward()) to avoid
            # the "Calling module.forward() directly is discouraged" warning.
            prediction = await asyncio.to_thread(
                self._researcher, user_text
            )
        except Exception as exc:
            yield _make_event(
                ctx, self.name,
                f"[Error during research pipeline]\n{exc}"
            )
            return

        # ── Event 1: Agentic Reasoning Trail ──────────────────────────────────
        # Show the intermediate queries so the user can see how the agent
        # refined its search — this is the "agentic reasoning" in action.
        trail = self._format_trail(prediction)
        yield _make_event(ctx, self.name, trail)

        # ── Event 2: Final Answer ─────────────────────────────────────────────
        yield _make_event(ctx, self.name, prediction.answer)

    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _format_trail(prediction) -> str:
        """
        Build a human-readable summary of the multi-hop reasoning trail.

        This is emitted as a *separate* event before the final answer so that
        the ADK web UI (or Streamlit) can render it as its own message bubble,
        making the agent's intermediate reasoning clearly visible.
        """
        lines = [
            "**[Multi-Hop Research Trail]**\n",
            f"**Hop 1 Query:** `{prediction.hop1_query}`",
            f"  → Retrieved **{len(prediction.hop1_passages)}** passage(s) from Wikipedia\n",
            f"**Hop 2 Query (refined):** `{prediction.hop2_query}`",
            f"  → Retrieved **{len(prediction.hop2_passages)}** passage(s) from Wikipedia\n",
        ]

        # Show a snippet of each retrieved passage
        for label, passages in [
            ("Hop 1", prediction.hop1_passages),
            ("Hop 2", prediction.hop2_passages),
        ]:
            if passages:
                lines.append(f"**{label} Sources:**")
                for i, p in enumerate(passages, 1):
                    # Trim long passages to keep the trail readable
                    snippet = p[:200].replace("\n", " ")
                    lines.append(f"  {i}. {snippet}...")

        lines.append("\n---\n**Synthesising final answer...**")
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _help_text() -> str:
        return (
            "**Deep Research Paper Agent** — Multi-Hop RAG\n\n"
            "Just ask any research question and the agent will:\n"
            "1. Generate a search query and retrieve Wikipedia passages (Hop 1)\n"
            "2. Refine the query based on what it learned and retrieve more (Hop 2)\n"
            "3. Synthesise a comprehensive answer from all retrieved evidence\n\n"
            "**Example questions:**\n"
            "- What is the Transformer architecture and how does self-attention work?\n"
            "- How does CRISPR-Cas9 gene editing work?\n"
            "- What are the key principles of quantum computing?\n\n"
            "Type `help` to see this message again."
        )

# =============================================================================
# ROOT AGENT — required by `adk web` for auto-discovery
# =============================================================================

# ADK's `adk web` command scans the package for a `root_agent` variable.
# This mirrors the pattern in Hospital_Agents/medical_agent/agent.py
# and System_Monitoring_Agent/health_agent.py.

root_agent = DeepResearchAgent(
    name="DeepResearchAgent",
    description=(
        "A Multi-Hop Retrieval-Augmented Generation (RAG) research agent. "
        "Given any research question it performs two rounds of Wikipedia search, "
        "each round informed by the previous, then synthesises a comprehensive answer."
    ),
    num_passages=3,
)
