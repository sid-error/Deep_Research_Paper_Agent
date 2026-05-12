"""
=============================================================================
  main.py — Deep Research Paper Agent  (CLI entry point)
=============================================================================
Runs the agent through the Google ADK Runner — the same wiring used by
Chat_Agent/app.py and System_Monitoring_Agent/health_agent.py.

Usage
─────
    python main.py
    python main.py --question "How does CRISPR work?"
    python main.py --demo            # runs all built-in demo questions
    python main.py --num-passages 5  # retrieve more passages per hop

For the interactive web UI:
    adk web deep_research_agent
=============================================================================
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import asyncio
import sys
import textwrap

# Windows: use compatible event loop policy (same fix as Chat_Agent/app.py)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ── Google ADK ────────────────────────────────────────────────────────────────
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ── Local ADK agent ───────────────────────────────────────────────────────────
# Import from the ADK sub-package (deep_research_agent/agent.py)
from deep_research_agent.agent import DeepResearchAgent


# =============================================================================
# DISPLAY HELPERS
# =============================================================================

def _wrap(text: str, width: int = 88, indent: str = "   ") -> str:
    return textwrap.fill(text, width=width, initial_indent=indent,
                         subsequent_indent=indent)


def _bar(char: str = "=", n: int = 62) -> str:
    return char * n


def _section(title: str) -> None:
    print(f"\n{_bar('-')}\n  {title}\n{_bar('-')}")


# =============================================================================
# DEMO QUESTIONS
# =============================================================================

DEMO_QUESTIONS = [
    "What are the key mechanisms behind the Transformer architecture and how did it revolutionise NLP?",
    "How does CRISPR-Cas9 gene editing work and what are its main medical applications?",
    "What is the role of attention mechanisms in large language models?",
]


# =============================================================================
# ADK RUNNER HELPERS
# =============================================================================

async def run_query(
    runner: Runner,
    session_service: InMemorySessionService,
    session_id: str,
    question: str,
) -> None:
    """
    Send one question through the ADK Runner and print each Event response.

    This mirrors the pattern in Chat_Agent/app.py's get_response_stream()
    and System_Monitoring_Agent/health_agent.py's main().

    The runner.run_async call emits multiple Events:
      - Event 1: The multi-hop reasoning trail (intermediate queries + sources)
      - Event 2: The final synthesised answer
    """
    user_msg = types.Content(
        role="user",
        parts=[types.Part(text=question)],
    )

    print(f"\n{_bar()}")
    print(f"  Question: {question}")
    print(_bar())

    async for event in runner.run_async(
        session_id=session_id,
        user_id="researcher",
        new_message=user_msg,
    ):
        # Each event has a Content object with text parts
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    # Identify event type by content prefix
                    text = part.text.strip()
                    if text.startswith("**[Multi-Hop Research Trail]**"):
                        _section("Agentic Reasoning Trail")
                        # Print trail lines without markdown bold asterisks
                        for line in text.split("\n"):
                            stripped = line.replace("**", "").strip()
                            if stripped:
                                print(f"  {stripped}")
                    elif text.startswith("[Error"):
                        print(f"\n  ERROR: {text}")
                    else:
                        _section("Final Answer")
                        # Word-wrap each paragraph of the answer
                        for para in text.split("\n"):
                            if para.strip():
                                print(_wrap(para))
                            else:
                                print()

    print(f"\n{_bar()}\n")


async def amain(questions: list, num_passages: int) -> None:
    """
    Async main: build the ADK components and run all questions.

    Uses InMemorySessionService (no database required) — same lightweight
    approach as the ADK examples for CLI-only use-cases.
    """
    # ── Build the ADK agent ───────────────────────────────────────────────────
    print(f"\n{_bar()}")
    print("  Deep Research Paper Agent")
    print("  Multi-Hop RAG | DSPy | Google Gemini | Google ADK")
    print(_bar())

    agent = DeepResearchAgent(
        name="DeepResearchAgent",
        description="Multi-Hop RAG research agent powered by DSPy and Gemini.",
        num_passages=num_passages,
    )
    print("[OK] Agent initialised")

    # ── ADK Session Service (in-memory for CLI) ───────────────────────────────
    # The same pattern as health_agent.py's main(), but using InMemorySessionService
    # instead of DatabaseSessionService since the CLI doesn't need persistence.
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="deep_research_app",
        user_id="researcher",
        session_id="cli_session",
    )
    print(f"[OK] Session created: {session.id}")

    # ── ADK Runner ────────────────────────────────────────────────────────────
    runner = Runner(
        app_name="deep_research_app",
        agent=agent,
        session_service=session_service,
    )
    print("[OK] ADK Runner ready\n")

    # ── Process each question ─────────────────────────────────────────────────
    for question in questions:
        await run_query(runner, session_service, session.id, question)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep Research Paper Agent — Multi-Hop RAG via Google ADK"
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        default=None,
        help="Research question to investigate (default: built-in demo question).",
    )
    parser.add_argument(
        "--num-passages", "-n",
        type=int,
        default=3,
        help="Number of Wikipedia passages to retrieve per hop (default: 3).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run all 3 built-in demo questions.",
    )
    args = parser.parse_args()

    if args.demo:
        questions = DEMO_QUESTIONS
    elif args.question:
        questions = [args.question]
    else:
        questions = [DEMO_QUESTIONS[0]]

    asyncio.run(amain(questions, args.num_passages))


if __name__ == "__main__":
    main()
