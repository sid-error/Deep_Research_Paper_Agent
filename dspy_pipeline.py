"""
=============================================================================
  Deep Research Paper Agent — Multi-Hop RAG with DSPy + Google Gemini
=============================================================================

Architecture overview
─────────────────────
User Question
      │
      ▼
 ┌──────────────────────────────────────────┐
 │          MultiHopResearcher              │
 │                                          │
 │  HOP 1                                   │
 │  ┌──────────────────────────────────┐    │
 │  │ GenerateSearchQuery (Sig 1)      │    │
 │  │  input : context="", question    │    │
 │  │  output: search_query            │    │
 │  └──────────────────┬───────────────┘    │
 │                     │ query_1            │
 │                     ▼                    │
 │    WikipediaRetriever (REST API)         │
 │                     │ passages_1         │
 │                     ▼                    │
 │  HOP 2                                   │
 │  ┌──────────────────────────────────┐    │
 │  │ GenerateSearchQuery (Sig 1)      │    │
 │  │  input : context=passages_1,     │    │
 │  │           question               │    │
 │  │  output: search_query            │    │
 │  └──────────────────┬───────────────┘    │
 │                     │ query_2            │
 │                     ▼                    │
 │    WikipediaRetriever (REST API)         │
 │                     │ passages_2         │
 │                     ▼                    │
 │  FINAL STEP                              │
 │  ┌──────────────────────────────────┐    │
 │  │ GenerateAnswer (Sig 2)           │    │
 │  │  input : context = passages_1    │    │
 │  │           + passages_2,          │    │
 │  │           question               │    │
 │  │  output: answer                  │    │
 │  └──────────────────────────────────┘    │
 └──────────────────────────────────────────┘

Retriever strategy
──────────────────
Primary   : DSPy's built-in ColBERTv2 (Stanford public demo — ~21M Wikipedia passages)
Fallback  : Wikipedia REST API (always-available, free, returns article summaries)
The system tries ColBERTv2 first and automatically falls back to Wikipedia REST API
if the ColBERTv2 endpoint times out or is unreachable.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import sys
import urllib.parse
import urllib.request
import json as _json

# Force UTF-8 output on Windows so emoji characters print without errors
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Third-party ───────────────────────────────────────────────────────────────
import dspy
from dotenv import load_dotenv


# =============================================================================
# 1. ENVIRONMENT SETUP
# =============================================================================

def configure_dspy() -> dspy.LM:
    """
    Load API credentials and wire DSPy to:
      - LLM      : Google Gemini 2.0 Flash (via LiteLLM)
      - Retriever: ColBERTv2 with Wikipedia REST API fallback

    DSPy's `dspy.configure()` sets global defaults so every Predict /
    ChainOfThought call in this process automatically uses the same LM.

    Returns
    -------
    dspy.LM
        The configured language model instance.
    """
    load_dotenv()  # reads .env from the current working directory (or parents)

    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_api_key:
        raise EnvironmentError(
            "Neither GEMINI_API_KEY nor GOOGLE_API_KEY found in environment. "
            "Please create a .env file (see .env.example)."
        )

    # ── Language Model ────────────────────────────────────────────────────────
    # DSPy uses LiteLLM under the hood.
    # For Gemini, the model string follows the pattern: "gemini/<model-name>"
    lm = dspy.LM(
        model="gemini/gemini-2.0-flash",
        api_key=gemini_api_key,
        max_tokens=2048,        # cap on response length
        temperature=0.3,        # lower = more deterministic / factual
    )

    # ── Configure DSPy globally ───────────────────────────────────────────────
    # We do NOT configure a global rm here because the MultiHopResearcher
    # uses the WikipediaRetriever directly (with ColBERTv2 fallback logic).
    dspy.configure(lm=lm)

    print("[OK] DSPy configured -- LM: Gemini 2.0 Flash")
    return lm


# =============================================================================
# 2. RETRIEVER  (Wikipedia REST API with ColBERTv2 primary attempt)
# =============================================================================

class WikipediaRetriever:
    """
    A lightweight retriever that fetches Wikipedia article summaries using
    the free Wikipedia REST/MediaWiki APIs.  No API key, no local index required.

    Strategy
    --------
    1. Uses Wikipedia's full-text search API (action=query&list=search) which
       handles natural-language queries much better than OpenSearch.
    2. Fetches the extract/summary for each matching article.
    3. Returns top-k passages (each passage = article title + first paragraph).

    This is the FALLBACK retriever when ColBERTv2 is unreachable.
    """

    BASE_API  = "https://en.wikipedia.org/w/api.php"
    BASE_REST = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
    TIMEOUT   = 15  # seconds

    def __call__(self, query: str, k: int = 3) -> list:
        """
        Retrieve up to `k` Wikipedia passage strings for the given query.

        Parameters
        ----------
        query : str   The search query (can be long / natural language)
        k     : int   Max number of passages to return

        Returns
        -------
        list[str]  Text passages (Wikipedia article summaries)
        """
        # Step 1 – Full-text search to get matching article titles.
        # The 'list=search' action handles natural language queries far better
        # than OpenSearch because it uses Wikipedia's internal search engine.
        search_params = urllib.parse.urlencode({
            "action":   "query",
            "list":     "search",
            "srsearch": query,
            "srlimit":  k + 2,   # fetch extra to allow for empty extracts
            "format":   "json",
        })
        search_url = f"{self.BASE_API}?{search_params}"
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "DeepResearchPaperAgent/1.0 (educational)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as resp:
                data = _json.loads(resp.read().decode())
        except Exception as exc:
            print(f"   [Wikipedia search failed: {exc}]")
            return []

        # Extract matched article titles from the search results
        results = data.get("query", {}).get("search", [])
        titles  = [r["title"] for r in results][: k + 2]
        passages = []

        # Step 2 – Fetch the summary for each title using the REST summary API
        for title in titles:
            if len(passages) >= k:
                break
            encoded  = urllib.parse.quote(title.replace(" ", "_"))
            rest_url = self.BASE_REST.format(title=encoded)
            req2 = urllib.request.Request(
                rest_url,
                headers={"User-Agent": "DeepResearchPaperAgent/1.0 (educational)"},
            )
            try:
                with urllib.request.urlopen(req2, timeout=self.TIMEOUT) as resp2:
                    article = _json.loads(resp2.read().decode())
                extract = article.get("extract", "").strip()
                if extract:
                    # Trim to ~600 chars to keep context manageable
                    passages.append(f"[Wikipedia: {title}]\n{extract[:600]}")
            except Exception:
                pass  # silently skip failed individual article fetches

        return passages


class ColBERTWithFallback:
    """
    Tries the ColBERTv2 public endpoint first; on any connection error it
    gracefully switches to WikipediaRetriever for the remainder of the session.

    This makes the agent robust to network restrictions without losing the
    semantic quality of ColBERTv2 when it IS reachable.
    """

    COLBERT_URL = "http://20.102.90.50:2017/wiki17_abstracts"
    TIMEOUT     = 8   # seconds — short so we fail fast

    def __init__(self, k: int = 3):
        self.k = k
        self._colbert = None
        self._wiki    = WikipediaRetriever()
        self._use_colbert = True  # optimistic: try ColBERTv2 first

    def __call__(self, query: str, k: int | None = None) -> list:
        """
        Retrieve passages for `query`.

        Returns
        -------
        list[str]
        """
        k = k or self.k

        if self._use_colbert:
            try:
                # Lazy-init ColBERTv2 client
                if self._colbert is None:
                    self._colbert = dspy.ColBERTv2(url=self.COLBERT_URL)

                result = self._colbert(query, k=k)
                passages = [p.long_text if hasattr(p, "long_text") else str(p)
                            for p in result]
                if passages:
                    print("   [Retriever: ColBERTv2]")
                    return passages
            except Exception as exc:
                print(f"   [ColBERTv2 unreachable ({type(exc).__name__}). "
                      f"Switching to Wikipedia REST API for this session.]")
                self._use_colbert = False  # don't try again this session

        # ── Fallback: Wikipedia REST API ──────────────────────────────────────
        passages = self._wiki(query, k=k)
        print(f"   [Retriever: Wikipedia REST API, {len(passages)} passage(s)]")
        return passages


# =============================================================================
# 3. SIGNATURES
# =============================================================================

class GenerateSearchQuery(dspy.Signature):
    """
    Signature 1 – Query Generation
    ─────────────────────────────────
    Given what we already know (context) and the original user question,
    produce a *focused*, *web-search-style* query that will surface documents
    needed to answer the question more completely.

    On the FIRST hop context is empty (we have no prior evidence).
    On the SECOND hop context contains passages from hop 1, so the query
    should refine / drill deeper into an aspect not yet covered.

    Inputs
    ──────
    context  : str  -- Previously retrieved passages (may be empty on first hop)
    question : str  -- The original user research question

    Outputs
    ───────
    search_query : str -- A concise search query (15 words or fewer)
    """

    context: str = dspy.InputField(
        desc="Previously retrieved passages that inform what we already know. "
             "Empty string on the first hop."
    )
    question: str = dspy.InputField(
        desc="The original research question from the user."
    )
    search_query: str = dspy.OutputField(
        desc="A highly concise, keyword-based search query (maximum 2-4 essential words). "
             "Do NOT use full sentences, punctuation, or complex phrasing. Act like you are "
             "typing keywords into a traditional search engine."
    )


class GenerateAnswer(dspy.Signature):
    """
    Signature 2 – Final Answer Synthesis
    ──────────────────────────────────────
    Given the *combined* evidence gathered over both retrieval hops plus the
    original question, produce a comprehensive, well-structured answer.

    Inputs
    ──────
    context  : str  -- All retrieved passages (hop 1 + hop 2 combined)
    question : str  -- The original research question

    Outputs
    ───────
    answer : str -- A detailed, accurate answer grounded in the provided context
    """

    context: str = dspy.InputField(
        desc="All retrieved passages from both retrieval hops (concatenated). "
             "Ground your answer strictly in this evidence."
    )
    question: str = dspy.InputField(
        desc="The original research question from the user."
    )
    answer: str = dspy.OutputField(
        desc="A detailed, well-structured answer that directly addresses the "
             "question. Cite specific facts from the context passages."
    )


# =============================================================================
# 4. MODULE
# =============================================================================

class MultiHopResearcher(dspy.Module):
    """
    A two-hop retrieval-augmented generation (RAG) module.

    How it works
    ────────────
    1. Hop 1 : Generate an initial search query from just the question,
               retrieve top-k Wikipedia/ColBERTv2 passages.
    2. Hop 2 : Feed hop-1 passages back as context, generate a *refined*
               follow-up query, retrieve another top-k passages.
    3. Final  : Merge all passages and synthesise a comprehensive answer.

    This iterative approach mirrors how a human researcher would:
      - First skim relevant material
      - Then dig deeper into specific details that are still unclear
      - Finally synthesise everything into a coherent response

    Parameters
    ──────────
    num_passages : int
        Number of passages to retrieve per hop (default = 3).
    """

    def __init__(self, num_passages: int = 3):
        super().__init__()
        self.num_passages = num_passages

        # ── Retriever ─────────────────────────────────────────────────────────
        # ColBERTv2 with automatic Wikipedia REST API fallback
        self.retriever = ColBERTWithFallback(k=num_passages)

        # ── Sub-modules ───────────────────────────────────────────────────────
        # ChainOfThought wraps a Signature and instructs the LM to *reason
        # step-by-step* before committing to the output field.  This is
        # especially useful for query generation where implicit reasoning
        # about "what we still need to find" matters.

        # Used in BOTH hop 1 and hop 2 (shared weights / prompt)
        self.generate_query = dspy.ChainOfThought(GenerateSearchQuery)

        # Used only for the final synthesis step
        self.generate_answer = dspy.ChainOfThought(GenerateAnswer)

    # ─────────────────────────────────────────────────────────────────────────
    def forward(self, question: str) -> dspy.Prediction:
        """
        Execute the two-hop research pipeline.

        Parameters
        ──────────
        question : str
            The user's research question.

        Returns
        ───────
        dspy.Prediction with fields:
            - answer        : str  -- Final synthesised answer
            - hop1_query    : str  -- Search query generated in hop 1
            - hop2_query    : str  -- Refined search query generated in hop 2
            - hop1_passages : list -- Raw passage strings from hop 1
            - hop2_passages : list -- Raw passage strings from hop 2
        """

        # =====================================================================
        # HOP 1 -- Bootstrap query from the bare question
        # =====================================================================

        # On the first hop there is no prior context, so we pass an empty string.
        # The LM must derive a useful starting query from the question alone.
        print("\n" + "=" * 60)
        print("[HOP 1] Generating initial search query...")
        print("=" * 60)

        hop1_result = self.generate_query(
            context="",      # no prior evidence yet
            question=question,
        )
        hop1_query: str = hop1_result.search_query

        print(f"   Query : {hop1_query}")

        # Retrieve top-k passages using ColBERTv2 (or Wikipedia fallback)
        hop1_passages = self.retriever(hop1_query, k=self.num_passages)
        hop1_context: str = self._format_passages(hop1_passages, label="Hop-1")

        print(f"   Got {len(hop1_passages)} passage(s).")

        # =====================================================================
        # HOP 2 -- Refine query using hop-1 evidence
        # =====================================================================

        # Now we feed the retrieved passages AS context.  The LM can reason:
        # "I know X from hop 1, but I still need Y to fully answer the question."
        # This produces a more targeted, drill-down query.
        print("\n" + "=" * 60)
        print("[HOP 2] Generating refined search query...")
        print("=" * 60)

        hop2_result = self.generate_query(
            context=hop1_context,
            question=question,
        )
        hop2_query: str = hop2_result.search_query

        print(f"   Query : {hop2_query}")

        hop2_passages = self.retriever(hop2_query, k=self.num_passages)
        hop2_context: str = self._format_passages(hop2_passages, label="Hop-2")

        print(f"   Got {len(hop2_passages)} passage(s).")

        # =====================================================================
        # FINAL STEP -- Merge context and generate answer
        # =====================================================================

        print("\n" + "=" * 60)
        print("[FINAL] Synthesising answer from combined context...")
        print("=" * 60)

        # Concatenate evidence from both hops into one rich context block
        combined_context = hop1_context + "\n\n" + hop2_context

        answer_result = self.generate_answer(
            context=combined_context,
            question=question,
        )

        # ── Return a Prediction with all intermediate artefacts ───────────────
        # Exposing the intermediate queries and passages makes the agent
        # transparent and debuggable — you can see exactly *why* it knows what
        # it knows.
        return dspy.Prediction(
            answer=answer_result.answer,
            hop1_query=hop1_query,
            hop2_query=hop2_query,
            hop1_passages=hop1_passages,
            hop2_passages=hop2_passages,
        )

    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _format_passages(passages: list, label: str = "") -> str:
        """
        Convert a list of raw passage strings into a single context block.

        Each passage is numbered and prefixed with its hop label so the LM
        can clearly distinguish evidence sources in multi-hop scenarios.

        Parameters
        ──────────
        passages : list[str]   -- Raw text passages from the retriever
        label    : str         -- A human-readable label, e.g. "Hop-1"

        Returns
        ───────
        str -- A formatted, numbered block of passages ready for an LM prompt
        """
        if not passages:
            return f"[{label}: No passages retrieved]"

        lines = []
        for i, p in enumerate(passages, start=1):
            lines.append(f"[{label} Passage {i}]\n{p}")
        return "\n\n".join(lines)
