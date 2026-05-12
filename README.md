# Deep Research Paper Agent 🔬

A **Multi-Hop Retrieval-Augmented Generation (RAG)** agent built with [DSPy](https://dspy.ai) and **Google Gemini**. The agent performs two rounds of search-and-retrieve before synthesising a comprehensive answer — mimicking how a human researcher iteratively refines their investigation.

---

## 🏗️ Architecture

```
User Question
      │
      ▼
 ┌─────────────────── MultiHopResearcher ────────────────────┐
 │                                                            │
 │  HOP 1  ── GenerateSearchQuery ──► ColBERTv2 Retriever   │
 │                  (context = "")         passages_1         │
 │                                                            │
 │  HOP 2  ── GenerateSearchQuery ──► ColBERTv2 Retriever   │
 │                (context = passages_1)   passages_2         │
 │                                                            │
 │  FINAL  ── GenerateAnswer ◄── passages_1 + passages_2    │
 │                                    ▼                       │
 │                            Comprehensive Answer            │
 └────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Role |
|---|---|
| `GenerateSearchQuery` (DSPy Signature) | Given prior context + question → refined search query |
| `GenerateAnswer` (DSPy Signature) | Given merged evidence + question → final answer |
| `MultiHopResearcher` (DSPy Module) | Orchestrates two hops and final synthesis |
| **Gemini 2.0 Flash** | Language model backend (via DSPy/LiteLLM) |
| **ColBERTv2 Wikipedia** | Free public retriever (~21M passages) |

---

## 📁 File Structure

```
Deep_Research_Paper_Agent/
├── agent.py          # Core DSPy signatures and MultiHopResearcher module
├── main.py           # CLI entry point with pretty output
├── requirements.txt  # Python dependencies
├── .env              # Your API key (not committed)
└── .env.example      # Template for .env
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
# From the Deep_Research_Paper_Agent directory
pip install -r requirements.txt
```

### 2. Configure API Key

The `.env` file is already populated from the project's shared API key. If you need a fresh one:

```powershell
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 3. Run the Agent

```powershell
# Default demo question (Transformer architecture)
python main.py

# Custom question
python main.py --question "How does quantum entanglement work?"

# Run all built-in demo questions
python main.py --demo

# Retrieve more passages per hop (default = 3)
python main.py --question "Explain CRISPR" --num-passages 5
```

---

## 📊 Sample Output

```text
==============================================================
  Deep Research Paper Agent
  Multi-Hop RAG | DSPy | Google Gemini | Google ADK
==============================================================
[OK] Agent initialised
[OK] Session created: cli_session
[OK] ADK Runner ready

==============================================================
  Question: What are the key mechanisms behind the Transformer...
==============================================================

============================================================
[HOP 1] Generating initial search query...
============================================================
   Query : Transformer architecture key mechanisms
   [ColBERTv2 unreachable (ConnectTimeout). Switching to Wikipedia REST API for this session.]
   [Retriever: Wikipedia REST API, 3 passage(s)]
   Got 3 passage(s).

============================================================
[HOP 2] Generating refined search query...
============================================================
   Query : Transformer architecture natural language processing NLP revolution
   [Retriever: Wikipedia REST API, 3 passage(s)]
   Got 3 passage(s).

============================================================
[FINAL] Synthesising answer from combined context...
============================================================

--------------------------------------------------------------
  Agentic Reasoning Trail
--------------------------------------------------------------
  [Multi-Hop Research Trail]
  Hop 1 Query: `Transformer architecture key mechanisms`
  → Retrieved 3 passage(s) from Wikipedia
  Hop 2 Query (refined): `Transformer architecture natural language processing NLP revolution`
  → Retrieved 3 passage(s) from Wikipedia

--------------------------------------------------------------
  Final Answer
--------------------------------------------------------------
   The Transformer architecture is a family of artificial neural network architectures
   based on the multi-head attention mechanism. In this architecture, text is converted
   to numerical representations called tokens...
```

---

## 🧠 How DSPy Enables This

### Signatures (Typed I/O contracts)
DSPy Signatures define *what* the LM should do — inputs, outputs, and docstring instructions — without requiring prompt engineering:

```python
class GenerateSearchQuery(dspy.Signature):
    """Given context and question, produce a focused search query."""
    context: str = dspy.InputField(...)
    question: str = dspy.InputField(...)
    search_query: str = dspy.OutputField(...)
```

### ChainOfThought (Reasoning module)
`dspy.ChainOfThought(Signature)` wraps a Signature with step-by-step reasoning before committing to an output — improving query quality.

### ColBERTv2 Retriever
The public Stanford ColBERTv2 endpoint indexes ~21M Wikipedia passages, requiring no local database setup.

---

## 📚 References

- [DSPy Documentation](https://dspy.ai/learn/)
- [DSPy Multi-Hop RAG Tutorial](https://dspy.ai/tutorials/multihop_search/)
- [Google Gemini API](https://ai.google.dev/)
- ["Attention Is All You Need" (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [ColBERTv2 Paper](https://arxiv.org/abs/2112.01488)
