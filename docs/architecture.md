# Architecture and design decisions

## Overview

```mermaid
flowchart TD
    U[User topic + options] --> P[Planner<br/>1 LLM call, no tools]
    P -->|sub-questions| L
    subgraph L[Research loop - max_steps]
        direction TB
        M[LLM turn with tools] -->|tool calls| R[ToolRegistry]
        R --> S[web_search]
        R --> F[fetch_page]
        R --> N[save_note]
        S & F & N -->|results| M
    end
    L -->|sources + notes| Y[Synthesizer<br/>1 LLM call, no tools]
    Y -->|Markdown body| C[report.py<br/>renumber citations, add source list]
    C --> O[(reports/*.md)]
    L -.events.-> T[(runs/*.jsonl)]
```

| Module | Responsibility |
| --- | --- |
| `agent.py` | The three phases and the loop. No I/O of its own. |
| `llm/` | `LLMProvider` interface, neutral `Message`/`ToolCall` types, Anthropic and OpenAI adapters. |
| `tools/` | `ToolRegistry` plus `web_search`, `fetch_page`, `save_note`; `ResearchState` holds sources/notes. |
| `prompts.py` | Every prompt in one file. |
| `report.py` | Citation renumbering, source list, file naming. |
| `tracing.py` | JSONL events, token and cost accounting, summary table. |
| `retry.py` | Async retry with exponential backoff and jitter. |
| `config.py` | `pydantic-settings`; the only place that reads the environment. |

## Decisions and reasons

**Why no agent framework?** The point of the project is to show what an agent *is*: a loop that
calls a model, executes the tools it asks for, feeds results back, and stops on a condition. That
is about 40 lines (`ResearchAgent._research`). A framework would hide exactly this. The code is
kept modular (neutral message types, a registry, three pure-ish phases) so each phase can become a
node in LangGraph later with little rewriting.

**Why a neutral message format?** Anthropic and OpenAI disagree on how tool calls and results are
represented (content blocks vs. `tool_calls` and `tool` role messages). The agent speaks only
`Message`/`ToolCall`; each adapter translates at the edge. Adding a provider means one file.

**Why plan -> loop -> synthesize instead of one big loop?**
- Planning gives the loop a checklist, which keeps it from wandering.
- A separate synthesis call sees *all* sources at once and is told to use only them, which is
  better for grounding than writing the report incrementally.
- Each phase has a distinct prompt and limit, and is easy to evaluate on its own.

**Why are citations renumbered in code?** The model is asked to cite `[n]` using the numbers shown
with each source. `report.renumber_citations` then (1) removes citations to sources that do not
exist, (2) renumbers by order of first appearance and (3) lists only sources that were actually
cited. The source list (title, URL, access date) is generated from data the agent really fetched,
never by the model, so it cannot contain an invented URL.

**Why is `fetch_page` the only way to create a source?** Search snippets are too thin to support
claims. Requiring a full read makes "cited" mean "read".

**Grounding limits.** The prompts forbid outside knowledge and require uncertainty to be stated,
but nothing can *prove* a claim is supported by its source. Treat the report as a well-organised
reading list, and spot-check citations.

**Safety limits** (all configurable in `.env`): `MAX_STEPS`, `MAX_SOURCES`, `REQUEST_TIMEOUT`,
`MAX_RETRIES`/`RETRY_BASE_DELAY`, `MAX_PAGE_TOKENS`. Identical URLs are downloaded once (cache plus a
per-URL lock, so parallel duplicates collapse). `fetch_page` refuses non-HTTP(S) URLs, `localhost`
and private/loopback IP literals. This is a basic guard, not a full SSRF defence: it does not
resolve DNS or check redirect targets.

**Tool failures are data, not crashes.** `ToolRegistry.execute` never raises; unknown tools, bad
arguments and failed downloads come back as `is_error` tool results so the model can adapt (try
another URL, rephrase the query).

**Parallelism.** Tool calls returned in one model turn run with `asyncio.gather`; page downloads
are additionally bounded by a semaphore.

**Retries live in one place.** The SDKs' built-in retries are disabled; `retry_async` wraps every
LLM, search and HTTP call with the same backoff policy.

**Token counting is approximate.** Truncation uses ~4 characters per token to avoid a tokenizer
dependency per provider. Reported usage comes from the provider's own response.

## Porting to LangGraph (sketch)

`plan`, `research` (a loop node with a conditional edge on "has tool calls"), and `synthesize`
map to graph nodes; `ResearchState` becomes the graph state; `ToolRegistry` becomes the tool node.
