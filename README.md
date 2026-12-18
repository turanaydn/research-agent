# research-agent

**A from-scratch, framework-free AI research agent: it plans, searches, reads, and writes a cited Markdown report.**

[![CI](https://github.com/turanaydn/research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/turanaydn/research-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)

<p align="center"><img src="docs/demo.gif" alt="Demo" width="800"></p>

> The demo GIF is not generated yet. Record it with [`vhs`](https://github.com/charmbracelet/vhs):
> configure `.env`, then run `vhs docs/demo.tape` (writes `docs/demo.gif`). Alternative:
> `asciinema rec` + [`agg`](https://github.com/asciinema/agg) to convert the cast to a GIF.

## Features

- **Hand-written agent loop** (plan -> tool loop -> synthesis), no agent framework. See [docs/architecture.md](docs/architecture.md).
- **Provider-agnostic:** Anthropic and OpenAI behind one `LLMProvider` interface; provider and model come from `.env`.
- **Three tools:** `web_search` (DuckDuckGo via `ddgs`, no key; optional Tavily), `fetch_page` (`httpx` + `trafilatura`, token-aware truncation), `save_note`.
- **Cited reports:** numbered `[n]` citations, source list with URL and access date. Citation numbers are validated and renumbered in code, so the source list can only contain pages that were actually read.
- **Safety limits:** max steps, max sources, timeouts, retry with exponential backoff, URL cache, basic SSRF guard.
- **Observability:** JSONL trace per run (`runs/`) and an end-of-run table with steps, tool calls, tokens, estimated cost and duration.
- **Async** page fetching, English or Turkish reports (`--lang`), typed, linted (`ruff`, `mypy --strict`), tested without network or API keys.

## Architecture

```mermaid
flowchart LR
    U[User topic] --> P[Planner]
    P -->|sub-questions| LOOP
    subgraph LOOP[Tool loop - bounded by max_steps]
        direction LR
        M[LLM turn] -->|tool calls| T{ToolRegistry}
        T --> S[web_search]
        T --> F[fetch_page]
        T --> N[save_note]
        S & F & N -->|results| M
    end
    LOOP -->|sources + notes| Y[Synthesizer]
    Y --> R[Report builder<br/>citations + sources]
    R --> O[(reports/*.md)]
    LOOP -.-> J[(runs/*.jsonl)]
```

## How it works

1. **Plan.** One LLM call turns the topic into `--depth` focused sub-questions.
2. **Research loop.** The model is given the sub-questions and three tools. Each turn it may call several tools; independent calls run in parallel with `asyncio.gather`. Tool results (including errors) go back to the model. The loop ends when the model stops calling tools or `MAX_STEPS` is reached. Every page read by `fetch_page` becomes a numbered source, up to `--max-sources`.
3. **Synthesize.** One LLM call sees all sources and notes and writes the report body, citing only source numbers it was given and stating contradictions or gaps.
4. **Assemble.** `report.py` removes citations to non-existent sources, renumbers by first appearance, appends the source list, and saves `reports/<date>-<slug>.md`.

## Quick start

```bash
# 1. Install (Python 3.11+)
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Configure: set a provider key and a model name (see the table below)
cp .env.example .env

# 3. Run
research-agent "recent advances in solar cell efficiency" --depth 3 --max-sources 8 --lang en --output reports/
```

CLI options: `--depth/-d` (sub-questions, 1-10), `--max-sources/-s`, `--lang/-l` (`en`|`tr`), `--output/-o`, `--max-steps`, `--version`.

## Example output

A shortened excerpt of the report layout (see [`examples/`](examples/); those files are **format samples written by hand**, not real model output):

```markdown
## TL;DR
Every factual claim carries a numbered citation such as [1]. ...

## Findings
### Citations
Claims are followed by `[n]` markers that map to the source list at the bottom [1]. ...

## Sources
1. Placeholder source A. <https://example.com/source-a> (accessed: 2026-12-18)
```

## Run summary

Printed after every run (values below are an **illustrative format example**, not a benchmark; your numbers depend on model, topic and prices you set):

| Metric | Example |
| --- | --- |
| Research steps | 5 |
| LLM calls | 7 |
| Tool calls | fetch_page x6, save_note x2, web_search x4 |
| Input / output tokens | 41,200 / 3,100 |
| Estimated cost | computed from `PRICE_*` |
| Duration | 48 s |

## Configuration

All settings are environment variables (or `.env`). Model names are never hard-coded.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | - | Required when provider is `anthropic` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | - | Required when provider is `openai` |
| `OPENAI_BASE_URL` | - | Optional OpenAI-compatible endpoint |
| `MAX_OUTPUT_TOKENS` | `4096` | Max tokens per LLM response |
| `SEARCH_PROVIDER` | `ddgs` | `ddgs` (no key) or `tavily` |
| `TAVILY_API_KEY` | - | Required for `tavily` |
| `SEARCH_MAX_RESULTS` | `5` | Results per search |
| `MAX_STEPS` | `15` | Max research-loop LLM turns |
| `MAX_SOURCES` | `8` | Max pages read (CLI `--max-sources` overrides) |
| `REQUEST_TIMEOUT` | `20` | HTTP timeout, seconds |
| `MAX_RETRIES` | `3` | Attempts per LLM/HTTP/search call |
| `RETRY_BASE_DELAY` | `1.0` | Backoff base, seconds (doubles each retry) |
| `MAX_PAGE_TOKENS` | `3000` | Approximate token cap per fetched page |
| `RUNS_DIR` | `runs` | Where JSONL traces are written |
| `PRICE_INPUT_PER_MTOK` / `PRICE_OUTPUT_PER_MTOK` | `0` | USD per 1M tokens for the cost estimate (0 hides it) |

## Development

```bash
make install   # editable install, dev tools, pre-commit
make format    # ruff fix + format
make check     # ruff, ruff format --check, mypy, pytest
```

## Limitations

- Reports are only as good as the pages found; claims are *instructed* to be grounded, not verified. Spot-check citations.
- No JavaScript rendering, no PDF support yet. Paywalled pages fail to extract.
- Token truncation uses a ~4 chars/token estimate.

## Roadmap

- [ ] Web UI (streaming progress)
- [ ] PDF support
- [ ] Expose as an MCP server
- [ ] LangGraph version for side-by-side comparison
- [ ] Automated citation-support checks (LLM-as-judge)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please use Conventional Commits.

## License

[MIT](LICENSE)

---

## Türkçe Özet

**research-agent**, bir konuyu alt sorulara bölen, web'de arayan, sayfaları okuyan ve **numaralı atıflı bir Markdown raporu** üreten, hiçbir agent framework'ü kullanmayan bir yapay zekâ araştırma asistanıdır.

```bash
pip install -e ".[dev]"
cp .env.example .env        # sağlayıcı anahtarını ve model adını girin
research-agent "2026'da güneş enerjisi verimliliğindeki gelişmeler" --depth 3 --max-sources 8 --lang tr --output reports/
```

- Anthropic ve OpenAI desteklenir; model adları `.env` dosyasından okunur.
- Adım sayısı, kaynak sayısı, zaman aşımı ve yeniden deneme sınırları vardır.
- Her çalışma `runs/` altına JSONL iz bırakır ve sonunda adım, araç, token, maliyet ve süre özeti basar.
- Raporlar yalnızca gerçekten okunan sayfaları kaynak gösterir; atıf numaraları kodda doğrulanır.
- `examples/` içindeki dosyalar elle yazılmış **biçim örnekleridir**, gerçek model çıktısı değildir.
