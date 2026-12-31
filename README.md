# DocRAG — private local document Q&A for Windows

Ask questions about the documents in **`C:\doc`** and get answers from a
**local** LLM, with citations to the exact passages used. Nothing leaves
the PC: indexing, retrieval and generation are all local.

## How it works

1. **Extract** text from each document (txt, md, html, csv, json, docx,
   odt, xlsx, ods, pptx, source code, PDF if the optional `pypdf`
   package is installed, and photos of text via a local Ollama
   vision model for OCR).
2. **Chunk** the text into overlapping passages (~1,400 characters).
3. **Embed** each chunk into a vector — Ollama's `nomic-embed-text` if
   Ollama is running, otherwise a built-in hashing embedding so the
   tool still works with zero setup.
4. **Store** documents, chunks, vectors and a full-text index in one
   SQLite file (`%LOCALAPPDATA%\DocRAG\index.sqlite`).
5. **Retrieve** with hybrid search: BM25 keyword ranking (SQLite FTS5)
   plus vector cosine ranking, fused by reciprocal-rank fusion.
6. **Answer** with a local LLM — Ollama (`llama3.1:8b` by default) or a
   llama.cpp server — instructed to use only the retrieved passages and
   cite them as `[1]`, `[2]`, … If no LLM is reachable, DocRAG returns
   the passages verbatim instead of inventing an answer.

Re-indexing is incremental: unchanged files (by SHA-256) are skipped,
changed files are re-chunked, deleted files are removed from the index.

## Windows setup (when the PC is free)

Prerequisites: Python 3.11+ (`py --version`), and optionally
[Ollama](https://ollama.com) for real embeddings + answers:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Then, from this folder:

```powershell
.\install-windows.ps1     # creates C:\doc if missing, checks Python/Ollama
.\run-docrag.bat index    # index C:\doc
.\run-docrag.bat serve    # web UI at http://127.0.0.1:8765
```

Or use the CLI directly:

```powershell
py docrag.py doctor
py docrag.py index
py docrag.py ask "What does the boiler manual say about flow temperature?"
py docrag.py search "Tang Mega congestion"   # passages only, no LLM
py docrag.py --root D:\papers index          # different folder
```

## Configuration

Copy `config.example.json` to `config.json` and edit, then pass
`--config config.json`, or use CLI flags (`--root`, `--db`,
`--llm-model`, `--llm-backend ollama|llamacpp|none`,
`--embed-provider auto|ollama|hash`, …).

Note: the embedding provider/model used at index time is recorded in
the index. Switching provider requires `index --force` so query vectors
match indexed vectors; DocRAG refuses a silent mismatch.

## llama.cpp instead of Ollama

Run `llama-server -m your-model.gguf --port 8080`, then:

```powershell
py docrag.py --llm-backend llamacpp ask "..."
```

(Embeddings still come from Ollama or the hashing fallback.)

## Tests

```powershell
py -m unittest discover -s tests -v
```

Tests cover indexing, hybrid search ranking, incremental updates and
stale-file removal, extractive fallback answers with sources, chunking,
docx/html extraction, citation prompting and config loading. They run
fully offline (hashing embeddings, no LLM).

## Limits, honestly

- Vector search scans all chunk vectors in Python — fine for a personal
  folder (tens of thousands of chunks), not a million-document corpus.
- Hashing embeddings are a fallback, not a substitute for a real
  embedding model; install Ollama for semantic search quality.
- Scanned-image PDFs have no text layer and will index as empty.
  Photos of text (png/jpg/webp) are OCR'd by a local Ollama vision
  model at index time; nothing is sent to a cloud service.
- The web UI binds to 127.0.0.1 only and has no authentication —
  it is a single-user local tool, do not expose it to a network.

## Privacy

Documents, the index, queries and answers stay on the PC. The web UI
binds to 127.0.0.1 only. The git repository contains code only:
`.gitignore` excludes the corpus folder, index database, local
config and model files, so private data cannot be committed by
accident.

## Licence

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 LenaOS Team / Jeff Davies.
