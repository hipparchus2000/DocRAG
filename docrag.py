#!/usr/bin/env python3
"""DocRAG: private, local document question answering for Windows.

Design
------
* Documents stay on the PC (default folder: C:\\doc on Windows).
* Text is extracted and split into overlapping chunks.
* SQLite stores documents, chunks, a full-text (FTS5/BM25) index and
  embedding vectors (float32 blobs).  No cloud service is contacted.
* Retrieval is hybrid: BM25 keyword ranking + vector cosine ranking,
  fused with reciprocal-rank fusion.
* Answers come from a local LLM: Ollama (default) or a llama.cpp
  server (OpenAI-compatible endpoint).  If no LLM is reachable the
  tool returns an extractive answer made only of cited passages,
  rather than inventing text.

Only the Python standard library is required.  PDF extraction uses
pypdf if it happens to be installed (see requirements-optional.txt);
everything else (txt/md/html/csv/json/docx/...) is stdlib.
"""
from __future__ import annotations

import argparse
import base64
import array
import hashlib
import html.parser
import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable, Optional
from xml.etree import ElementTree

APP_NAME = "DocRAG"
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".log",
    ".ini", ".cfg", ".yaml", ".yml", ".xml", ".py", ".js", ".ts", ".html",
    ".htm", ".c", ".h", ".cpp", ".hpp", ".cs", ".java", ".rs", ".go",
}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".docx", ".pdf", ".odt", ".ods", ".xlsx", ".pptx", ".png", ".jpg", ".jpeg", ".webp"}


def default_root() -> Path:
    return Path(r"C:\doc") if os.name == "nt" else Path.home() / "doc"


def default_db_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / APP_NAME / "index.sqlite"
    return Path.home() / ".local" / "share" / "docrag" / "index.sqlite"


@dataclass
class Config:
    root: Path = field(default_factory=default_root)
    db: Path = field(default_factory=default_db_path)
    ollama_url: str = "http://127.0.0.1:11434"
    llamacpp_url: str = "http://127.0.0.1:8080"
    embed_provider: str = "auto"          # auto | ollama | hash
    embed_model: str = "nomic-embed-text"
    llm_backend: str = "auto"             # auto | ollama | llamacpp | none
    llm_model: str = "llama3.1:8b"
    chunk_chars: int = 1400
    chunk_overlap: int = 200
    top_k: int = 6

    @classmethod
    def load(cls, path: Optional[Path], overrides: dict) -> "Config":
        cfg = cls()
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for key, value in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, Path(value) if key in ("root", "db") else value)
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        cfg.root = Path(cfg.root)
        cfg.db = Path(cfg.db)
        return cfg


# --------------------------------------------------------------------------
# Text extraction
# --------------------------------------------------------------------------

class _HTMLText(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        if tag in ("p", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        return "\n".join(self.parts)


def extract_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for para in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in para.iter(f"{ns}t"))
        if text.strip():
            paragraphs.append(text.strip())
    return "\n\n".join(paragraphs)


def extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PDF support needs the optional pypdf package: "
                "py -m pip install pypdf"
            ) from exc
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _xml_texts(root, local_names):
    out=[]
    for node in root.iter():
        if node.tag.rsplit("}",1)[-1] in local_names:
            t="".join(x.text or "" for x in node.iter() if x.tag.rsplit("}",1)[-1] in ("t","span") or x is node)
            # simpler: all text under node
            t="".join(node.itertext()).strip()
            if t: out.append(t)
    return out

def extract_odf(path: Path) -> str:
    """ODT/ODS: content.xml paragraphs and table rows, stdlib only."""
    with zipfile.ZipFile(path) as zf:
        xml=zf.read("content.xml")
    root=ElementTree.fromstring(xml)
    lines=[]
    for node in root.iter():
        tag=node.tag.rsplit("}",1)[-1]
        if tag=="table-row":
            cells=[]
            for cell in node:
                if cell.tag.rsplit("}",1)[-1]=="table-cell":
                    cells.append("".join(cell.itertext()).strip())
            if any(cells): lines.append(" | ".join(cells))
        elif tag in ("p","h"):
            # skip paragraphs inside table cells (already in rows)
            t="".join(node.itertext()).strip()
            if t: lines.append(t)
    # ODS rows duplicate cell paragraphs; dedupe consecutive
    dedup=[]
    for l in lines:
        if not dedup or dedup[-1]!=l: dedup.append(l)
    return "\n".join(dedup)

def extract_xlsx(path: Path) -> str:
    """XLSX: shared strings + inline values per sheet row, stdlib only."""
    with zipfile.ZipFile(path) as zf:
        names=zf.namelist()
        shared=[]
        if "xl/sharedStrings.xml" in names:
            root=ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root:
                shared.append("".join(si.itertext()))
        lines=[]
        for name in sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            root=ElementTree.fromstring(zf.read(name))
            for row in root.iter():
                if row.tag.rsplit("}",1)[-1]!="row": continue
                cells=[]
                for c in row:
                    if c.tag.rsplit("}",1)[-1]!="c": continue
                    t=c.get("t")
                    v=None; is_text=None
                    for child in c:
                        tag=child.tag.rsplit("}",1)[-1]
                        if tag=="v": v=child.text
                        elif tag=="is": is_text="".join(child.itertext())
                    if t=="s" and v is not None:
                        try: cells.append(shared[int(v)])
                        except Exception: cells.append(v)
                    elif is_text: cells.append(is_text)
                    elif v is not None: cells.append(v)
                if any(cells): lines.append(" | ".join(cells))
    return "\n".join(lines)

def extract_pptx(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        lines=[]
        for name in sorted(n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")):
            root=ElementTree.fromstring(zf.read(name))
            texts=[n.text for n in root.iter() if n.tag.rsplit("}",1)[-1]=="t" and n.text]
            if texts: lines.append(" ".join(texts))
    return "\n\n".join(lines)

def _windows_ocr(path: Path) -> str:
    """Windows built-in OCR (WinRT), fully local and fast. Raises on failure."""
    import subprocess, tempfile
    script = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
function Await($task, $type) {
  $m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
  $net = $m.MakeGenericMethod($type).Invoke($null, @($task)); $net.Wait(); $net.Result
}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($args[0])) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$result.Text
"""
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as f:
        f.write(script); script_path = f.name
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                            "-File", script_path, str(path.resolve())],
                           capture_output=True, text=True, timeout=120)
    finally:
        Path(script_path).unlink(missing_ok=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"Windows OCR failed: {r.stderr.strip()[:300]}")
    return r.stdout.strip()

def extract_image_ocr(path: Path, cfg=None) -> str:
    """Photo of text -> OCR. Windows built-in first, local Ollama vision
    fallback. Nothing leaves the PC."""
    if os.name == "nt":
        try:
            return _windows_ocr(path)
        except Exception:
            pass  # fall through to local vision model
    url=(cfg.ollama_url if cfg else "http://127.0.0.1:11434").rstrip("/")
    model=(cfg.llm_model if cfg and cfg.llm_backend=="ollama" else "qwen3.5:4b")
    data=_post_json(f"{url}/api/generate", {
        "model": model, "stream": False, "think": False,
        "prompt": "Transcribe all text visible in this image exactly. Output only the transcription.",
        "images": [base64.b64encode(path.read_bytes()).decode()],
        "options": {"temperature": 0.0, "num_predict": 1024},
    })
    return data["response"].strip()


def extract_text(path: Path, cfg=None) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return extract_docx(path)
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in (".odt", ".ods"):
        return extract_odf(path)
    if suffix == ".xlsx":
        return extract_xlsx(path)
    if suffix == ".pptx":
        return extract_pptx(path)
    if suffix in (".png", ".jpg", ".jpeg", ".webp"):
        return extract_image_ocr(path, cfg)
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(text)
        return parser.text()
    return text


def chunk_text(text: str, size: int = 1400, overlap: int = 200) -> list[str]:
    """Split on paragraph/sentence boundaries where possible, with overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a paragraph break, then sentence end, then whitespace,
            # searching only the last 40% of the window.
            window = text[start:end]
            cut = -1
            for pattern in ("\n\n", ". ", "\n", " "):
                idx = window.rfind(pattern, int(size * 0.6))
                if idx > cut:
                    cut = idx + len(pattern)
            if cut > 0:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashEmbedder:
    """Deterministic local fallback embedding (word + char n-gram hashing).

    Weaker than a real embedding model, but dependency-free and useful
    for tests or machines without Ollama.  The provider used is stored
    in the index so queries always match the indexed vectors.
    """

    name = "hash"
    model = "hash-ngram-384"
    dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            words = re.findall(r"[a-z0-9]+", text.lower())
            features = list(words)
            features += [f"{a} {b}" for a, b in zip(words, words[1:])]
            for word in words:
                padded = f"#{word}#"
                features += [padded[i:i + 3] for i in range(len(padded) - 2)]
            for feat in features:
                digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[bucket] += sign
            out.append(_normalise(vec))
        return out


def _post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim: Optional[int] = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            data = _post_json(
                f"{self.base_url}/api/embed",
                {"model": self.model, "input": texts},
            )
            vectors = data["embeddings"]
        except Exception:
            vectors = []
            for text in texts:  # older Ollama API
                data = _post_json(
                    f"{self.base_url}/api/embeddings",
                    {"model": self.model, "prompt": text},
                )
                vectors.append(data["embedding"])
        vectors = [_normalise([float(v) for v in vec]) for vec in vectors]
        if vectors:
            self.dim = len(vectors[0])
        return vectors


def choose_embedder(cfg: Config):
    if cfg.embed_provider == "hash":
        return HashEmbedder()
    ollama = OllamaEmbedder(cfg.ollama_url, cfg.embed_model)
    if cfg.embed_provider == "ollama":
        return ollama
    # auto: probe Ollama once; fall back to hashing so indexing never blocks.
    try:
        ollama.embed(["probe"])
        return ollama
    except Exception:
        return HashEmbedder()


def pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> array.array:
    values = array.array("f")
    values.frombytes(blob)
    return values


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    # Vectors are stored normalised, so cosine == dot product.
    return sum(x * y for x, y in zip(a, b))


# --------------------------------------------------------------------------
# Index store
# --------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    indexed_at REAL NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(text, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
        VALUES ('delete', old.id, old.text);
END;
"""


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_meta(self, key: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value))

    def stats(self) -> dict:
        docs = self.conn.execute("SELECT COUNT(*) c FROM documents").fetchone()["c"]
        chunks = self.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
        errors = self.conn.execute(
            "SELECT COUNT(*) c FROM documents WHERE error IS NOT NULL"
        ).fetchone()["c"]
        return {
            "documents": docs,
            "chunks": chunks,
            "documents_with_errors": errors,
            "embed_provider": self.get_meta("embed_provider"),
            "embed_model": self.get_meta("embed_model"),
            "root": self.get_meta("root"),
        }


def iter_document_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            yield path


def index_documents(cfg: Config, force: bool = False,
                    log=lambda msg: print(msg)) -> dict:
    if not cfg.root.exists():
        raise FileNotFoundError(
            f"Document folder does not exist: {cfg.root} "
            f"(create it, or pass --root)")
    embedder = choose_embedder(cfg)
    store = Store(cfg.db)
    try:
        previous_provider = store.get_meta("embed_provider")
        previous_model = store.get_meta("embed_model")
        if (previous_provider and not force and
                (previous_provider != embedder.name or
                 previous_model != embedder.model)):
            raise RuntimeError(
                f"Index was built with {previous_provider}/{previous_model} "
                f"but current settings select {embedder.name}/{embedder.model}. "
                f"Re-run with --force to rebuild, or restore the old settings.")
        if force:
            store.conn.execute("DELETE FROM documents")
        store.set_meta("embed_provider", embedder.name)
        store.set_meta("embed_model", embedder.model)
        store.set_meta("root", str(cfg.root))

        seen: set[str] = set()
        indexed = skipped = failed = 0
        for path in iter_document_files(cfg.root):
            rel = str(path.relative_to(cfg.root))
            seen.add(rel)
            raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            row = store.conn.execute(
                "SELECT id, sha256 FROM documents WHERE path = ?",
                (rel,)).fetchone()
            if row and row["sha256"] == raw_hash and not force:
                skipped += 1
                continue
            stat = path.stat()
            try:
                text = extract_text(path, cfg)
                pieces = chunk_text(text, cfg.chunk_chars, cfg.chunk_overlap)
                vectors = embedder.embed(pieces) if pieces else []
                error = None
            except Exception as exc:  # record, keep indexing the rest
                pieces, vectors, error = [], [], str(exc)
                failed += 1
                log(f"  ! {rel}: {exc}")
            with store.conn:
                if row:
                    store.conn.execute(
                        "DELETE FROM documents WHERE id = ?", (row["id"],))
                cursor = store.conn.execute(
                    "INSERT INTO documents(path, sha256, size, mtime, "
                    "indexed_at, error) VALUES(?,?,?,?,?,?)",
                    (rel, raw_hash, stat.st_size, stat.st_mtime,
                     time.time(), error))
                doc_id = cursor.lastrowid
                store.conn.executemany(
                    "INSERT INTO chunks(document_id, ordinal, text, embedding) "
                    "VALUES(?,?,?,?)",
                    [(doc_id, i, piece, pack_vector(vec))
                     for i, (piece, vec) in enumerate(zip(pieces, vectors))])
            indexed += 1
            log(f"  indexed {rel} ({len(pieces)} chunks)")

        stale = [r["path"] for r in store.conn.execute(
            "SELECT path FROM documents").fetchall()
            if r["path"] not in seen]
        with store.conn:
            for rel in stale:
                store.conn.execute(
                    "DELETE FROM documents WHERE path = ?", (rel,))
        store.conn.commit()
        result = {"indexed": indexed, "skipped_unchanged": skipped,
                  "removed_stale": len(stale), "failed": failed,
                  **store.stats()}
        log(f"Done: {indexed} indexed, {skipped} unchanged, "
            f"{len(stale)} removed, {failed} failed "
            f"({embedder.name}/{embedder.model} embeddings).")
        return result
    finally:
        store.close()


# --------------------------------------------------------------------------
# Retrieval (hybrid BM25 + vector, reciprocal-rank fusion)
# --------------------------------------------------------------------------

@dataclass
class Hit:
    chunk_id: int
    path: str
    ordinal: int
    text: str
    score: float


def _fts_query(question: str) -> str:
    terms = re.findall(r"[A-Za-z0-9_]+", question.lower())
    stop = {"the", "a", "an", "is", "are", "what", "which", "who", "when",
            "where", "why", "how", "does", "do", "did", "in", "on", "of",
            "to", "for", "and", "or", "it", "this", "that", "with", "from"}
    terms = [t for t in terms if t not in stop] or terms
    return " OR ".join(f'"{t}"' for t in terms)


def embedder_for_index(cfg: Config, store: Store):
    provider = store.get_meta("embed_provider") or "hash"
    model = store.get_meta("embed_model") or HashEmbedder.model
    if provider == "ollama":
        return OllamaEmbedder(cfg.ollama_url, model)
    return HashEmbedder()


def search(cfg: Config, question: str, top_k: Optional[int] = None) -> list[Hit]:
    top_k = top_k or cfg.top_k
    store = Store(cfg.db)
    try:
        if store.stats()["chunks"] == 0:
            return []
        embedder = embedder_for_index(cfg, store)
        query_vec = embedder.embed([question])[0]

        vector_ranked = []
        for row in store.conn.execute(
                "SELECT c.id, c.ordinal, c.text, c.embedding, d.path "
                "FROM chunks c JOIN documents d ON d.id = c.document_id"):
            score = cosine(query_vec, unpack_vector(row["embedding"]))
            vector_ranked.append((score, row))
        vector_ranked.sort(key=lambda item: item[0], reverse=True)

        keyword_ranked = []
        fts = _fts_query(question)
        if fts:
            try:
                keyword_ranked = store.conn.execute(
                    "SELECT c.id, c.ordinal, c.text, d.path, "
                    "bm25(chunks_fts) AS rank "
                    "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                    "JOIN documents d ON d.id = c.document_id "
                    "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 50",
                    (fts,)).fetchall()
            except sqlite3.OperationalError:
                keyword_ranked = []

        fused: dict[int, dict] = {}

        def add(row, rank: int, weight: float):
            entry = fused.setdefault(row["id"], {
                "path": row["path"], "ordinal": row["ordinal"],
                "text": row["text"], "score": 0.0})
            entry["score"] += weight / (60 + rank)  # RRF, k=60

        for rank, (_score, row) in enumerate(vector_ranked[:50]):
            add(row, rank, 1.0)
        for rank, row in enumerate(keyword_ranked):
            add(row, rank, 1.0)

        hits = [Hit(chunk_id=cid, path=e["path"], ordinal=e["ordinal"],
                    text=e["text"], score=e["score"])
                for cid, e in fused.items()]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
    finally:
        store.close()


# --------------------------------------------------------------------------
# Answering (Ollama / llama.cpp / extractive fallback)
# --------------------------------------------------------------------------

def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{i}] ({hit.path}, chunk {hit.ordinal})\n{hit.text}"
        for i, hit in enumerate(hits, 1))
    return (
        "Answer the question using only the passages below. "
        "Cite every factual claim with its passage number like [1]. "
        "If the passages do not contain the answer, say so plainly "
        "instead of guessing.\n\n"
        f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:")


def ask_ollama(cfg: Config, prompt: str) -> str:
    data = _post_json(f"{cfg.ollama_url.rstrip('/')}/api/generate", {
        "model": cfg.llm_model, "prompt": prompt, "stream": False,
        "think": False,
        "options": {"temperature": 0.1, "num_predict": 512},
    })
    return data["response"].strip()


def ask_llamacpp(cfg: Config, prompt: str) -> str:
    data = _post_json(f"{cfg.llamacpp_url.rstrip('/')}/v1/chat/completions", {
        "model": cfg.llm_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1, "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    return data["choices"][0]["message"]["content"].strip()


def extractive_answer(question: str, hits: list[Hit]) -> str:
    lines = ["No local LLM answer (backend off or unreachable), so here "
             "are the most relevant passages verbatim "
             "(no generated text):", ""]
    for i, hit in enumerate(hits, 1):
        lines.append(f"[{i}] {hit.path} (chunk {hit.ordinal}):")
        lines.append(hit.text)
        lines.append("")
    return "\n".join(lines).strip()


def ask(cfg: Config, question: str) -> dict:
    hits = search(cfg, question)
    if not hits:
        return {"answer": "No indexed passages matched. Run indexing first "
                          "and check the document folder.",
                "sources": [], "backend": "none"}
    prompt = build_prompt(question, hits)
    backends = []
    if cfg.llm_backend in ("auto", "ollama"):
        backends.append(("ollama", ask_ollama))
    if cfg.llm_backend in ("auto", "llamacpp"):
        backends.append(("llamacpp", ask_llamacpp))
    errors = []
    for name, fn in backends:
        try:
            answer = fn(cfg, prompt)
            return {"answer": answer, "backend": name,
                    "sources": [hit.__dict__ for hit in hits]}
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return {"answer": extractive_answer(question, hits),
            "backend": "extractive",
            "backend_errors": errors,
            "sources": [hit.__dict__ for hit in hits]}


def doctor(cfg: Config) -> dict:
    report = {
        "root": str(cfg.root), "root_exists": cfg.root.exists(),
        "db": str(cfg.db), "db_exists": cfg.db.exists(),
        "python": sys.version.split()[0],
    }
    if cfg.db.exists():
        store = Store(cfg.db)
        try:
            report["index"] = store.stats()
        finally:
            store.close()
    for name, url in (("ollama", cfg.ollama_url),
                      ("llamacpp", cfg.llamacpp_url)):
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                report[name] = f"reachable (HTTP {response.status})"
        except Exception as exc:
            report[name] = f"not reachable ({exc})"
    try:
        import pypdf  # noqa: F401
        report["pdf"] = "pypdf installed"
    except ImportError:
        report["pdf"] = "pypdf not installed (PDFs will be skipped with an error note)"
    return report


# --------------------------------------------------------------------------
# Local web UI (127.0.0.1 only)
# --------------------------------------------------------------------------

UI_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>DocRAG — local documents</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:2rem auto;
      max-width:860px;padding:0 1rem;line-height:1.5}
 textarea{width:100%;min-height:5rem;font-size:1rem}
 button{font-size:1rem;padding:.5rem 1.1rem;margin-right:.5rem;cursor:pointer}
 #answer{white-space:pre-wrap;background:#f4f4f4;border-radius:8px;
         padding:1rem;margin-top:1rem}
 .source{border-left:3px solid #888;padding-left:.8rem;margin:.8rem 0;
         white-space:pre-wrap;color:#333}
 .meta{color:#666;font-size:.9rem}
</style></head><body>
<h1>DocRAG</h1>
<p class="meta" id="stats">Loading index stats…</p>
<textarea id="q" placeholder="Ask a question about your documents…"></textarea>
<p><button id="ask">Ask</button>
   <button id="index">Re-index documents</button></p>
<div id="answer" hidden></div>
<div id="sources"></div>
<script>
const $=id=>document.getElementById(id);
async function refreshStats(){
  const r=await fetch('/api/stats'); const s=await r.json();
  $('stats').textContent =
    `${s.documents} documents, ${s.chunks} chunks, folder ${s.root||''} `+
    `(embeddings: ${s.embed_provider||'-'}/${s.embed_model||'-'})`;
}
$('ask').onclick=async()=>{
  const q=$('q').value.trim(); if(!q) return;
  $('answer').hidden=false; $('answer').textContent='Thinking…';
  $('sources').innerHTML='';
  const r=await fetch('/api/ask',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:q})});
  const data=await r.json();
  $('answer').textContent=data.answer+`\\n\\n[backend: ${data.backend}]`;
  $('sources').innerHTML=data.sources.map((s,i)=>
    `<div class="source"><strong>[${i+1}] ${s.path}</strong> `+
    `(chunk ${s.ordinal})\\n${s.text.replace(/</g,'&lt;')}</div>`).join('');
};
$('index').onclick=async()=>{
  $('answer').hidden=false; $('answer').textContent='Indexing…';
  const r=await fetch('/api/index',{method:'POST'});
  const data=await r.json();
  $('answer').textContent=JSON.stringify(data,null,2);
  refreshStats();
};
refreshStats();
</script></body></html>"""


def serve(cfg: Config, port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj).encode(),
                       "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, UI_HTML.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/stats":
                store = Store(cfg.db)
                try:
                    self._json(200, store.stats())
                finally:
                    store.close()
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                if self.path == "/api/ask":
                    length = int(self.headers.get("Content-Length", 0))
                    payload = json.loads(self.rfile.read(length) or b"{}")
                    question = str(payload.get("question", "")).strip()
                    if not question:
                        self._json(400, {"error": "question is required"})
                        return
                    self._json(200, ask(cfg, question))
                elif self.path == "/api/index":
                    self._json(200, index_documents(cfg, log=lambda m: None))
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:
                self._json(500, {"error": str(exc)})

        def log_message(self, fmt, *args):  # keep console quiet
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"DocRAG UI at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    print(f"Documents: {cfg.root}   Index: {cfg.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="docrag",
        description="Private local RAG over a document folder "
                    "(default C:\\doc on Windows).")
    parser.add_argument("--config", type=Path, help="JSON config file")
    parser.add_argument("--root", type=Path, help="document folder")
    parser.add_argument("--db", type=Path, help="SQLite index path")
    parser.add_argument("--ollama-url")
    parser.add_argument("--llamacpp-url")
    parser.add_argument("--embed-provider",
                        choices=["auto", "ollama", "hash"])
    parser.add_argument("--embed-model")
    parser.add_argument("--llm-backend",
                        choices=["auto", "ollama", "llamacpp", "none"])
    parser.add_argument("--llm-model")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index/re-index the folder")
    p_index.add_argument("--force", action="store_true",
                         help="rebuild the whole index")
    p_search = sub.add_parser("search", help="show retrieved passages")
    p_search.add_argument("question")
    p_search.add_argument("--top-k", type=int)
    p_ask = sub.add_parser("ask", help="answer with the local LLM")
    p_ask.add_argument("question")
    p_serve = sub.add_parser("serve", help="local web UI on 127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    sub.add_parser("doctor", help="check folder, index and local servers")
    sub.add_parser("stats", help="index statistics")

    args = parser.parse_args(argv)
    cfg = Config.load(args.config, {
        "root": args.root, "db": args.db,
        "ollama_url": args.ollama_url, "llamacpp_url": args.llamacpp_url,
        "embed_provider": args.embed_provider,
        "embed_model": args.embed_model,
        "llm_backend": args.llm_backend, "llm_model": args.llm_model,
    })

    if args.command == "index":
        print(f"Indexing {cfg.root} -> {cfg.db}")
        index_documents(cfg, force=args.force)
    elif args.command == "search":
        hits = search(cfg, args.question, top_k=args.top_k)
        if not hits:
            print("No matches. Has the folder been indexed?")
        for i, hit in enumerate(hits, 1):
            print(f"\n[{i}] {hit.path} (chunk {hit.ordinal}, "
                  f"score {hit.score:.4f})\n{hit.text}")
    elif args.command == "ask":
        result = ask(cfg, args.question)
        print(result["answer"])
        print(f"\n[backend: {result['backend']}]")
        for i, src in enumerate(result["sources"], 1):
            print(f"  [{i}] {src['path']} chunk {src['ordinal']}")
    elif args.command == "serve":
        serve(cfg, port=args.port)
    elif args.command == "doctor":
        print(json.dumps(doctor(cfg), indent=2))
    elif args.command == "stats":
        store = Store(cfg.db)
        try:
            print(json.dumps(store.stats(), indent=2))
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
