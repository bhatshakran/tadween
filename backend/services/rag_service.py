from __future__ import annotations

import json
import math
import re
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from ..config import settings
from . import quran_verifier

_STOPWORDS = {
    "في", "من", "الي", "علي", "عن", "ان", "ما", "لا", "هو", "هي", "هم", "الذي", "التي", "الذين",
    "هذا", "هذه", "ذلك", "تلك", "كان", "كانت", "قال", "قالوا", "ثم", "او", "بل", "قد", "لم", "لن",
    "به", "بها", "له", "لها", "لهم", "فيه", "فيها", "منه", "منها", "عليه", "عليهم", "كل", "اذا",
    "بين", "عند", "بعد", "قبل", "حتي", "مع", "اي", "انما", "ليس", "فان", "وان", "ولا", "وما",
    "الله", "تعالي", "عز", "وجل", "صلي", "وسلم", "رحمه", "رضي", "عنه", "قاله", "يعني", "طيب",
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
}

_PREFIX_RE = re.compile(r"^(?:و|ف|ب|ل|ك)?(?:ال)?")


def _refs_dir(project_id: str) -> Path:
    return settings.data_dir / "uploads" / project_id / "references"


def _index_path(project_id: str) -> Path:
    return settings.data_dir / "cache" / "rag" / f"{project_id}.json"


def _manifest_path(project_id: str) -> Path:
    return _refs_dir(project_id) / "manifest.json"


def _tokenize(text: str) -> list[str]:
    """Arabic + English normalized stem tokenizer for fast offline BM25 retrieval."""
    norm_ar = quran_verifier.normalize_arabic(text)
    en_tokens = re.findall(r"[a-z0-9]{3,}", str(text or "").lower())
    tokens: list[str] = []
    for raw in norm_ar.split():
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        tokens.append(raw)
        # Light Arabic prefix stem (strip و/ف/ب/ل/ك and ال) so بالطاغوت -> طاغوت
        stem = _PREFIX_RE.sub("", raw, count=1)
        if len(stem) >= 3 and stem != raw and stem not in _STOPWORDS:
            tokens.append(stem)
    for w in en_tokens:
        if w not in _STOPWORDS:
            tokens.append(w)
    return tokens


def _extract_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract per-page text from a PDF using pypdf, PyMuPDF (fitz), or pdfplumber."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        txt = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, txt)] if txt else []

    pages: list[tuple[int, str]] = []
    last_err: Exception | None = None

    # 1. Try PyMuPDF (fitz) — fastest & strongest Arabic extraction if installed
    try:
        import fitz  # type: ignore

        with fitz.open(str(file_path)) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = str(page.get_text("text") or "").strip()
                if txt:
                    pages.append((idx, txt))
        return pages
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    # 2. Try pypdf (pure Python, zero native deps)
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(file_path))
        for idx, page in enumerate(reader.pages, start=1):
            txt = str(page.extract_text() or "").strip()
            if txt:
                pages.append((idx, txt))
        return pages
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    # 3. Try pdfplumber
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                txt = str(page.extract_text() or "").strip()
                if txt:
                    pages.append((idx, txt))
        return pages
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    if last_err:
        raise RuntimeError(f"Could not extract text from PDF: {last_err}") from last_err
    raise RuntimeError(
        "PDF text extraction library is not installed. Run: .venv/bin/pip install pypdf"
    )


def _chunk_pages(
    pages: list[tuple[int, str]],
    *,
    ref_id: str,
    filename: str,
    chunk_chars: int = 750,
    overlap_chars: int = 120,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for page_num, raw_text in pages:
        cleaned = re.sub(r"[ \t]+", " ", raw_text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if len(cleaned) < 25:
            continue
        start = 0
        total_len = len(cleaned)
        while start < total_len:
            end = min(total_len, start + chunk_chars)
            # Snap to nearest whitespace/newline so we don't slice mid-word
            if end < total_len:
                snap = cleaned.rfind("\n", start + chunk_chars // 2, end)
                if snap < 0:
                    snap = cleaned.rfind(" ", start + chunk_chars // 2, end)
                if snap > start:
                    end = snap
            snippet = cleaned[start:end].strip()
            if len(snippet) >= 25:
                toks = _tokenize(snippet)
                if toks:
                    chunks.append(
                        {
                            "ref_id": ref_id,
                            "filename": filename,
                            "page": page_num,
                            "text": snippet,
                            "len": len(toks),
                            "tf": dict(Counter(toks)),
                        }
                    )
            if end >= total_len:
                break
            start = max(end - overlap_chars, start + 1)
    return chunks


def _load_manifest(project_id: str) -> list[dict[str, Any]]:
    p = _manifest_path(project_id)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_manifest(project_id: str, refs: list[dict[str, Any]]) -> None:
    p = _manifest_path(project_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")


def _rebuild_index(project_id: str, refs: list[dict[str, Any]]) -> dict[str, Any]:
    all_chunks: list[dict[str, Any]] = []
    for ref in refs:
        fpath = Path(str(ref.get("stored_path") or ""))
        if not fpath.exists():
            continue
        try:
            pages = _extract_pdf_pages(fpath)
            ref["page_count"] = len(pages)
            ref_chunks = _chunk_pages(pages, ref_id=ref["id"], filename=ref["filename"])
            ref["chunk_count"] = len(ref_chunks)
            all_chunks.extend(ref_chunks)
        except Exception as exc:
            print(f"[Tadween RAG] Failed indexing {fpath.name}: {exc}", flush=True)
            ref["chunk_count"] = 0

    df: dict[str, int] = {}
    for ch in all_chunks:
        for tok in ch["tf"]:
            df[tok] = df.get(tok, 0) + 1

    avg_len = (sum(ch["len"] for ch in all_chunks) / len(all_chunks)) if all_chunks else 1.0
    index_data = {
        "project_id": project_id,
        "doc_count": len(all_chunks),
        "avg_len": avg_len,
        "df": df,
        "chunks": all_chunks,
    }
    idx_p = _index_path(project_id)
    idx_p.parent.mkdir(parents=True, exist_ok=True)
    idx_p.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
    _save_manifest(project_id, refs)
    return index_data


def list_references(project_id: str) -> list[dict[str, Any]]:
    refs = _load_manifest(project_id)
    return [
        {
            "id": r["id"],
            "filename": r["filename"],
            "size_bytes": int(r.get("size_bytes", 0) or 0),
            "page_count": int(r.get("page_count", 0) or 0),
            "chunk_count": int(r.get("chunk_count", 0) or 0),
            "created_at": r.get("created_at", ""),
        }
        for r in refs
    ]


def add_reference(project_id: str, filename: str, raw_bytes: bytes) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise ValueError("Supported reference formats: PDF, TXT, MD.")

    ref_id = uuid.uuid4().hex
    safe_name = re.sub(r"[^A-Za-z0-9._()\-\u0600-\u06ff ]+", "_", Path(filename).name.strip())[:200] or f"ref{suffix}"
    dest_dir = _refs_dir(project_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{ref_id}-{safe_name}"
    dest.write_bytes(raw_bytes)

    # Validate text extraction immediately before saving to manifest
    try:
        pages = _extract_pdf_pages(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    if not pages:
        dest.unlink(missing_ok=True)
        raise ValueError(
            "No selectable text was found in this PDF (it may be a scanned image PDF). "
            "Upload a text-based PDF or TXT/MD reference file."
        )

    refs = _load_manifest(project_id)
    entry = {
        "id": ref_id,
        "filename": Path(filename).name.strip() or safe_name,
        "stored_path": str(dest),
        "size_bytes": len(raw_bytes),
        "page_count": len(pages),
        "chunk_count": 0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    refs.append(entry)
    _rebuild_index(project_id, refs)
    print(
        f"[Tadween RAG] Indexed reference '{entry['filename']}' for project {project_id}: "
        f"{entry['page_count']} pages, {entry['chunk_count']} chunks",
        flush=True,
    )
    return {
        "id": entry["id"],
        "filename": entry["filename"],
        "size_bytes": entry["size_bytes"],
        "page_count": entry["page_count"],
        "chunk_count": entry["chunk_count"],
        "created_at": entry["created_at"],
    }


def delete_reference(project_id: str, ref_id: str) -> bool:
    refs = _load_manifest(project_id)
    kept: list[dict[str, Any]] = []
    removed = False
    for r in refs:
        if r.get("id") == ref_id:
            removed = True
            Path(str(r.get("stored_path") or "")).unlink(missing_ok=True)
        else:
            kept.append(r)
    if not removed:
        return False
    if kept:
        _rebuild_index(project_id, kept)
    else:
        _save_manifest(project_id, [])
        _index_path(project_id).unlink(missing_ok=True)
    return True


def delete_project_references(project_id: str) -> None:
    shutil.rmtree(_refs_dir(project_id), ignore_errors=True)
    _index_path(project_id).unlink(missing_ok=True)


def retrieve_context(
    project_id: str,
    query_text: str,
    *,
    top_k: int = 3,
    max_chars: int = 1600,
) -> str:
    """Retrieve the top matching reference PDF excerpts for a transcript chunk using offline BM25."""
    idx_p = _index_path(project_id)
    if not idx_p.exists():
        return ""
    try:
        index_data = json.loads(idx_p.read_text(encoding="utf-8"))
    except Exception:
        return ""

    chunks = index_data.get("chunks") or []
    n_docs = int(index_data.get("doc_count") or len(chunks))
    if not chunks or n_docs == 0:
        return ""

    q_tokens = _tokenize(query_text)
    if not q_tokens:
        return ""

    q_counts = Counter(q_tokens)
    df: dict[str, int] = index_data.get("df") or {}
    avg_len = max(1.0, float(index_data.get("avg_len") or 1.0))
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, dict[str, Any]]] = []
    for ch in chunks:
        tf_map = ch.get("tf") or {}
        doc_len = max(1, int(ch.get("len") or 1))
        score = 0.0
        matched_unique = 0
        for tok, q_weight in q_counts.items():
            tf = int(tf_map.get(tok, 0))
            if tf <= 0:
                continue
            matched_unique += 1
            doc_freq = int(df.get(tok, 1))
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            # Cap query-term weight so repeated words don't drown out rare scholarly terms
            w = min(2.5, 1.0 + math.log1p(q_weight))
            score += w * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / avg_len)))
        if matched_unique >= 2 and score > 1.5:
            scored.append((score, ch))

    if not scored:
        return ""

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected_parts: list[str] = []
    used_chars = 0
    for score, ch in scored[:top_k]:
        header = f"[{ch['filename']} · ص {ch['page']}]"
        snippet = str(ch["text"]).strip()
        block = f"{header}\n{snippet}"
        if used_chars + len(block) > max_chars:
            remaining = max_chars - used_chars - len(header) - 4
            if remaining < 180:
                break
            block = f"{header}\n{snippet[:remaining].rstrip()}…"
        selected_parts.append(block)
        used_chars += len(block) + 2

    if selected_parts:
        print(
            f"[Tadween RAG] Retrieved {len(selected_parts)} excerpt(s) ({used_chars} chars) for project {project_id}",
            flush=True,
        )
    return "\n\n".join(selected_parts)
