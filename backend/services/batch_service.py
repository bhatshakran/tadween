from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from ..config import settings

_LOCK = threading.RLock()


def _batches_dir() -> Path:
    d = settings.data_dir / "batches"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _batch_file(batch_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "", str(batch_id or ""))
    return _batches_dir() / f"{safe_id}.json"


def safe_fs_name(name: str, *, fallback: str = "lesson", max_len: int = 120) -> str:
    raw = str(name or "").strip()
    # Keep Arabic, Latin letters, digits, spaces, parentheses, dashes, underscores
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    if not cleaned:
        return fallback
    return cleaned[:max_len].strip(" ._-") or fallback


def clean_lesson_title(filename: str) -> str:
    stem = Path(str(filename or "lesson")).stem
    # Replace underscores and repeated dashes/dots with clean spaces
    cleaned = re.sub(r"[_\-]+", " ", stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or stem or "درس"


def pdf_filename_for_item(order_index: int, lesson_title: str, total_items: int) -> str:
    width = max(2, len(str(max(1, total_items))))
    safe_title = safe_fs_name(lesson_title, fallback=f"lesson-{order_index:0{width}d}")
    # Avoid doubling leading numbers if the title already starts with the same sequence prefix
    if re.match(r"^\d{1,3}\s*[-–—.]", safe_title):
        return f"{safe_title}.pdf"
    return f"{order_index:0{width}d} - {safe_title}.pdf"


def _write_batch(batch: dict[str, Any]) -> None:
    path = _batch_file(str(batch["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    batch["updated_at"] = time.time()
    tmp.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_batch_raw(batch_id: str) -> dict[str, Any] | None:
    path = _batch_file(batch_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def create_batch(
    *,
    name: str,
    pipeline: str = "cloud",
    source_language: str = "ar",
    output_language: str = "ar",
    notes_style: str = "detailed",
    auto_pdf: bool = True,
    cover_template: dict[str, Any] | None = None,
    total_files: int = 0,
) -> dict[str, Any]:
    with _LOCK:
        batch_id = uuid.uuid4().hex[:12]
        clean_name = str(name or "").strip() or "دفعة دروس"
        folder_slug = safe_fs_name(clean_name, fallback=f"batch-{batch_id}", max_len=80)
        export_dir = settings.data_dir / "exports" / f"{folder_slug}-{batch_id[:6]}"
        export_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        batch: dict[str, Any] = {
            "id": batch_id,
            "name": clean_name,
            "export_dir": str(export_dir),
            "pipeline": pipeline,
            "source_language": source_language,
            "output_language": output_language,
            "notes_style": notes_style,
            "auto_pdf": bool(auto_pdf),
            "paused": False,
            "cover_template": cover_template if isinstance(cover_template, dict) else {},
            "reference_files": [],
            "expected_total": max(0, int(total_files or 0)),
            "items": [],
            "created_at": now,
            "updated_at": now,
        }
        _write_batch(batch)
        return batch


def add_batch_reference_file(batch_id: str, filename: str, data: bytes) -> dict[str, Any] | None:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            return None
        refs_dir = _batches_dir() / f"{batch_id}-refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        safe_name = safe_fs_name(Path(filename).stem, fallback="ref") + Path(filename).suffix.lower()
        stored = refs_dir / f"{uuid.uuid4().hex[:8]}-{safe_name}"
        stored.write_bytes(data)
        entry = {"filename": Path(filename).name, "stored_path": str(stored), "size_bytes": len(data)}
        batch.setdefault("reference_files", []).append(entry)
        _write_batch(batch)
        return entry


def get_batch_reference_files(batch_id: str) -> list[dict[str, Any]]:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            return []
        out = []
        for entry in batch.get("reference_files") or []:
            if isinstance(entry, dict) and Path(str(entry.get("stored_path") or "")).exists():
                out.append(entry)
        return out


def add_batch_item(
    batch_id: str,
    *,
    order_index: int,
    original_filename: str,
    lesson_title: str,
    project_id: str,
) -> dict[str, Any] | None:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            return None
        items = batch.setdefault("items", [])
        total = max(int(batch.get("expected_total") or 0), len(items) + 1, order_index)
        pdf_name = pdf_filename_for_item(order_index, lesson_title, total)
        item = {
            "order_index": int(order_index),
            "original_filename": str(original_filename or ""),
            "lesson_title": str(lesson_title or clean_lesson_title(original_filename)),
            "project_id": str(project_id),
            "pdf_filename": pdf_name,
            "pdf_path": "",
            "pdf_error": "",
            "created_at": time.time(),
        }
        items.append(item)
        items.sort(key=lambda x: int(x.get("order_index") or 0))
        _write_batch(batch)
        return item


def set_batch_paused(batch_id: str, paused: bool) -> dict[str, Any] | None:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            return None
        batch["paused"] = bool(paused)
        _write_batch(batch)
        return batch


def is_batch_paused(batch_id: str) -> bool:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        return bool(batch and batch.get("paused", False))


def is_project_batch_paused(project_id: str) -> bool:
    found = find_batch_item(project_id)
    if not found:
        return False
    batch, _item = found
    return bool(batch.get("paused", False))


def find_batch_item(project_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    target = str(project_id or "").strip()
    if not target:
        return None
    with _LOCK:
        for path in sorted(_batches_dir().glob("*.json"), reverse=True):
            try:
                batch = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(batch, dict):
                continue
            for item in batch.get("items") or []:
                if isinstance(item, dict) and str(item.get("project_id") or "") == target:
                    return batch, item
    return None


def target_pdf_path_for_project(project_id: str, fallback_title: str = "") -> Path | None:
    found = find_batch_item(project_id)
    if not found:
        return None
    batch, item = found
    export_dir = Path(str(batch.get("export_dir") or settings.data_dir / "exports"))
    export_dir.mkdir(parents=True, exist_ok=True)
    pdf_name = str(item.get("pdf_filename") or "").strip()
    if not pdf_name:
        total = max(int(batch.get("expected_total") or 0), len(batch.get("items") or []))
        pdf_name = pdf_filename_for_item(
            int(item.get("order_index") or 1),
            str(item.get("lesson_title") or fallback_title or "lesson"),
            total,
        )
    return export_dir / pdf_name


def set_item_pdf(project_id: str, pdf_path: str, *, pdf_error: str = "") -> dict[str, Any] | None:
    target = str(project_id or "").strip()
    with _LOCK:
        for path in sorted(_batches_dir().glob("*.json"), reverse=True):
            try:
                batch = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(batch, dict):
                continue
            changed = False
            for item in batch.get("items") or []:
                if isinstance(item, dict) and str(item.get("project_id") or "") == target:
                    item["pdf_path"] = str(pdf_path or "")
                    item["pdf_error"] = str(pdf_error or "")
                    if pdf_path:
                        item["pdf_filename"] = Path(pdf_path).name
                    changed = True
                    break
            if changed:
                _write_batch(batch)
                return batch
    return None


def _hydrate_batch(batch: dict[str, Any], db_mod: Any) -> dict[str, Any]:
    hydrated = dict(batch)
    is_paused = bool(batch.get("paused", False))
    raw_items = batch.get("items") if isinstance(batch.get("items"), list) else []
    items_out: list[dict[str, Any]] = []
    completed = 0
    failed = 0
    running = 0
    queued = 0
    pdf_ready_count = 0
    progress_sum = 0.0
    total_cost_usd = 0.0

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        it = dict(item)
        pid = str(it.get("project_id") or "")
        proj = db_mod.get_project(pid) if (db_mod and pid) else None
        doc = db_mod.get_document(pid) if (db_mod and pid) else None

        pdf_p = Path(str(it.get("pdf_path") or "")) if it.get("pdf_path") else None
        pdf_exists = bool(pdf_p and pdf_p.exists() and pdf_p.stat().st_size > 0)
        it["pdf_ready"] = pdf_exists
        if pdf_exists:
            pdf_ready_count += 1

        if not proj:
            it["status"] = "missing"
            it["stage"] = ""
            it["message"] = ""
            it["progress"] = 0.0
            it["error"] = "Project was deleted"
            it["has_notes"] = False
            it["segment_count"] = 0
            items_out.append(it)
            continue

        jobs_list = proj.get("jobs") if isinstance(proj.get("jobs"), list) else []
        active_job = next((j for j in jobs_list if j.get("status") == "running"), None)
        queued_job = next((j for j in jobs_list if j.get("status") == "queued"), None)
        latest_job = jobs_list[0] if jobs_list else None
        has_notes = bool(doc and str(doc.get("html") or "").strip())
        seg_count = len(db_mod.get_segments(pid)) if db_mod else 0
        proj_cost = float((proj.get("usage") or {}).get("estimated_cost_usd") or 0.0)
        total_cost_usd += proj_cost

        if active_job:
            status = "running"
            stage = str(active_job.get("stage") or "")
            message = str(active_job.get("message") or "")
            prog = float(active_job.get("progress") or 0.05)
            error = ""
            running += 1
        elif queued_job:
            status = "paused" if is_paused else "queued"
            stage = "متوقف مؤقتًا" if is_paused else str(queued_job.get("stage") or "في قائمة الانتظار")
            message = str(queued_job.get("message") or "")
            prog = float(queued_job.get("progress") or 0.0)
            error = ""
            queued += 1
        elif latest_job and latest_job.get("status") == "failed":
            status = "failed"
            stage = str(latest_job.get("stage") or "فشلت المعالجة")
            message = str(latest_job.get("message") or "")
            prog = 1.0 if has_notes else 0.0
            error = str(latest_job.get("error") or "Processing failed")
            failed += 1
        elif has_notes:
            status = "ready"
            stage = "جاهز"
            message = ""
            prog = 1.0
            error = str(it.get("pdf_error") or "")
            completed += 1
        else:
            status = "queued"
            stage = "بانتظار الرفع"
            message = ""
            prog = 0.0
            error = ""
            queued += 1

        progress_sum += max(0.0, min(1.0, prog))
        it["status"] = status
        it["stage"] = stage
        it["message"] = message
        it["progress"] = round(prog, 4)
        it["error"] = error
        it["has_notes"] = has_notes
        it["segment_count"] = seg_count
        it["estimated_cost_usd"] = round(proj_cost, 4)
        items_out.append(it)

    total_items = max(int(batch.get("expected_total") or 0), len(items_out))
    hydrated["items"] = items_out
    hydrated["total_count"] = total_items
    hydrated["uploaded_count"] = len(items_out)
    hydrated["completed_count"] = completed
    hydrated["failed_count"] = failed
    hydrated["running_count"] = running
    hydrated["queued_count"] = queued
    hydrated["pdf_count"] = pdf_ready_count
    hydrated["estimated_cost_usd"] = round(total_cost_usd, 4)
    hydrated["paused"] = is_paused
    hydrated["pausing"] = bool(is_paused and running > 0)
    hydrated["overall_progress"] = round(progress_sum / max(1, total_items), 4)
    has_pending = running > 0 or queued > 0 or len(items_out) < total_items
    if is_paused and has_pending:
        hydrated["status"] = "paused"
    elif has_pending:
        hydrated["status"] = "running"
    elif failed > 0 and completed == 0:
        hydrated["status"] = "failed"
    elif failed > 0:
        hydrated["status"] = "partial"
    elif completed > 0:
        hydrated["status"] = "ready"
    else:
        hydrated["status"] = "draft"
    return hydrated


def get_batch(batch_id: str, *, db_mod: Any = None) -> dict[str, Any] | None:
    with _LOCK:
        batch = _read_batch_raw(batch_id)
    if not batch:
        return None
    return _hydrate_batch(batch, db_mod) if db_mod else batch


def list_batches(*, db_mod: Any = None) -> list[dict[str, Any]]:
    with _LOCK:
        raw_list: list[dict[str, Any]] = []
        for path in _batches_dir().glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("id"):
                    raw_list.append(data)
            except Exception:
                continue
    raw_list.sort(key=lambda b: float(b.get("created_at") or 0.0), reverse=True)
    return [_hydrate_batch(b, db_mod) if db_mod else b for b in raw_list]


def remove_project_from_batches(project_id: str) -> bool:
    """Remove a deleted project from any batch manifest and delete its exported PDF."""
    target = str(project_id or "").strip()
    if not target:
        return False
    removed_any = False
    with _LOCK:
        for path in list(_batches_dir().glob("*.json")):
            try:
                batch = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(batch, dict):
                continue
            items = batch.get("items")
            if not isinstance(items, list):
                continue
            kept = []
            removed_here = False
            for item in items:
                if isinstance(item, dict) and str(item.get("project_id") or "") == target:
                    removed_here = True
                    pdf_str = str(item.get("pdf_path") or "").strip()
                    if pdf_str:
                        try:
                            Path(pdf_str).unlink(missing_ok=True)
                        except OSError:
                            pass
                else:
                    kept.append(item)
            if removed_here:
                removed_any = True
                batch["items"] = kept
                batch["expected_total"] = len(kept)
                _write_batch(batch)
    return removed_any


def delete_batch(batch_id: str, *, remove_exports: bool = False) -> dict[str, Any] | None:
    with _LOCK:
        path = _batch_file(batch_id)
        batch = _read_batch_raw(batch_id)
        refs_dir = _batches_dir() / f"{re.sub(r'[^A-Za-z0-9_-]+', '', str(batch_id or ''))}-refs"
        if refs_dir.exists():
            shutil.rmtree(refs_dir, ignore_errors=True)
        if not path.exists():
            return None
        if remove_exports and isinstance(batch, dict):
            export_str = str(batch.get("export_dir") or "").strip()
            if export_str:
                try:
                    exp_path = Path(export_str).resolve()
                    exports_root = (settings.data_dir / "exports").resolve()
                    if exp_path != exports_root and exports_root in exp_path.parents and exp_path.exists():
                        shutil.rmtree(exp_path, ignore_errors=True)
                except OSError:
                    pass
        path.unlink(missing_ok=True)
        return batch or {"id": batch_id, "items": []}


def build_batch_zip(batch_id: str) -> tuple[Path, str]:
    batch = get_batch(batch_id)
    if not batch:
        raise FileNotFoundError("Batch not found.")
    pdfs: list[tuple[Path, str]] = []
    for item in batch.get("items") or []:
        if not isinstance(item, dict):
            continue
        p = Path(str(item.get("pdf_path") or "")) if item.get("pdf_path") else None
        if p and p.exists() and p.stat().st_size > 0:
            pdfs.append((p, str(item.get("pdf_filename") or p.name)))
    if not pdfs:
        raise ValueError("No generated PDFs are ready in this batch yet.")

    export_dir = Path(str(batch.get("export_dir") or settings.data_dir / "exports"))
    export_dir.mkdir(parents=True, exist_ok=True)
    zip_download_name = f"{safe_fs_name(str(batch.get('name') or 'tadween-batch'), fallback='tadween-batch')}-PDFs.zip"
    zip_path = export_dir / f"archive-{batch_id}.zip"
    tmp_zip = export_dir / f"archive-{batch_id}.zip.tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        used_names: set[str] = set()
        for src_pdf, arc_name in pdfs:
            final_arc = arc_name
            counter = 2
            while final_arc in used_names:
                stem = Path(arc_name).stem
                final_arc = f"{stem} ({counter}).pdf"
                counter += 1
            used_names.add(final_arc)
            zf.write(src_pdf, arcname=final_arc)
    os.replace(tmp_zip, zip_path)
    return zip_path, zip_download_name


def build_batch_book_pdf(batch_id: str, *, db_mod: Any, notes_mod: Any, pdf_mod: Any) -> tuple[Path, str]:
    batch = get_batch(batch_id, db_mod=db_mod)
    if not batch:
        raise FileNotFoundError("Batch not found.")

    items = sorted(batch.get("items") or [], key=lambda x: int(x.get("order_index") or 0))
    chapters: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("project_id") or "")
        if not pid:
            continue
        doc = db_mod.get_document(pid)
        raw_html = str((doc or {}).get("html") or "").strip()
        if not raw_html:
            continue
        cleaned_body = notes_mod.strip_cover_page_html(raw_html)
        chapters.append(
            {
                "order_index": int(item.get("order_index") or (len(chapters) + 1)),
                "lesson_title": str(item.get("lesson_title") or (doc or {}).get("title") or "درس"),
                "body_html": cleaned_body,
            }
        )

    if not chapters:
        raise ValueError("No completed lessons with notes are ready in this batch yet.")

    out_lang = str(batch.get("output_language") or "ar")
    src_lang = str(batch.get("source_language") or "ar")
    profile = notes_mod.output_profile(out_lang, src_lang)
    series_name = str(batch.get("name") or "سلسلة الدروس").strip()
    cover_tpl = dict(batch.get("cover_template") or {})
    series_cover = notes_mod.normalize_cover_meta(
        {
            "enabled": bool(cover_tpl.get("enabled", True)),
            "topic": series_name,
            "book_lesson": str(cover_tpl.get("book_lesson") or series_name).strip(),
            "teacher": str(cover_tpl.get("teacher") or "").strip(),
            "compiled_by": str(cover_tpl.get("compiled_by") or "").strip(),
            "dua": str(cover_tpl.get("dua") or "").strip(),
        },
        fallback_topic=series_name,
        output_language=out_lang,
        source_language=src_lang,
    )
    cover_html = notes_mod.render_cover_html(
        series_cover,
        doc_lang=profile["lang"],
        doc_dir=profile["dir"],
        fallback_topic=series_name,
    )

    export_dir = Path(str(batch.get("export_dir") or settings.data_dir / "exports"))
    export_dir.mkdir(parents=True, exist_ok=True)
    safe_series = safe_fs_name(series_name, fallback="tadween-series")
    download_name = f"{safe_series} - الكتاب المجمع.pdf" if profile["lang"] != "en" else f"{safe_series} - Combined Book.pdf"
    out_pdf = export_dir / f"book-{batch_id}.pdf"

    pdf_mod.render_combined_book_pdf(
        series_title=series_name,
        cover_html=cover_html,
        chapters=chapters,
        output_path=out_pdf,
        output_language=out_lang,
        source_language=src_lang,
    )
    return out_pdf, download_name


def mp3_filename_for_item(order_index: int, lesson_title: str, total_items: int) -> str:
    width = max(2, len(str(max(1, total_items))))
    safe_title = safe_fs_name(lesson_title, fallback=f"lesson-{order_index:0{width}d}")
    if re.match(r"^\d{1,3}\s*[-–—.]", safe_title):
        return f"{safe_title}.mp3"
    return f"{order_index:0{width}d} - {safe_title}.mp3"


def build_batch_audio_zip(
    batch_id: str,
    *,
    db_mod: Any,
    tts_mod: Any,
    voice: str = "",
) -> tuple[Path, str]:
    batch = get_batch(batch_id, db_mod=db_mod)
    if not batch:
        raise FileNotFoundError("Batch not found.")

    items = sorted(batch.get("items") or [], key=lambda x: int(x.get("order_index") or 0))
    total_items = max(int(batch.get("expected_total") or 0), len(items))
    out_lang = str(batch.get("output_language") or "ar")

    mp3_entries: list[tuple[Path, str]] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        pid = str(item.get("project_id") or "")
        if not pid:
            continue
        doc = db_mod.get_document(pid)
        raw_html = str((doc or {}).get("html") or "").strip()
        if not raw_html:
            continue
        order_idx = int(item.get("order_index") or idx)
        lesson_title = str(item.get("lesson_title") or (doc or {}).get("title") or f"درس {order_idx}")
        mp3_path = tts_mod.synthesize_document_to_mp3(
            raw_html,
            title=lesson_title,
            output_language=out_lang,
            voice=voice,
        )
        arc_name = mp3_filename_for_item(order_idx, lesson_title, total_items)
        mp3_entries.append((mp3_path, arc_name))

    if not mp3_entries:
        raise ValueError("No completed lessons with notes are ready in this batch yet.")

    export_dir = Path(str(batch.get("export_dir") or settings.data_dir / "exports"))
    export_dir.mkdir(parents=True, exist_ok=True)
    safe_series = safe_fs_name(str(batch.get("name") or "tadween-series"), fallback="tadween-series")
    zip_download_name = f"{safe_series}-Audio.zip"
    zip_path = export_dir / f"audio-{batch_id}.zip"
    tmp_zip = export_dir / f"audio-{batch_id}.zip.tmp"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        used_names: set[str] = set()
        for src_mp3, arc_name in mp3_entries:
            final_arc = arc_name
            counter = 2
            while final_arc in used_names:
                stem = Path(arc_name).stem
                final_arc = f"{stem} ({counter}).mp3"
                counter += 1
            used_names.add(final_arc)
            zf.write(src_mp3, arcname=final_arc)
    os.replace(tmp_zip, zip_path)
    return zip_path, zip_download_name


def _renumber_batch_items(batch: dict[str, Any]) -> None:
    items = batch.get("items")
    if not isinstance(items, list):
        batch["items"] = []
        batch["expected_total"] = 0
        return
    total = len(items)
    batch["expected_total"] = total
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        item["order_index"] = idx
        title = str(item.get("lesson_title") or clean_lesson_title(str(item.get("original_filename") or "")) or f"درس {idx}")
        new_pdf_name = pdf_filename_for_item(idx, title, total)
        old_pdf_str = str(item.get("pdf_path") or "").strip()
        if old_pdf_str:
            old_p = Path(old_pdf_str)
            if old_p.exists() and old_p.name != new_pdf_name:
                target_p = old_p.parent / new_pdf_name
                if not target_p.exists():
                    try:
                        os.replace(old_p, target_p)
                        item["pdf_path"] = str(target_p)
                        item["pdf_filename"] = target_p.name
                        continue
                    except OSError:
                        pass
            item["pdf_filename"] = old_p.name if old_p.exists() else new_pdf_name
        else:
            item["pdf_filename"] = new_pdf_name


def _detach_from_other_batches_locked(project_id: str, *, except_batch_id: str = "") -> None:
    target = str(project_id or "").strip()
    if not target:
        return
    for path in list(_batches_dir().glob("*.json")):
        try:
            other = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(other, dict) or str(other.get("id") or "") == except_batch_id:
            continue
        items = other.get("items")
        if not isinstance(items, list):
            continue
        kept = [it for it in items if not (isinstance(it, dict) and str(it.get("project_id") or "") == target)]
        if len(kept) != len(items):
            other["items"] = kept
            _renumber_batch_items(other)
            _write_batch(other)


def attach_projects_to_batch(
    batch_id: str,
    project_ids: list[str],
    *,
    db_mod: Any,
) -> dict[str, Any]:
    """Attach one or more existing projects into a folder/batch without re-uploading or duplicating them."""
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            raise FileNotFoundError("Folder not found.")

        items = batch.setdefault("items", [])
        existing_pids = {str(it.get("project_id") or "") for it in items if isinstance(it, dict)}
        added = 0

        for raw_pid in project_ids:
            pid = str(raw_pid or "").strip()
            if not pid or pid in existing_pids:
                continue
            proj = db_mod.get_project(pid)
            if not proj:
                continue
            _detach_from_other_batches_locked(pid, except_batch_id=batch_id)
            sources = proj.get("sources") if isinstance(proj.get("sources"), list) else []
            orig_name = str(sources[0].get("original_name") or "") if sources and isinstance(sources[0], dict) else ""
            lesson_title = str(proj.get("title") or "").strip() or clean_lesson_title(orig_name) or f"درس {len(items) + 1}"
            items.append({
                "order_index": len(items) + 1,
                "original_filename": orig_name or lesson_title,
                "lesson_title": lesson_title,
                "project_id": pid,
                "pdf_filename": "",
                "pdf_path": "",
                "pdf_error": "",
                "created_at": time.time(),
            })
            existing_pids.add(pid)
            added += 1

        if added > 0:
            _renumber_batch_items(batch)
            _write_batch(batch)

    hydrated = _hydrate_batch(batch, db_mod) if db_mod else batch
    return {**hydrated, "added_count": added}


def detach_project_from_batch(
    batch_id: str,
    project_id: str,
    *,
    db_mod: Any = None,
) -> dict[str, Any]:
    """Remove a project from a folder/batch back to the standalone library without deleting the project."""
    target = str(project_id or "").strip()
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            raise FileNotFoundError("Folder not found.")
        items = batch.get("items") if isinstance(batch.get("items"), list) else []
        kept = [it for it in items if not (isinstance(it, dict) and str(it.get("project_id") or "") == target)]
        if len(kept) == len(items):
            raise FileNotFoundError("Project is not inside this folder.")
        batch["items"] = kept
        _renumber_batch_items(batch)
        _write_batch(batch)
    return _hydrate_batch(batch, db_mod) if db_mod else batch


def reorder_batch_items(
    batch_id: str,
    project_ids: list[str],
    *,
    db_mod: Any = None,
) -> dict[str, Any]:
    """Reorder lectures inside a folder/batch and update their sequence numbers."""
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            raise FileNotFoundError("Folder not found.")
        items = [it for it in (batch.get("items") or []) if isinstance(it, dict)]
        by_pid = {str(it.get("project_id") or ""): it for it in items}
        reordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_pid in project_ids:
            pid = str(raw_pid or "").strip()
            if pid in by_pid and pid not in seen:
                reordered.append(by_pid[pid])
                seen.add(pid)
        for it in items:
            pid = str(it.get("project_id") or "")
            if pid not in seen:
                reordered.append(it)
                seen.add(pid)
        batch["items"] = reordered
        _renumber_batch_items(batch)
        _write_batch(batch)
    return _hydrate_batch(batch, db_mod) if db_mod else batch


def rename_batch(
    batch_id: str,
    name: str,
    *,
    db_mod: Any = None,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Folder name cannot be empty.")
    with _LOCK:
        batch = _read_batch_raw(batch_id)
        if not batch:
            raise FileNotFoundError("Folder not found.")
        batch["name"] = clean_name
        _write_batch(batch)
    return _hydrate_batch(batch, db_mod) if db_mod else batch
