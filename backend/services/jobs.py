from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from ..config import settings
from .. import db
from . import llm_service, local_service, media, notes, openai_service

_JOB_QUEUE: queue.Queue[str] = queue.Queue()
_WORKER: threading.Thread | None = None
_STOP = threading.Event()


def enqueue(job_id: str) -> None:
    _JOB_QUEUE.put(job_id)


def start_worker() -> None:
    global _WORKER
    if _WORKER and _WORKER.is_alive():
        return
    _STOP.clear()
    _WORKER = threading.Thread(target=_worker_loop, name="tadween-worker", daemon=True)
    _WORKER.start()
    for job_id in db.recover_interrupted_jobs():
        enqueue(job_id)


def stop_worker() -> None:
    _STOP.set()


def _progress(job_id: str, progress: float, stage: str, message: str = "") -> None:
    db.update_job(job_id, progress=max(0.0, min(1.0, progress)), stage=stage, message=message)


def _worker_loop() -> None:
    while not _STOP.is_set():
        try:
            job_id = _JOB_QUEUE.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            _run(job_id)
        except Exception as exc:  # pragma: no cover - exercised through integration tests
            tb = traceback.format_exc(limit=4)
            print(f"[Tadween Job FAILED] id={job_id}: {exc}\n{tb}", flush=True)
            db.update_job(
                job_id,
                status="failed",
                stage="فشلت المعالجة",
                error=str(exc),
                message=tb,
                progress=1.0,
            )
        finally:
            _JOB_QUEUE.task_done()


def _run(job_id: str) -> None:
    job = db.get_job(job_id)
    if not job or job["status"] not in {"queued", "running"}:
        return
    db.update_job(job_id, status="running", stage="بدء المعالجة", progress=0.01, error="")
    kind = str(job["kind"])
    if kind == "process_source":
        _process_source(job)
    elif kind == "proofread_transcript":
        _proofread_transcript(job)
    elif kind == "generate_notes":
        _generate_notes(job)
    else:
        raise RuntimeError(f"نوع المهمة غير مدعوم: {kind}")
    db.update_job(job_id, status="completed", progress=1.0, stage="اكتملت المعالجة", message="جاهز")


def _process_source(job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    project_id = str(job["project_id"])
    pipeline = str(job["pipeline"])
    source = db.get_source(str(job["source_id"]))
    project = db.get_project(project_id)
    if not source or not project:
        raise RuntimeError("لم يعد مصدر المشروع موجودًا.")
    source_path = Path(source["stored_path"])
    if not source_path.exists():
        raise RuntimeError("ملف المصدر المرفوع غير موجود.")

    if source["kind"] in {"audio", "video"}:
        _process_media(job_id, project, source, pipeline)
    elif source["kind"] == "image":
        _process_image(job_id, project, source, pipeline)
    else:
        raise RuntimeError(f"نوع المصدر غير مدعوم: {source['kind']}")

    notes_job = db.create_job(project_id, None, "generate_notes", pipeline, {"trigger": "source_processed"})
    enqueue(str(notes_job["id"]))


def _source_signature(source_path: Path, pipeline: str) -> dict[str, Any]:
    stat = source_path.stat()
    return {
        "stored_path": str(source_path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "pipeline": pipeline,
        "segment_seconds": int(settings.segment_seconds),
    }


def _load_media_checkpoint(
    work_dir: Path,
    source_id: str,
    signature: dict[str, Any],
) -> tuple[list[Path], float, int, list[dict[str, Any]], str] | None:
    """Restore existing audio chunks & completed-chunk segments if a previous run was interrupted."""
    cp_path = work_dir / "checkpoint.json"
    if not cp_path.exists():
        return None
    try:
        payload = json.loads(cp_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("source_id") != source_id:
            return None
        if payload.get("signature") != signature:
            return None
        chunk_names = payload.get("chunks")
        if not isinstance(chunk_names, list) or not chunk_names:
            return None
        chunks = [work_dir / str(name) for name in chunk_names]
        if not all(c.exists() and c.stat().st_size > 0 for c in chunks):
            return None
        completed = int(payload.get("completed_chunks", 0) or 0)
        if completed < 0 or completed > len(chunks):
            return None
        segments = payload.get("segments")
        if not isinstance(segments, list):
            return None
        duration = float(payload.get("duration", 0.0) or 0.0)
        previous_context = str(payload.get("previous_context") or "")
        return chunks, duration, completed, segments, previous_context
    except Exception as exc:
        print(f"[Tadween Checkpoint] Ignoring unreadable checkpoint at {cp_path}: {exc}", flush=True)
        return None


def _save_media_checkpoint(
    work_dir: Path,
    *,
    source_id: str,
    signature: dict[str, Any],
    chunks: list[Path],
    duration: float,
    completed_chunks: int,
    segments: list[dict[str, Any]],
    previous_context: str,
) -> None:
    """Atomically persist completed chunk progress so interrupted long videos resume cleanly."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cp_path = work_dir / "checkpoint.json"
    tmp_path = work_dir / "checkpoint.json.tmp"
    payload = {
        "source_id": source_id,
        "signature": signature,
        "chunks": [c.name for c in chunks],
        "duration": float(duration),
        "completed_chunks": int(completed_chunks),
        "segments": segments,
        "previous_context": previous_context[-1500:],
        "updated_at": time.time(),
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, cp_path)


def _process_media(job_id: str, project: dict[str, Any], source: dict[str, Any], pipeline: str) -> None:
    project_id = str(project["id"])
    source_id = str(source["id"])
    source_path = Path(source["stored_path"])
    work_dir = settings.data_dir / "chunks" / source_id
    use_local_asr = pipeline == "local" or llm_service.use_local_asr_for_cloud()
    asr_tag = "local-asr" if use_local_asr else "openai-asr"
    signature = _source_signature(source_path, f"{pipeline}:{asr_tag}")

    resumed = _load_media_checkpoint(work_dir, source_id, signature)
    if resumed is not None:
        chunks, duration, completed_chunks, segments, previous_context = resumed
        print(
            f"[Tadween] Resuming {source['original_name']} from chunk {completed_chunks + 1}/{len(chunks)} "
            f"({len(segments)} segments restored from checkpoint)",
            flush=True,
        )
        if segments:
            db.replace_segments(source_id, project_id, pipeline, segments)
    else:
        shutil.rmtree(work_dir, ignore_errors=True)
        chunks, duration = media.create_audio_chunks(
            source_path,
            work_dir,
            lambda p, s, m: _progress(job_id, p, s, m),
        )
        completed_chunks = 0
        segments = []
        previous_context = ""
        _save_media_checkpoint(
            work_dir,
            source_id=source_id,
            signature=signature,
            chunks=chunks,
            duration=duration,
            completed_chunks=0,
            segments=segments,
            previous_context=previous_context,
        )

    db.update_source(source_id, duration_seconds=duration, status="processing")
    source_language = str(project.get("source_language") or "ar")
    languages = notes.language_hints_for_source(source_language, str(project.get("language_hints") or ""))
    keywords = [item.strip() for item in str(project.get("keywords") or "").replace("\r", "\n").split("\n") if item.strip()]
    primary_language = languages[0] if len(languages) == 1 and languages[0] in {"ar", "en", "ur"} else None

    total = len(chunks)

    def _fmt_mmss(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _parse_mmss(val: str) -> float:
        parts = val.split(":")
        return int(parts[0]) * 60 + int(parts[1]) if len(parts) == 2 else 0.0

    try:
        for index, chunk in enumerate(chunks):
            if index < completed_chunks:
                continue

            start, end = media.chunk_bounds(index, duration, total)
            progress = 0.12 + 0.76 * index / max(1, total)
            _progress(job_id, progress, "تفريغ التسجيل", f"معالجة المقطع {index + 1} من {total}")

            if not use_local_asr:
                text, language = openai_service.transcribe_chunk(
                    chunk,
                    project_id=project_id,
                    languages=languages,
                    keywords=keywords,
                    prompt=previous_context,
                    duration_seconds=max(0.0, end - start),
                )
                if text:
                    segments.append({"start": start, "end": end, "text": text, "confidence": None, "language": language})
                    previous_context = text[-1500:]
            else:
                chunk_dur = max(1.0, float(end - start))
                last_flush = time.monotonic()

                def _on_status(st: str, msg: str) -> None:
                    nonlocal last_flush
                    live_prog = progress
                    m = re.search(r"(\d+:\d+)\s*/\s*(\d+:\d+)", msg)
                    if m:
                        cur_s = _parse_mmss(m.group(1))
                        tot_s = max(1.0, _parse_mmss(m.group(2)))
                        frac = min(0.99, max(0.0, cur_s / tot_s))
                        live_prog = 0.12 + 0.76 * ((index + frac) / max(1, total))
                    if segments:
                        last_flush = time.monotonic()
                        db.replace_segments(source_id, project_id, pipeline, segments)
                    _progress(job_id, live_prog, st, msg)

                def _on_segment(item: dict[str, Any]) -> None:
                    nonlocal last_flush
                    seg_copy = {
                        **item,
                        "start": float(item.get("start", 0)) + start,
                        "end": float(item.get("end", 0)) + start,
                    }
                    segments.append(seg_copy)
                    frac = min(0.99, max(0.0, float(item.get("end", 0)) / chunk_dur))
                    live_prog = 0.12 + 0.76 * ((index + frac) / max(1, total))
                    now = time.monotonic()
                    if now - last_flush >= 2.0 or len(segments) <= 2:
                        last_flush = now
                        db.replace_segments(source_id, project_id, pipeline, segments)
                        msg = f"تقدم التفريغ {_fmt_mmss(seg_copy['end'])} / {_fmt_mmss(duration or end)} ({len(segments)} مقطع)"
                        _progress(job_id, live_prog, "تفريغ التسجيل", msg)
                        print(f"[Tadween] {msg}", flush=True)

                local_segments = local_service.transcribe_chunk(
                    chunk,
                    project_id=project_id,
                    language=primary_language,
                    prompt=previous_context,
                    keywords=keywords,
                    on_status=_on_status,
                    on_segment=_on_segment,
                    unload_after=False,
                )
                if local_segments:
                    previous_context = str(local_segments[-1].get("text") or "")[-1500:]

            # Checkpoint completed chunk to disk + SQLite so interruptions resume here
            if segments:
                db.replace_segments(source_id, project_id, pipeline, segments)
            _save_media_checkpoint(
                work_dir,
                source_id=source_id,
                signature=signature,
                chunks=chunks,
                duration=duration,
                completed_chunks=index + 1,
                segments=segments,
                previous_context=previous_context,
            )
            print(f"[Tadween] Checkpointed chunk {index + 1}/{total} ({len(segments)} segments saved)", flush=True)
    finally:
        # Release local ASR weights ONCE after all chunks finish (or on error/interrupt)
        if use_local_asr and settings.local_unload_asr:
            local_service.unload_asr_models()

    if not segments:
        raise RuntimeError("لم يُرجع محرك التفريغ أي كلام قابل للقراءة.")
    db.replace_segments(source_id, project_id, pipeline, segments)

    if pipeline == "local" and settings.local_proofread_transcript:
        def _on_pr(b_idx: int, b_tot: int) -> None:
            pr_prog = 0.88 + 0.06 * (b_idx / max(1, b_tot))
            _progress(job_id, pr_prog, "تصحيح التفريغ", f"تصحيح الدفعة {b_idx + 1} من {b_tot}")

        segments = local_service.proofread_segments(
            segments,
            project_id=project_id,
            source_language=source_language,
            keywords=keywords,
            on_progress=_on_pr,
        )
        db.replace_segments(source_id, project_id, pipeline, segments)

    db.update_source(source_id, status="ready")
    _progress(job_id, 0.95, "اكتمل التفريغ", f"تم إنشاء {len(segments)} مقطعًا مرتبطًا بالوقت")
    if not settings.retain_intermediate_audio:
        shutil.rmtree(work_dir, ignore_errors=True)
    else:
        (work_dir / "checkpoint.json").unlink(missing_ok=True)


def _process_image(job_id: str, project: dict[str, Any], source: dict[str, Any], pipeline: str) -> None:
    project_id = str(project["id"])
    source_id = str(source["id"])
    _progress(job_id, 0.18, "قراءة الخط اليدوي", "استخراج الصفحة بأمانة قبل إعادة تنظيمها")
    if pipeline == "cloud":
        extracted = llm_service.extract_handwriting(
            Path(source["stored_path"]),
            project_id=project_id,
            language_hint=notes.source_language_description(str(project.get("source_language") or "ar"), str(project.get("language_hints") or "")),
        )
    else:
        extracted = local_service.extract_handwriting(
            Path(source["stored_path"]),
            project_id=project_id,
            language_hint=notes.source_language_description(str(project.get("source_language") or "ar"), str(project.get("language_hints") or "")),
        )
    faithful = str(extracted.get("faithful_text") or "").strip()
    if not faithful:
        blocks = extracted.get("blocks") if isinstance(extracted.get("blocks"), list) else []
        faithful = "\n".join(str(item.get("text") or "").strip() for item in blocks if isinstance(item, dict)).strip()
    if not faithful:
        raise RuntimeError("تعذّر استخراج خط يدوي مقروء من هذه الصورة.")
    db.append_text_segment(source_id, project_id, pipeline, faithful, str(extracted.get("language") or ""))
    db.update_source(source_id, status="ready")
    db.update_job(job_id, payload_json=json.dumps({"extraction": extracted}, ensure_ascii=False))
    _progress(job_id, 0.92, "اكتمل استخراج الخط اليدوي", "النص الأمين جاهز لصياغة الملاحظات")


def _generate_notes(job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    project_id = str(job["project_id"])
    pipeline = str(job["pipeline"])
    project = db.get_project(project_id)
    if not project:
        raise RuntimeError("لم يُعثر على المشروع.")
    segments = db.get_segments(project_id)
    style = str(project.get("notes_style") or "detailed")
    out_lang = str(project.get("output_language") or "ar")
    src_lang = str(project.get("source_language") or "ar")
    if pipeline == "cloud":
        generated_by = llm_service.normalize_model_name(settings.cloud_notes_model)
    else:
        generated_by, _ = local_service.resolve_ollama_model(settings.local_notes_model, vision=False)

    saved_cover = notes.load_cover_meta(
        project_id,
        fallback_topic="",
        output_language=out_lang,
        source_language=src_lang,
    )

    def _flush_partial(partial_structured: dict[str, Any]) -> None:
        p_title, p_html, p_plain, p_outline = notes.structured_to_document(
            partial_structured,
            output_language=out_lang,
            source_language=src_lang,
            cover=saved_cover,
        )
        db.upsert_document(project_id, p_title, p_html, p_plain, p_outline, generated_by, create_version=False)

    structured = notes.synthesize_notes(
        segments,
        project_id=project_id,
        pipeline=pipeline,
        style=style,
        project_title=str(project.get("title") or "مشروع بلا عنوان"),
        source_language=src_lang,
        output_language=out_lang,
        callback=lambda p, s, m: _progress(job_id, p, s, m),
        on_partial=_flush_partial,
    )
    title, html_value, plain, outline = notes.structured_to_document(
        structured,
        output_language=out_lang,
        source_language=src_lang,
        cover=saved_cover,
    )
    db.upsert_document(project_id, title, html_value, plain, outline, generated_by, create_version=True)
    _progress(job_id, 0.97, "الملاحظات جاهزة", "تم حفظ المستند القابل للتحرير")


def _proofread_transcript(job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    project_id = str(job["project_id"])
    project = db.get_project(project_id)
    if not project:
        raise RuntimeError("لم يُعثر على المشروع.")
    segments = db.get_segments(project_id)
    if not segments:
        raise RuntimeError("لا يوجد تفريغ لتصحيحه بعد.")

    source_language = str(project.get("source_language") or "ar")
    keywords = [item.strip() for item in str(project.get("keywords") or "").replace("\r", "\n").split("\n") if item.strip()]

    def _on_pr(b_idx: int, b_tot: int) -> None:
        prog = 0.08 + 0.84 * (b_idx / max(1, b_tot))
        _progress(job_id, prog, "تصحيح التفريغ", f"تصحيح الدفعة {b_idx + 1} من {b_tot}")

    cleaned = local_service.proofread_segments(
        segments,
        project_id=project_id,
        source_language=source_language,
        keywords=keywords,
        on_progress=_on_pr,
    )
    updated_count = 0
    for orig, new in zip(segments, cleaned):
        new_txt = str(new.get("text") or "").strip()
        if new_txt and new_txt != str(orig.get("text") or "").strip():
            db.update_segment(str(orig["id"]), new_txt)
            updated_count += 1

    _progress(job_id, 0.96, "اكتمل تصحيح التفريغ", f"تم تصحيح {updated_count} مقطعًا")
    try:
        payload = json.loads(str(job.get("payload_json") or "{}"))
    except Exception:
        payload = {}
    if payload.get("regenerate"):
        notes_job = db.create_job(project_id, None, "generate_notes", str(job["pipeline"]), {"trigger": "proofread_transcript"})
        enqueue(str(notes_job["id"]))
