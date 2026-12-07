from __future__ import annotations

import json
import queue
import shutil
import threading
import traceback
from pathlib import Path
from typing import Any

from ..config import settings
from .. import db
from . import local_service, media, notes, openai_service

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
            db.update_job(
                job_id,
                status="failed",
                stage="فشلت المعالجة",
                error=str(exc),
                message=traceback.format_exc(limit=4),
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


def _process_media(job_id: str, project: dict[str, Any], source: dict[str, Any], pipeline: str) -> None:
    project_id = str(project["id"])
    source_id = str(source["id"])
    work_dir = settings.data_dir / "chunks" / source_id
    shutil.rmtree(work_dir, ignore_errors=True)

    chunks, duration = media.create_audio_chunks(
        Path(source["stored_path"]),
        work_dir,
        lambda p, s, m: _progress(job_id, p, s, m),
    )
    db.update_source(source_id, duration_seconds=duration, status="processing")
    source_language = str(project.get("source_language") or "ar")
    languages = notes.language_hints_for_source(source_language, str(project.get("language_hints") or ""))
    keywords = [item.strip() for item in str(project.get("keywords") or "").replace("\r", "\n").split("\n") if item.strip()]
    primary_language = languages[0] if len(languages) == 1 and languages[0] in {"ar", "en", "ur"} else None

    segments: list[dict[str, Any]] = []
    previous_context = ""
    total = len(chunks)
    for index, chunk in enumerate(chunks):
        start, end = media.chunk_bounds(index, duration, total)
        progress = 0.12 + 0.76 * index / max(1, total)
        _progress(job_id, progress, "تفريغ التسجيل", f"معالجة المقطع {index + 1} من {total}")
        if pipeline == "cloud":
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
            local_segments = local_service.transcribe_chunk(
                chunk,
                project_id=project_id,
                language=primary_language,
                prompt=previous_context,
            )
            for item in local_segments:
                item["start"] = float(item.get("start", 0)) + start
                item["end"] = float(item.get("end", 0)) + start
                segments.append(item)
            if local_segments:
                previous_context = str(local_segments[-1].get("text") or "")[-1500:]

    if not segments:
        raise RuntimeError("لم يُرجع محرك التفريغ أي كلام قابل للقراءة.")
    db.replace_segments(source_id, project_id, pipeline, segments)
    db.update_source(source_id, status="ready")
    _progress(job_id, 0.94, "اكتمل التفريغ", f"تم إنشاء {len(segments)} مقطعًا مرتبطًا بالوقت")
    if not settings.retain_intermediate_audio:
        shutil.rmtree(work_dir, ignore_errors=True)


def _process_image(job_id: str, project: dict[str, Any], source: dict[str, Any], pipeline: str) -> None:
    project_id = str(project["id"])
    source_id = str(source["id"])
    _progress(job_id, 0.18, "قراءة الخط اليدوي", "استخراج الصفحة بأمانة قبل إعادة تنظيمها")
    if pipeline == "cloud":
        extracted = openai_service.extract_handwriting(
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
    structured = notes.synthesize_notes(
        segments,
        project_id=project_id,
        pipeline=pipeline,
        style=style,
        project_title=str(project.get("title") or "مشروع بلا عنوان"),
        source_language=str(project.get("source_language") or "ar"),
        output_language=str(project.get("output_language") or "ar"),
        callback=lambda p, s, m: _progress(job_id, p, s, m),
    )
    title, html_value, plain, outline = notes.structured_to_document(
        structured,
        output_language=str(project.get("output_language") or "ar"),
        source_language=str(project.get("source_language") or "ar"),
    )
    generated_by = settings.cloud_notes_model if pipeline == "cloud" else settings.local_notes_model
    db.upsert_document(project_id, title, html_value, plain, outline, generated_by, create_version=True)
    _progress(job_id, 0.97, "الملاحظات جاهزة", "تم حفظ المستند القابل للتحرير")
