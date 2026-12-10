from __future__ import annotations

import html
import json
import mimetypes
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import db
from .config import settings
from .schemas import (
    DemoCreate,
    DocumentSave,
    ProjectCreate,
    ProjectPatch,
    RegenerateRequest,
    RewriteRequest,
    SegmentPatch,
    UploadComplete,
    UploadStart,
)
from .services import batch_service, jobs, llm_service, local_service, media, notes, pdf_service, quran_verifier, rag_service, tts_service

FRONTEND_DIR = settings.root_dir / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    jobs.start_worker()
    yield
    jobs.stop_worker()


app = FastAPI(title="Tadween Studio", version="0.2.0", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)


def _require_project(project_id: str) -> dict[str, Any]:
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="لم يُعثر على المشروع.")
    return project


def _source_kind(filename: str, mime_type: str) -> str:
    mime = (mime_type or "").lower()
    suffix = Path(filename).suffix.lower()
    if mime.startswith("image/") or suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return "image"
    if mime.startswith("video/") or suffix in {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}:
        return "video"
    if mime.startswith("audio/") or suffix in {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}:
        return "audio"
    raise HTTPException(status_code=400, detail="Unsupported source. Choose an audio, video, PNG, JPEG, or WebP file.")


def _safe_filename(name: str) -> str:
    base = Path(name).name.strip() or "source.bin"
    cleaned = re.sub(r"[^A-Za-z0-9._()\-\u0600-\u06ff ]+", "_", base)
    return cleaned[:240]


@app.get("/api/health")
async def health() -> dict[str, Any]:
    ollama = local_service.ollama_status()
    try:
        ffmpeg_path = media.find_ffmpeg()
        ffmpeg_ready = True
    except Exception:
        ffmpeg_path = ""
        ffmpeg_ready = False
    whisper_installed, asr_backend = local_service.asr_runtime_available()
    ollama_models = ollama.get("models", [])
    resolved_vision, vision_ready = local_service.resolve_ollama_model(
        settings.local_vision_model, vision=True, installed_models=ollama_models
    )
    resolved_notes, notes_ready = local_service.resolve_ollama_model(
        settings.local_notes_model, vision=False, installed_models=ollama_models
    )
    return {
        "ok": True,
        "cloud": llm_service.cloud_status(),
        "local": {
            "ffmpegReady": ffmpeg_ready,
            "ffmpegPath": ffmpeg_path,
            "whisperInstalled": whisper_installed,
            "asrBackend": asr_backend,
            "whisperModel": settings.local_whisper_model,
            "ollamaReachable": ollama.get("reachable", False),
            "ollamaModels": ollama_models,
            "visionModel": resolved_vision,
            "notesModel": resolved_notes,
            "visionModelReady": vision_ready,
            "notesModelReady": notes_ready,
            "quranVerifierReady": quran_verifier.is_cache_ready(),
        },
        "pdf": pdf_service.pdf_engine_status(),
        "tts": tts_service.tts_engine_status(),
        "pricing": {
            "cloudAsrMode": settings.cloud_asr_mode,
            "transcribePerMinUsd": settings.cloud_transcribe_per_minute_usd,
            "notesInputPerMUsd": settings.terra_input_per_million_usd,
            "notesOutputPerMUsd": settings.terra_output_per_million_usd,
        },
        "limits": {
            "maxUploadBytes": settings.max_upload_bytes,
            "uploadChunkBytes": settings.upload_chunk_bytes,
        },
    }


@app.get("/api/projects")
async def projects_list() -> list[dict[str, Any]]:
    return db.list_projects()


@app.post("/api/projects", status_code=201)
async def project_create(payload: ProjectCreate) -> dict[str, Any]:
    return db.create_project(
        payload.title.strip(),
        payload.pipeline,
        payload.source_language,
        payload.output_language,
        payload.language_hints.strip(),
        payload.keywords.strip(),
        payload.notes_style,
    )


@app.get("/api/projects/{project_id}")
async def project_get(project_id: str) -> dict[str, Any]:
    return _require_project(project_id)


@app.patch("/api/projects/{project_id}")
async def project_patch(project_id: str, payload: ProjectPatch) -> dict[str, Any]:
    _require_project(project_id)
    result = db.update_project(project_id, payload.model_dump(exclude_none=True))
    if not result:
        raise HTTPException(status_code=404, detail="لم يُعثر على المشروع.")
    return result


def _delete_project_assets_and_row(project_id: str) -> bool:
    project = db.get_project(project_id)
    if not project:
        return False
    for source in project.get("sources", []):
        try:
            Path(source["stored_path"]).unlink(missing_ok=True)
        except OSError:
            pass
    upload_proj_dir = settings.data_dir / "uploads" / project_id
    if upload_proj_dir.exists():
        shutil.rmtree(upload_proj_dir, ignore_errors=True)
    rag_service.delete_project_references(project_id)
    notes.delete_cover_meta(project_id)
    db.delete_project(project_id)
    return True


@app.delete("/api/projects/{project_id}", status_code=204)
async def project_delete(project_id: str) -> Response:
    _require_project(project_id)
    _delete_project_assets_and_row(project_id)
    batch_service.remove_project_from_batches(project_id)
    return Response(status_code=204)


@app.get("/api/projects/{project_id}/transcript")
async def transcript_get(project_id: str) -> list[dict[str, Any]]:
    _require_project(project_id)
    return db.get_segments(project_id)


@app.patch("/api/segments/{segment_id}")
async def transcript_patch(segment_id: str, payload: SegmentPatch) -> dict[str, Any]:
    result = db.update_segment(segment_id, payload.text)
    if not result:
        raise HTTPException(status_code=404, detail="Transcript segment not found.")
    return result


@app.get("/api/projects/{project_id}/document")
async def document_get(project_id: str) -> dict[str, Any]:
    _require_project(project_id)
    document = db.get_document(project_id)
    return document or {"title": "Untitled notes", "html": "", "plain_text": "", "outline": [], "version": 0}


@app.put("/api/projects/{project_id}/document")
async def document_put(project_id: str, payload: DocumentSave) -> dict[str, Any]:
    _require_project(project_id)
    safe_html = notes.sanitize_html(payload.html)
    return db.upsert_document(project_id, payload.title.strip(), safe_html, payload.plain_text, payload.outline, "manual", create_version=True)


@app.get("/api/projects/{project_id}/versions")
async def document_versions(project_id: str) -> list[dict[str, Any]]:
    _require_project(project_id)
    return db.list_document_versions(project_id)


@app.post("/api/projects/{project_id}/rewrite")
async def rewrite(project_id: str, payload: RewriteRequest) -> dict[str, str]:
    project = _require_project(project_id)
    pipeline = payload.pipeline or project["pipeline"]
    rewritten = notes.rewrite_selection(
        payload.text,
        payload.instruction,
        project_id=project_id,
        pipeline=pipeline,
        source_language=str(project.get("source_language") or "ar"),
        output_language=str(project.get("output_language") or "ar"),
    )
    return {"html": rewritten, "pipeline": pipeline}


@app.post("/api/projects/{project_id}/regenerate")
async def regenerate(project_id: str, payload: RegenerateRequest) -> dict[str, Any]:
    project = _require_project(project_id)
    if not db.get_segments(project_id):
        raise HTTPException(
            status_code=400,
            detail="No transcript or extracted text exists for this project yet. Upload a source and wait for extraction to finish first.",
        )
    patch: dict[str, Any] = {}
    if payload.pipeline:
        patch["pipeline"] = payload.pipeline
    if payload.style:
        patch["notes_style"] = payload.style
    if patch:
        project = db.update_project(project_id, patch) or project
    job = db.create_job(project_id, None, "generate_notes", str(project["pipeline"]), {"requested": True})
    jobs.enqueue(str(job["id"]))
    return job


@app.post("/api/projects/{project_id}/proofread")
async def proofread_project_transcript(project_id: str, regenerate_notes: bool = True) -> dict[str, Any]:
    project = _require_project(project_id)
    if not db.get_segments(project_id):
        raise HTTPException(
            status_code=400,
            detail="No transcript segments exist for this project yet.",
        )
    job = db.create_job(
        project_id,
        None,
        "proofread_transcript",
        str(project["pipeline"]),
        {"regenerate": bool(regenerate_notes)},
    )
    jobs.enqueue(str(job["id"]))
    return job


@app.get("/api/cover-template")
async def cover_template_get() -> dict[str, Any]:
    return notes.load_default_cover_template(output_language="ar", source_language="ar")


@app.put("/api/cover-template")
async def cover_template_put(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return notes.save_default_cover_template(payload)


@app.get("/api/projects/{project_id}/cover")
async def project_cover_get(project_id: str) -> dict[str, Any]:
    project = _require_project(project_id)
    doc = db.get_document(project_id)
    fallback_topic = str((doc or {}).get("title") or project.get("title") or "").strip()
    return notes.load_cover_meta(
        project_id,
        fallback_topic=fallback_topic,
        output_language=str(project.get("output_language") or "ar"),
        source_language=str(project.get("source_language") or "ar"),
    )


@app.put("/api/projects/{project_id}/cover")
async def project_cover_put(project_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    project = _require_project(project_id)
    return notes.save_cover_meta(
        project_id,
        payload,
        output_language=str(project.get("output_language") or "ar"),
        source_language=str(project.get("source_language") or "ar"),
    )


@app.get("/api/projects/{project_id}/references")
async def project_references_list(project_id: str) -> list[dict[str, Any]]:
    _require_project(project_id)
    return rag_service.list_references(project_id)


@app.post("/api/projects/{project_id}/references", status_code=201)
async def project_references_upload(
    project_id: str,
    files: list[UploadFile] = File(...),
) -> list[dict[str, Any]]:
    _require_project(project_id)
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one PDF, TXT, or MD reference file.")
    for up in files:
        data = await up.read()
        if not data:
            continue
        if len(data) > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Reference file '{up.filename}' exceeds 64 MB limit.")
        try:
            rag_service.add_reference(project_id, up.filename or "reference.pdf", data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    return rag_service.list_references(project_id)


@app.delete("/api/projects/{project_id}/references/{ref_id}", status_code=204)
async def project_references_delete(project_id: str, ref_id: str) -> Response:
    _require_project(project_id)
    if not rag_service.delete_reference(project_id, ref_id):
        raise HTTPException(status_code=404, detail="Reference file not found.")
    return Response(status_code=204)


@app.get("/api/batches")
async def batches_list() -> list[dict[str, Any]]:
    return batch_service.list_batches(db_mod=db)


@app.post("/api/batches", status_code=201)
async def batch_create(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip() or "دفعة دروس"
    pipeline = str(payload.get("pipeline") or "cloud").strip().lower()
    if pipeline not in {"cloud", "local"}:
        pipeline = "cloud"
    source_language = str(payload.get("source_language") or "ar").strip()
    output_language = str(payload.get("output_language") or "ar").strip()
    notes_style = str(payload.get("notes_style") or "detailed").strip()
    auto_pdf = bool(payload.get("auto_pdf", True))
    total_files = int(payload.get("total_files") or 0)
    cover_tpl = payload.get("cover_template") if isinstance(payload.get("cover_template"), dict) else {}
    batch = batch_service.create_batch(
        name=name,
        pipeline=pipeline,
        source_language=source_language,
        output_language=output_language,
        notes_style=notes_style,
        auto_pdf=auto_pdf,
        cover_template=cover_tpl,
        total_files=total_files,
    )
    return batch_service.get_batch(str(batch["id"]), db_mod=db) or batch


@app.get("/api/batches/{batch_id}")
async def batch_get(batch_id: str) -> dict[str, Any]:
    batch = batch_service.get_batch(batch_id, db_mod=db)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return batch


@app.patch("/api/batches/{batch_id}")
async def batch_patch(batch_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    try:
        return batch_service.rename_batch(batch_id, name, db_mod=db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/batches/{batch_id}/attach-projects")
async def batch_attach_projects(batch_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw_ids = payload.get("project_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise HTTPException(status_code=400, detail="Provide a non-empty list of project_ids.")
    try:
        return batch_service.attach_projects_to_batch(batch_id, [str(x) for x in raw_ids], db_mod=db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/batches/{batch_id}/items/{project_id}")
async def batch_detach_item(batch_id: str, project_id: str) -> dict[str, Any]:
    try:
        return batch_service.detach_project_from_batch(batch_id, project_id, db_mod=db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.put("/api/batches/{batch_id}/reorder")
async def batch_reorder_items(batch_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw_ids = payload.get("project_ids")
    if not isinstance(raw_ids, list):
        raise HTTPException(status_code=400, detail="Provide project_ids list.")
    try:
        return batch_service.reorder_batch_items(batch_id, [str(x) for x in raw_ids], db_mod=db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/batches/{batch_id}", status_code=204)
async def batch_delete(batch_id: str, delete_projects: bool = True) -> Response:
    deleted = batch_service.delete_batch(batch_id, remove_exports=bool(delete_projects))
    if deleted is None:
        raise HTTPException(status_code=404, detail="Batch not found.")
    if delete_projects:
        for item in deleted.get("items") or []:
            if isinstance(item, dict) and item.get("project_id"):
                _delete_project_assets_and_row(str(item["project_id"]))
    return Response(status_code=204)


@app.post("/api/batches/{batch_id}/references", status_code=201)
async def batch_references_upload(
    batch_id: str,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    batch = batch_service.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    added = []
    for up in files:
        data = await up.read()
        if not data:
            continue
        if len(data) > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Reference file '{up.filename}' exceeds 64 MB limit.")
        entry = batch_service.add_batch_reference_file(batch_id, up.filename or "reference.pdf", data)
        if entry:
            added.append({"filename": entry["filename"], "size_bytes": entry["size_bytes"]})
            # Attach immediately to any already-registered items in this batch
            for item in batch.get("items") or []:
                pid = str(item.get("project_id") or "")
                if pid:
                    try:
                        rag_service.add_reference(pid, entry["filename"], data)
                    except Exception:
                        pass
    return {"batch_id": batch_id, "added": added}


@app.post("/api/batches/{batch_id}/items", status_code=201)
async def batch_add_item(batch_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    batch = batch_service.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    original_filename = str(payload.get("filename") or "lesson.mp3").strip()
    order_index = int(payload.get("order_index") or (len(batch.get("items") or []) + 1))
    lesson_title = str(payload.get("lesson_title") or "").strip() or batch_service.clean_lesson_title(original_filename)
    source_language = str(batch.get("source_language") or "ar")
    output_language = str(batch.get("output_language") or "ar")
    language_hints = str(payload.get("language_hints") or "").strip() or ",".join(
        notes.language_hints_for_source(source_language)
    )
    keywords = str(payload.get("keywords") or "").strip()

    project = db.create_project(
        lesson_title,
        str(batch.get("pipeline") or "cloud"),
        source_language,
        output_language,
        language_hints,
        keywords,
        str(batch.get("notes_style") or "detailed"),
    )

    cover_tpl = dict(batch.get("cover_template") or {})
    cover_payload = {
        "enabled": bool(cover_tpl.get("enabled", True)),
        "topic": lesson_title,
        "book_lesson": str(cover_tpl.get("book_lesson") or batch.get("name") or "").strip(),
        "teacher": str(cover_tpl.get("teacher") or "").strip(),
        "compiled_by": str(cover_tpl.get("compiled_by") or "").strip(),
        "dua": str(cover_tpl.get("dua") or "").strip(),
    }
    notes.save_cover_meta(
        str(project["id"]),
        cover_payload,
        output_language=output_language,
        source_language=source_language,
    )

    # Attach any shared batch RAG reference PDFs to this project
    for ref in batch_service.get_batch_reference_files(batch_id):
        try:
            ref_bytes = Path(str(ref["stored_path"])).read_bytes()
            rag_service.add_reference(str(project["id"]), str(ref["filename"]), ref_bytes)
        except Exception as exc:
            print(f"[Tadween Batch RAG Warning] project={project['id']}: {exc}", flush=True)

    item = batch_service.add_batch_item(
        batch_id,
        order_index=order_index,
        original_filename=original_filename,
        lesson_title=lesson_title,
        project_id=str(project["id"]),
    )
    return {"project": project, "item": item}


@app.post("/api/batches/{batch_id}/pause")
async def batch_pause(batch_id: str) -> dict[str, Any]:
    updated = batch_service.set_batch_paused(batch_id, True)
    if not updated:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return batch_service.get_batch(batch_id, db_mod=db) or updated


@app.post("/api/batches/{batch_id}/resume")
async def batch_resume(batch_id: str) -> dict[str, Any]:
    updated = batch_service.set_batch_paused(batch_id, False)
    if not updated:
        raise HTTPException(status_code=404, detail="Batch not found.")
    batch = batch_service.get_batch(batch_id, db_mod=db)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")

    resumed_count = 0
    items = sorted(batch.get("items") or [], key=lambda x: int(x.get("order_index") or 0))
    for item in items:
        pid = str(item.get("project_id") or "")
        if not pid:
            continue
        proj = db.get_project(pid)
        if not proj:
            continue
        jobs_list = proj.get("jobs") if isinstance(proj.get("jobs"), list) else []
        if any(j.get("status") == "running" for j in jobs_list):
            continue
        queued_jobs = [j for j in jobs_list if j.get("status") == "queued"]
        if queued_jobs:
            for qj in reversed(queued_jobs):
                jobs.enqueue(str(qj["id"]))
                resumed_count += 1
            continue

        # If an item has no queued job yet and is unfinished (e.g. needs notes or PDF), create & enqueue it
        has_notes = bool(item.get("has_notes"))
        pdf_ready = bool(item.get("pdf_ready"))
        pipeline = str(proj.get("pipeline") or batch.get("pipeline") or "cloud")
        if has_notes and bool(batch.get("auto_pdf", True)) and not pdf_ready:
            job = db.create_job(pid, None, "render_pdf", pipeline, {"batch_resume": True})
            jobs.enqueue(str(job["id"]))
            resumed_count += 1
        elif not has_notes:
            if db.get_segments(pid):
                job = db.create_job(pid, None, "generate_notes", pipeline, {"batch_resume": True})
                jobs.enqueue(str(job["id"]))
                resumed_count += 1
            elif proj.get("sources"):
                src_id = str(proj["sources"][0]["id"])
                job = db.create_job(pid, src_id, "process_source", pipeline, {"batch_resume": True})
                jobs.enqueue(str(job["id"]))
                resumed_count += 1

    refreshed = batch_service.get_batch(batch_id, db_mod=db) or batch
    return {**refreshed, "resumed": resumed_count}


@app.post("/api/batches/{batch_id}/retry")
async def batch_retry_failed(batch_id: str) -> dict[str, Any]:
    batch = batch_service.get_batch(batch_id, db_mod=db)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    retried = 0
    for item in batch.get("items") or []:
        pid = str(item.get("project_id") or "")
        if not pid:
            continue
        status = str(item.get("status") or "")
        pdf_ready = bool(item.get("pdf_ready"))
        needs_pdf_only = status == "ready" and bool(batch.get("auto_pdf", True)) and not pdf_ready
        if status != "failed" and not needs_pdf_only:
            continue
        proj = db.get_project(pid)
        if not proj:
            continue
        pipeline = str(proj.get("pipeline") or batch.get("pipeline") or "cloud")
        if needs_pdf_only:
            job = db.create_job(pid, None, "render_pdf", pipeline, {"batch_retry": True})
            jobs.enqueue(str(job["id"]))
            retried += 1
        elif db.get_segments(pid):
            job = db.create_job(pid, None, "generate_notes", pipeline, {"batch_retry": True})
            jobs.enqueue(str(job["id"]))
            retried += 1
        elif proj.get("sources"):
            src_id = str(proj["sources"][0]["id"])
            job = db.create_job(pid, src_id, "process_source", pipeline, {"batch_retry": True})
            jobs.enqueue(str(job["id"]))
            retried += 1
    return {"batch_id": batch_id, "retried": retried}


@app.post("/api/batches/{batch_id}/render-pdfs")
async def batch_render_pdfs(batch_id: str) -> dict[str, Any]:
    batch = batch_service.get_batch(batch_id, db_mod=db)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    queued_count = 0
    for item in batch.get("items") or []:
        pid = str(item.get("project_id") or "")
        if not pid or not item.get("has_notes"):
            continue
        proj = db.get_project(pid)
        if not proj:
            continue
        job = db.create_job(pid, None, "render_pdf", str(proj.get("pipeline") or "cloud"), {"batch_rebuild_pdf": True})
        jobs.enqueue(str(job["id"]))
        queued_count += 1
    return {"batch_id": batch_id, "queued": queued_count}


@app.get("/api/batches/{batch_id}/items/{project_id}/pdf")
async def batch_item_pdf(batch_id: str, project_id: str) -> FileResponse:
    batch = batch_service.get_batch(batch_id, db_mod=db)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    target = next((it for it in (batch.get("items") or []) if str(it.get("project_id") or "") == project_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Batch item not found.")
    pdf_p = Path(str(target.get("pdf_path") or "")) if target.get("pdf_path") else None
    if not pdf_p or not pdf_p.exists():
        # Attempt on-demand render if notes exist
        proj = db.get_project(project_id)
        doc = db.get_document(project_id)
        if proj and doc and str(doc.get("html") or "").strip():
            out_path = batch_service.target_pdf_path_for_project(project_id, fallback_title=str(doc.get("title") or ""))
            if out_path:
                try:
                    pdf_service.render_document_pdf(
                        str(doc["html"]),
                        title=str(doc["title"]),
                        output_path=out_path,
                        output_language=str(proj.get("output_language") or "ar"),
                        source_language=str(proj.get("source_language") or "ar"),
                    )
                    batch_service.set_item_pdf(project_id, str(out_path), pdf_error="")
                    pdf_p = out_path
                except RuntimeError as exc:
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not pdf_p or not pdf_p.exists():
        raise HTTPException(status_code=404, detail="PDF has not been generated for this lecture yet.")
    return FileResponse(pdf_p, media_type="application/pdf", filename=str(target.get("pdf_filename") or pdf_p.name))


@app.get("/api/batches/{batch_id}/export/zip")
async def batch_export_zip(batch_id: str) -> FileResponse:
    try:
        zip_path, download_name = batch_service.build_batch_zip(batch_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(zip_path, media_type="application/zip", filename=download_name)


@app.get("/api/batches/{batch_id}/export/book.pdf")
async def batch_export_book_pdf(batch_id: str) -> FileResponse:
    try:
        book_path, download_name = batch_service.build_batch_book_pdf(
            batch_id,
            db_mod=db,
            notes_mod=notes,
            pdf_mod=pdf_service,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(book_path, media_type="application/pdf", filename=download_name)


@app.get("/api/batches/{batch_id}/export/audio.zip")
def batch_export_audio_zip(batch_id: str, voice: str = "") -> FileResponse:
    try:
        zip_path, download_name = batch_service.build_batch_audio_zip(
            batch_id,
            db_mod=db,
            tts_mod=tts_service,
            voice=voice,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(zip_path, media_type="application/zip", filename=download_name)


@app.post("/api/tts/speak")
def tts_speak(payload: dict[str, Any] = Body(...)) -> FileResponse:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided for speech synthesis.")
    if len(text) > 12000:
        raise HTTPException(status_code=400, detail="Text snippet is too long for live playback.")
    voice = str(payload.get("voice") or "").strip()
    language = str(payload.get("language") or "ar").strip()
    rate = str(payload.get("rate") or "").strip()
    try:
        mp3_path = tts_service.synthesize_text_to_mp3(
            text,
            voice=voice,
            language=language,
            rate=rate,
            pause_ms=220,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(mp3_path, media_type="audio/mpeg", filename="speech.mp3")


@app.get("/api/jobs/{job_id}")
async def job_get(job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/api/uploads/start", status_code=201)
async def upload_start(payload: UploadStart) -> dict[str, Any]:
    if payload.size_bytes > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="This file exceeds the configured upload limit.")
    upload_id = uuid.uuid4().hex
    upload_dir = settings.data_dir / "uploads" / f"pending-{upload_id}"
    upload_dir.mkdir(parents=True, exist_ok=False)
    upload = db.create_upload(_safe_filename(payload.filename), payload.mime_type, payload.size_bytes, payload.total_chunks, upload_dir)
    # Keep the randomly generated DB id as canonical; rename the directory to match it.
    canonical_dir = settings.data_dir / "uploads" / f"pending-{upload['id']}"
    if canonical_dir != upload_dir:
        upload_dir.rename(canonical_dir)
        with db.connect() as connection:
            connection.execute("UPDATE uploads SET upload_dir=? WHERE id=?", (str(canonical_dir), upload["id"]))
    return {**upload, "chunkBytes": settings.upload_chunk_bytes}


@app.put("/api/uploads/{upload_id}/chunks/{chunk_index}", status_code=204)
async def upload_chunk(upload_id: str, chunk_index: int, request: Request) -> Response:
    upload = db.get_upload(upload_id)
    if not upload:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    if chunk_index < 0 or chunk_index >= int(upload["total_chunks"]):
        raise HTTPException(status_code=400, detail="Invalid upload chunk index.")
    body = await request.body()
    if len(body) > settings.upload_chunk_bytes + 1024:
        raise HTTPException(status_code=413, detail="Upload chunk is larger than allowed.")
    upload_dir = Path(upload["upload_dir"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = upload_dir / f"{chunk_index:06d}.part"
    existed = chunk_path.exists()
    chunk_path.write_bytes(body)
    if not existed:
        db.mark_upload_chunk(upload_id)
    return Response(status_code=204)


@app.post("/api/uploads/{upload_id}/complete", status_code=201)
async def upload_complete(upload_id: str, payload: UploadComplete) -> dict[str, Any]:
    project = _require_project(payload.project_id)
    upload = db.get_upload(upload_id)
    if not upload:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    upload_dir = Path(upload["upload_dir"])
    parts = sorted(upload_dir.glob("*.part"))
    if len(parts) != int(upload["total_chunks"]):
        raise HTTPException(status_code=409, detail=f"Only {len(parts)} of {upload['total_chunks']} chunks have arrived.")

    detected_kind = _source_kind(upload["filename"], upload["mime_type"])
    destination_dir = settings.data_dir / "uploads" / payload.project_id
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{uuid.uuid4().hex}-{_safe_filename(upload['filename'])}"
    with destination.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    if destination.stat().st_size != int(upload["size_bytes"]):
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail="The uploaded file size does not match the original file.")

    source = db.create_source(
        payload.project_id,
        detected_kind,
        upload["filename"],
        str(destination),
        upload["mime_type"],
        destination.stat().st_size,
    )
    shutil.rmtree(upload_dir, ignore_errors=True)
    db.delete_upload(upload_id)
    job = db.create_job(payload.project_id, source["id"], "process_source", project["pipeline"], {"sourceKind": detected_kind})
    jobs.enqueue(str(job["id"]))
    return {"source": source, "job": job}


@app.get("/api/sources/{source_id}/media")
async def source_media(source_id: str) -> FileResponse:
    source = db.get_source(source_id)
    if not source:
        raise HTTPException(status_code=404, detail="لم يُعثر على المصدر.")
    path = Path(source["stored_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="ملف المصدر غير موجود.")
    return FileResponse(path, media_type=source["mime_type"] or mimetypes.guess_type(path.name)[0], filename=source["original_name"], content_disposition_type="inline")


def _markdown_from_html(value: str) -> str:
    text = re.sub(r"<h1[^>]*>(.*?)</h1>", r"# \1\n", value, flags=re.I | re.S)
    text = re.sub(r"<h2[^>]*>(.*?)</h2>", r"## \1\n", text, flags=re.I | re.S)
    text = re.sub(r"<h3[^>]*>(.*?)</h3>", r"### \1\n", text, flags=re.I | re.S)
    text = re.sub(r"<li[^>]*>(.*?)</li>", r"- \1\n", text, flags=re.I | re.S)
    text = re.sub(r"<blockquote[^>]*>(.*?)</blockquote>", r"> \1\n", text, flags=re.I | re.S)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</p>|</div>|</section>|</aside>", "\n\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(re.sub(r"\n{3,}", "\n\n", text)).strip()


@app.get("/api/projects/{project_id}/export/{export_format}")
def export_project(project_id: str, export_format: str, voice: str = "") -> Response:
    project = _require_project(project_id)
    document = db.get_document(project_id)
    if not document:
        raise HTTPException(status_code=404, detail="أنشئ الملاحظات أو اكتبها قبل التصدير.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(project["title"]).strip()).strip("-") or "tadween-notes"
    if export_format == "html":
        lang = 'ar' if str(project.get('output_language') or 'ar') != 'en' else 'en'
        direction = 'rtl' if lang == 'ar' else 'ltr'
        payload = f"<!doctype html><html lang='{lang}' dir='{direction}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(document['title'])}</title><style>:root{{--paper:#fdfcf9;--ink:#1c1b19;--muted:#5a5751;--line:rgba(28,27,25,.16);--line-s:rgba(28,27,25,.36);--crimson:#9b2c2c;--crimson-bg:rgba(155,44,44,.055);--crimson-b:rgba(155,44,44,.28);--surf:#f7f5f0}}body{{font-family:'Amiri','Noto Naskh Arabic','Geeza Pro','Segoe UI',serif;max-width:860px;margin:36px auto;padding:28px 34px;line-height:1.95;color:var(--ink);background:var(--paper)}}[dir=rtl]{{text-align:right}}.note-hero{{text-align:center;padding-bottom:20px;margin-bottom:32px;border-bottom:1px solid var(--line)}}.lesson-pill{{display:inline-block;margin-bottom:10px;padding:2px 14px;border:1.5px solid var(--line-s);border-radius:999px;font-family:'IBM Plex Sans Arabic','Noto Sans Arabic',sans-serif;font-size:.82rem;font-weight:700;color:var(--muted)}}.note-kicker,.cover-kicker,.cover-dua-label{{display:none!important}}.note-hero h1{{display:inline-block;margin:0;padding:0 14px 10px;color:var(--crimson);font-family:'IBM Plex Sans Arabic','Noto Sans Arabic',sans-serif;font-size:2rem;border-bottom:3px double var(--crimson)}}.note-section{{margin:32px 0}}.note-section-heading{{display:flex;align-items:center;gap:12px;margin-bottom:14px;padding-bottom:8px;border-bottom:1px solid var(--line)}}.sec-num{{display:inline-flex;align-items:center;justify-content:center;min-width:30px;height:30px;border:1.5px solid var(--crimson);border-radius:50%;color:var(--crimson);font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.78rem;font-weight:800}}.sec-title-col{{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px}}.note-section-heading h2{{margin:0;font-family:'IBM Plex Sans Arabic','Noto Sans Arabic',sans-serif;font-size:1.32rem}}.timestamp-link{{padding:1px 6px;border:1px solid var(--line);border-radius:4px;background:transparent;color:var(--muted);font-family:monospace;font-size:.74rem}}.block-subhead{{margin:14px 0 6px;color:var(--muted);font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.92rem;font-weight:700}}.note-definitions{{margin:14px 0;padding:12px 16px;border:1px solid var(--line);border-radius:6px;background:var(--surf)}}.note-def{{margin:0}}.note-def-term{{font-family:'IBM Plex Sans Arabic',sans-serif;font-weight:700}}.note-numbered li::marker{{color:var(--crimson);font-weight:700}}.note-para{{margin:10px 0;font-size:1.15rem}}.note-qa{{display:flex;flex-direction:column;gap:10px;margin:14px 0}}.qa-item{{padding:11px 14px;border:1px solid var(--line);border-radius:7px;background:var(--surf)}}.qa-q,.qa-a{{margin:0}}.qa-a{{margin-top:6px}}.qa-badge{{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;margin-inline-end:6px;border:1px solid var(--crimson);border-radius:50%;color:var(--crimson);font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.72rem;font-weight:800}}.qa-badge.is-a{{border-color:var(--line-s);color:var(--muted)}}.note-evidence{{margin:16px 0;padding:12px 16px;border:1px solid var(--line);border-inline-start:3px solid var(--line-s);border-radius:6px;background:var(--surf)}}.note-evidence p{{margin:0}}.evidence-attr{{font-style:normal;font-family:'IBM Plex Sans Arabic',sans-serif;font-weight:700}}.note-evidence.is-quran{{border-color:var(--crimson-b);border-inline-start:3px solid var(--crimson);background:var(--crimson-bg);text-align:center}}.note-evidence.is-quran .evidence-attr{{display:block;margin-bottom:4px;color:var(--muted);font-size:.82rem}}.quran-verse{{color:var(--crimson);font-size:1.26rem;font-weight:700}}.note-evidence.is-poetry .evidence-attr{{display:block;margin-bottom:4px;color:var(--muted);font-size:.84rem}}.poetry-text{{white-space:pre-line}}.note-example{{margin:16px 0;padding:12px 16px;border:1px solid var(--line);border-inline-start:3px solid var(--line-s);border-radius:6px;background:var(--surf);font-size:1.15rem;line-height:1.95}}.note-example strong{{color:var(--crimson);font-family:'IBM Plex Sans Arabic',sans-serif;font-size:1.02rem;font-weight:700;margin-inline-end:4px}}.note-example span{{font-family:inherit;font-size:inherit;font-weight:400;letter-spacing:0;text-transform:none}}.note-figure{{margin:16px 0;padding:10px;border:1px solid var(--line);border-radius:8px;background:var(--surf);text-align:center}}.note-figure img{{display:block;max-width:100%;margin:0 auto;border-radius:5px}}.note-figure figcaption{{margin-top:8px;color:var(--muted);font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.86rem}}.note-tree{{margin:20px 0;padding:18px 14px;border:1px solid var(--line);border-radius:8px;background:#fbfaf6;text-align:center}}.tree-root{{position:relative;display:inline-block;padding:7px 20px;border:1.5px solid var(--ink);border-radius:6px;background:#fff;font-family:'IBM Plex Sans Arabic',sans-serif;font-weight:700}}.tree-root::after{{content:'';position:absolute;left:50%;top:100%;width:1.5px;height:18px;background:var(--line-s);transform:translateX(-50%)}}.tree-branches{{display:flex;justify-content:center;list-style:none;margin:18px 0 0;padding:0}}.tree-branch{{position:relative;display:flex;flex-direction:column;align-items:center;flex:1 1 0;padding:18px 10px 0;text-align:center}}.tree-branch::before{{content:'';position:absolute;top:0;left:50%;width:1.5px;height:18px;background:var(--line-s);transform:translateX(-50%)}}.tree-branch::after{{content:'';position:absolute;top:0;left:0;right:0;height:1.5px;background:var(--line-s)}}.tree-branch:only-child::after{{display:none}}.note-tree[dir=ltr] .tree-branch:first-child::after{{left:50%}}.note-tree[dir=ltr] .tree-branch:last-child::after{{right:50%}}.note-tree[dir=rtl] .tree-branch:first-child::after{{right:50%;left:0}}.note-tree[dir=rtl] .tree-branch:last-child::after{{left:50%;right:0}}.note-tree>.tree-branches>.tree-branch:has(>.tree-branches){{flex:1.45 1 0}}.tree-node{{width:100%;max-width:260px;padding:8px 12px;border:1px solid var(--line-s);border-radius:6px;background:#fff;word-break:normal;overflow-wrap:break-word}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3)),.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches,.tree-branch .tree-branch>.tree-branches,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5)){{display:flex!important;flex-direction:column!important;align-items:stretch!important;width:100%;margin:0!important;padding:10px 0 0!important;padding-inline-start:18px!important}}.tree-branch:has(>.tree-branches:has(>.tree-branch:nth-child(3)))>.tree-node::after,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch:has(>.tree-branches)>.tree-node::after{{display:none!important}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3))>.tree-branch,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches>.tree-branch,.tree-branch .tree-branch>.tree-branches>.tree-branch,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5))>.tree-branch{{flex:0 0 auto!important;width:100%!important;padding:5px 0!important;align-items:stretch!important}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3))>.tree-branch>.tree-node,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches>.tree-branch>.tree-node,.tree-branch .tree-branch>.tree-branches>.tree-branch>.tree-node,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5))>.tree-branch>.tree-node{{max-width:none!important;width:100%!important;text-align:start!important}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3))>.tree-branch::before,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches>.tree-branch::before,.tree-branch .tree-branch>.tree-branches>.tree-branch::before,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5))>.tree-branch::before{{top:22px;inset-inline-start:-18px;inset-inline-end:auto;width:18px;height:1.5px;transform:none}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3))>.tree-branch::after,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches>.tree-branch::after,.tree-branch .tree-branch>.tree-branches>.tree-branch::after,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5))>.tree-branch::after{{display:block!important;top:0;bottom:0;inset-inline-start:-18px;inset-inline-end:auto;width:1.5px;height:auto}}.tree-branch>.tree-branches:has(>.tree-branch:nth-child(3))>.tree-branch:last-child::after,.note-tree>.tree-branches:has(>.tree-branch:nth-child(3)) .tree-branch>.tree-branches>.tree-branch:last-child::after,.tree-branch .tree-branch>.tree-branches>.tree-branch:last-child::after,.note-tree>.tree-branches:has(>.tree-branch:nth-child(5))>.tree-branch:last-child::after{{bottom:auto;height:23.5px;inset-inline-start:-18px;inset-inline-end:auto}}.tree-node strong{{font-family:'IBM Plex Sans Arabic',sans-serif}}.tree-note{{margin:4px 0 0;font-size:.9rem;color:var(--muted)}}.note-chain{{display:flex;flex-direction:column;align-items:center;gap:4px;margin:18px 0;padding:14px;border:1px solid var(--line);border-radius:7px;background:#fbfaf6}}.chain-step{{padding:6px 18px;border:1px solid var(--line-s);border-radius:6px;background:#fff;font-family:'IBM Plex Sans Arabic',sans-serif;font-weight:700}}.comp-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.comp-col{{padding:12px 14px;border:1px solid var(--line);border-radius:7px;background:#fbfaf6}}.comp-head{{padding-bottom:6px;margin-bottom:8px;border-bottom:1px solid var(--line);color:var(--crimson);font-family:'IBM Plex Sans Arabic',sans-serif}}.note-annotation{{margin:18px 0;padding:14px;border:1px solid var(--line);border-radius:7px;background:#fbfaf6;text-align:center}}.ann-expr{{display:inline-block;margin-bottom:10px;padding:4px 16px;border-bottom:2px solid var(--crimson);font-size:1.45rem;font-weight:700}}.ann-parts{{display:flex;flex-wrap:wrap;justify-content:center;gap:10px}}.ann-part{{padding:6px 12px;border:1px solid var(--line-s);border-radius:6px;background:#fff;font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.88rem}}.note-cover-page{{margin:0 0 36px;padding:12px;border:1px solid var(--line-s);border-radius:6px;background:var(--paper)}}.cover-frame{{padding:34px 28px;border:1px solid var(--line);border-radius:4px;text-align:center}}.cover-basmalah{{margin:0 0 6px;font-size:1.18rem;color:var(--muted)}}.cover-kicker{{margin:0 0 18px;font-family:'IBM Plex Sans Arabic','Noto Sans Arabic',sans-serif;font-size:.74rem;font-weight:700;letter-spacing:.14em;color:var(--muted)}}.cover-title-block{{margin:8px 0 26px}}.cover-book-pill{{display:inline-block;margin:0 0 12px;padding:3px 16px;border:1px solid var(--line-s);border-radius:999px;font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.86rem;font-weight:700;color:var(--muted)}}.cover-book-pill[data-empty=true],.cover-book-pill:empty{{display:none}}.cover-topic{{display:inline-block;margin:0;padding:0 16px 12px;color:var(--crimson);font-family:'IBM Plex Sans Arabic','Noto Sans Arabic',sans-serif;font-size:2.15rem;font-weight:700;line-height:1.4;border-bottom:3px double var(--crimson)}}.cover-meta-grid{{max-width:560px;margin:0 auto 26px;padding:14px 18px;border:1px solid var(--line);border-radius:6px;background:var(--surf);text-align:start}}.cover-meta-row{{display:grid;grid-template-columns:130px 1fr;gap:12px;padding:8px 0;border-bottom:1px dashed var(--line)}}.cover-meta-row:last-child{{border-bottom:0}}.cover-meta-row[data-empty=true]{{display:none}}.cover-meta-label{{font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.88rem;font-weight:700;color:var(--muted)}}.cover-meta-val{{margin:0;font-size:1.08rem;font-weight:600;color:var(--ink)}}.cover-dua-box{{max-width:560px;margin:0 auto;padding:14px 20px;border:1px solid var(--crimson-b);border-inline-start:3px solid var(--crimson);border-radius:6px;background:var(--crimson-bg);text-align:center}}.cover-dua-box[data-empty=true]{{display:none}}.cover-dua-label{{display:block;margin-bottom:4px;font-family:'IBM Plex Sans Arabic',sans-serif;font-size:.78rem;font-weight:700;color:var(--muted)}}.cover-dua-text{{margin:0;color:var(--crimson);font-size:1.15rem;font-weight:700;line-height:1.9}}@page{{size:auto;margin:16mm 18mm}}@media print{{body{{margin:0;padding:6mm 8mm;background:#fff;max-width:none}}.note-cover-page{{min-height:225mm;display:flex;align-items:center;justify-content:center;margin:0;break-after:page;page-break-after:always}}.cover-frame{{width:100%;padding:24mm 14mm}}.timestamp-link{{display:none!important}}.note-section-heading{{break-after:avoid}}.note-tree,.note-evidence,.note-definitions,.qa-item,.note-example,.note-chain,.comp-grid,.note-annotation{{break-inside:avoid}}}}</style></head><body>{document['html']}</body></html>"
        return HTMLResponse(payload, headers={"Content-Disposition": f'attachment; filename="{safe_name}.html"'})
    if export_format == "md":
        return PlainTextResponse(_markdown_from_html(document["html"]), media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'})
    if export_format == "txt":
        return PlainTextResponse(document["plain_text"], headers={"Content-Disposition": f'attachment; filename="{safe_name}.txt"'})
    if export_format == "srt":
        segments = db.get_segments(project_id)
        lines: list[str] = []
        for index, segment in enumerate(segments, start=1):
            def stamp(seconds: float) -> str:
                milliseconds = int(max(0, seconds) * 1000)
                hours, rem = divmod(milliseconds, 3_600_000)
                minutes, rem = divmod(rem, 60_000)
                secs, ms = divmod(rem, 1000)
                return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
            lines.extend([str(index), f"{stamp(segment['start_seconds'])} --> {stamp(segment['end_seconds'])}", segment["text"], ""])
        return PlainTextResponse("\n".join(lines), media_type="application/x-subrip", headers={"Content-Disposition": f'attachment; filename="{safe_name}.srt"'})
    if export_format == "pdf":
        target_pdf = batch_service.target_pdf_path_for_project(project_id, fallback_title=str(document["title"]))
        if target_pdf is None:
            target_pdf = settings.data_dir / "exports" / f"{batch_service.safe_fs_name(str(project['title']), fallback='tadween-notes')}-{project_id[:6]}.pdf"
        try:
            pdf_service.render_document_pdf(
                str(document["html"]),
                title=str(document["title"]),
                output_path=target_pdf,
                output_language=str(project.get("output_language") or "ar"),
                source_language=str(project.get("source_language") or "ar"),
            )
            batch_service.set_item_pdf(project_id, str(target_pdf), pdf_error="")
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        dl_name = f"{batch_service.safe_fs_name(str(project['title']), fallback='tadween-notes')}.pdf"
        return FileResponse(target_pdf, media_type="application/pdf", filename=dl_name)
    if export_format == "mp3":
        try:
            mp3_path = tts_service.synthesize_document_to_mp3(
                str(document["html"]),
                title=str(document["title"]),
                output_language=str(project.get("output_language") or "ar"),
                voice=voice,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        dl_name = f"{batch_service.safe_fs_name(str(project['title']), fallback='tadween-notes')}.mp3"
        return FileResponse(mp3_path, media_type="audio/mpeg", filename=dl_name)
    raise HTTPException(status_code=400, detail="صيغ التصدير المدعومة: pdf وmp3 وhtml وmd وtxt وsrt.")


@app.post("/api/demo", status_code=201)
async def create_demo(payload: DemoCreate) -> dict[str, Any]:
    import wave

    is_en = payload.language == "en"
    if is_en:
        project = db.create_project(
            "The Craft of Close Reading",
            payload.pipeline,
            "en",
            "en",
            "en",
            "Attention\nNotetaking\nRevision",
            "detailed",
        )
        demo_path = settings.data_dir / "uploads" / project["id"] / "demo-audio.wav"
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(demo_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * 16000)
        source = db.create_source(project["id"], "audio", "demo-lecture.wav", str(demo_path), "audio/wav", demo_path.stat().st_size)
        sample = [
            {"start": 0, "end": 42, "text": "Close reading begins before you open the first page: the reader decides what kind of attention the source deserves.", "language": "en"},
            {"start": 42, "end": 96, "text": "A useful note never merely repeats a sentence; it preserves the link between an idea, its evidence, and the question it opens.", "language": "en"},
            {"start": 96, "end": 150, "text": "Keeping original terminology alongside your own explanation prevents drift and makes later review far more reliable.", "language": "en"},
            {"start": 150, "end": 212, "text": "The strongest study workflow preserves the raw source, keeps interpretation editable, and lets you jump back to the exact moment.", "language": "en"},
        ]
        db.replace_segments(source["id"], project["id"], payload.pipeline, sample)
        structured = {
            "document_language": "en",
            "document_direction": "ltr",
            "title": "The Craft of Close Reading",
            "subtitle": "Source-linked notes on attention, synthesis, and review",
            "abstract": "A practical framework for turning long lectures and reading sessions into structured, reviewable knowledge.",
            "sections": [
                {
                    "title": "Attention precedes notetaking",
                    "source_start": "00:00",
                    "source_end": "00:42",
                    "paragraphs": ["Reading quality is shaped by the mode of attention chosen before starting. Every source calls for its own pace, questions, and expectations."],
                    "bullets": ["Define your goal for the session before pressing play or turning page one.", "Decide whether you are reading for comprehension, critique, memorization, or application."],
                    "definitions": [{"term": "Close reading", "definition": "Reading governed by an explicit purpose and deliberate focus rather than passive exposure."}],
                    "examples": [],
                    "quotes": [{"text": "The reader decides what kind of attention the source deserves.", "timestamp": "00:18"}],
                    "callout": "No notetaking system can compensate for an unclear reading purpose.",
                },
                {
                    "title": "Notes preserve relationships",
                    "source_start": "00:42",
                    "source_end": "02:30",
                    "paragraphs": ["Strong notes connect a claim to its evidence and to the question that made it matter, turning raw material into something reviewable rather than copied sentences."],
                    "bullets": ["Preserve exact wording whenever precision matters.", "Keep your own explanation in a separate editable layer.", "Link every major takeaway back to its timestamp in the source."],
                    "definitions": [{"term": "Takeaway", "definition": "A distilled insight kept for review and application, not a raw transcription."}],
                    "examples": ["Keep the speaker's exact statement, then place your synthesis right underneath it."],
                    "quotes": [],
                    "callout": "Keep the source, your interpretation, and your review question visibly distinct.",
                },
            ],
            "revision_questions": ["What intention did you set for this study session?", "How does a structured note differ from copied transcript lines?"],
            "key_terms": ["Attention", "Notetaking", "Takeaway"],
            "closing_summary": "A durable study workflow preserves the raw source, keeps interpretation editable, and lets you return to the original moment in one click.",
        }
        title, html_value, plain, outline = notes.structured_to_document(structured, output_language="en", source_language="en")
        db.upsert_document(project["id"], title, html_value, plain, outline, "demo", create_version=False)
        return db.get_project(project["id"]) or project

    project = db.create_project(
        "صناعة القراءة المتأنية",
        payload.pipeline,
        "ar-en",
        "ar",
        "ar,en",
        "الانتباه\nالتدوين\nالمراجعة",
        "detailed",
    )
    demo_path = settings.data_dir / "uploads" / project["id"] / "demo-audio.wav"
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(demo_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    source = db.create_source(project["id"], "audio", "محاضرة-تجريبية.wav", str(demo_path), "audio/wav", demo_path.stat().st_size)
    sample = [
        {"start": 0, "end": 42, "text": "تبدأ القراءة المتأنية قبل فتح الصفحة الأولى؛ إذ يحدد القارئ نوع الانتباه الذي يستحقه النص.", "language": "ar"},
        {"start": 42, "end": 96, "text": "لا تكتفي الملاحظة النافعة بتكرار الجملة، بل تحفظ العلاقة بين الفكرة ودليلها والسؤال الذي فتحته.", "language": "ar"},
        {"start": 96, "end": 150, "text": "في الدراسة العربية ينبغي إبقاء المصطلح الأصلي بجانب الشرح؛ فالتدبر والمراجعة والفائدة أعمال دراسية متمايزة.", "language": "ar"},
        {"start": 150, "end": 212, "text": "أفضل نظام للدراسة يحفظ المصدر، ويجعل التفسير قابلًا للتحرير، ويتيح الرجوع إلى اللحظة التي ولّدت الملاحظة.", "language": "ar"},
    ]
    db.replace_segments(source["id"], project["id"], payload.pipeline, sample)
    structured = {
        "document_language": "ar",
        "document_direction": "rtl",
        "title": "صناعة القراءة المتأنية",
        "subtitle": "ملاحظات مرتبطة بالمصدر حول الانتباه والتدوين والمراجعة",
        "abstract": "إطار عملي لتحويل القراءة والاستماع إلى معرفة قابلة للرجوع والمراجعة.",
        "sections": [
            {
                "title": "الانتباه يسبق التدوين",
                "source_start": "00:00",
                "source_end": "00:42",
                "paragraphs": ["تتشكل جودة القراءة من نوع الانتباه الذي يختاره القارئ قبل البدء. فلكل مصدر سرعة وأسئلة وتوقعات تناسبه."],
                "bullets": ["حدّد مقصد الجلسة قبل البدء.", "اختر هل تريد الفهم أو النقد أو الحفظ أو التطبيق."],
                "definitions": [{"term": "القراءة المتأنية", "definition": "قراءة يحكمها مقصد صريح ومستوى متعمد من التركيز."}],
                "examples": [],
                "quotes": [{"text": "يحدد القارئ نوع الانتباه الذي يستحقه النص.", "timestamp": "00:18"}],
                "callout": "لا يعوّض نظام التدوين غياب مقصد واضح للقراءة.",
            },
            {
                "title": "الملاحظة تحفظ العلاقات",
                "source_start": "00:42",
                "source_end": "02:30",
                "paragraphs": ["تربط الملاحظات القوية الدعوى بدليلها وبالسؤال الذي جعلها مهمة، وبذلك تصبح مادة قابلة للمراجعة لا مجموعة من الجمل المنسوخة."],
                "bullets": ["احفظ العبارة الأصلية عندما تكون الدقة مهمة.", "اجعل تفسيرك طبقة مستقلة قابلة للتحرير.", "اربط كل فكرة مهمة بموضعها في المصدر."],
                "definitions": [{"term": "الفائدة", "definition": "معنى أو ثمرة تُحفظ من الدراسة، لا مجرد اقتباس."}],
                "examples": ["احفظ جملة المصدر، ثم أضف شرحك في طبقة مستقلة تحتها."],
                "quotes": [],
                "callout": "ينبغي أن يبقى المصدر والتفسير وسؤال المراجعة عناصر متميزة.",
            },
        ],
        "revision_questions": ["ما المقصد الذي اخترته لجلسة الدراسة؟", "كيف تختلف الملاحظة النافعة عن النص المنسوخ؟"],
        "key_terms": ["الانتباه", "التدوين", "الفائدة"],
        "closing_summary": "يحفظ سير العمل المتين المصدر، ويجعل التفسير قابلًا للتحرير، ويسهّل الرجوع إلى اللحظة الأصلية.",
    }
    title, html_value, plain, outline = notes.structured_to_document(structured, output_language="ar", source_language="ar-en")
    db.upsert_document(project["id"], title, html_value, plain, outline, "demo", create_version=False)
    return db.get_project(project["id"]) or project


@app.get("/", response_class=HTMLResponse)
async def root() -> HTMLResponse:
    return HTMLResponse((FRONTEND_DIR / "index.html").read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
