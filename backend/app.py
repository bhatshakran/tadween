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

from fastapi import Body, FastAPI, HTTPException, Request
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
from .services import jobs, local_service, media, notes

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
    try:
        import faster_whisper  # noqa: F401

        whisper_installed = True
    except ImportError:
        whisper_installed = False
    installed = {model.lower() for model in ollama.get("models", [])}
    return {
        "ok": True,
        "cloud": {
            "ready": bool(settings.openai_api_key),
            "transcriptionModel": settings.cloud_transcription_model,
            "visionModel": settings.cloud_vision_model,
            "notesModel": settings.cloud_notes_model,
        },
        "local": {
            "ffmpegReady": ffmpeg_ready,
            "ffmpegPath": ffmpeg_path,
            "whisperInstalled": whisper_installed,
            "whisperModel": settings.local_whisper_model,
            "ollamaReachable": ollama.get("reachable", False),
            "ollamaModels": ollama.get("models", []),
            "visionModel": settings.local_vision_model,
            "notesModel": settings.local_notes_model,
            "visionModelReady": any(settings.local_vision_model.lower() in model for model in installed),
            "notesModelReady": any(settings.local_notes_model.lower() in model for model in installed),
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


@app.delete("/api/projects/{project_id}", status_code=204)
async def project_delete(project_id: str) -> Response:
    project = _require_project(project_id)
    for source in project.get("sources", []):
        try:
            Path(source["stored_path"]).unlink(missing_ok=True)
        except OSError:
            pass
    db.delete_project(project_id)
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
async def export_project(project_id: str, export_format: str) -> Response:
    project = _require_project(project_id)
    document = db.get_document(project_id)
    if not document:
        raise HTTPException(status_code=404, detail="أنشئ الملاحظات أو اكتبها قبل التصدير.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(project["title"]).strip()).strip("-") or "tadween-notes"
    if export_format == "html":
        lang = 'ar' if str(project.get('output_language') or 'ar') != 'en' else 'en'
        direction = 'rtl' if lang == 'ar' else 'ltr'
        payload = f"<!doctype html><html lang='{lang}' dir='{direction}'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(document['title'])}</title><style>body{{font-family:'Noto Naskh Arabic','Segoe UI',sans-serif;max-width:900px;margin:40px auto;padding:0 24px;line-height:1.85}}[dir=rtl]{{text-align:right}}.timestamp-link{{font:inherit}}</style></head><body>{document['html']}</body></html>"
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
    raise HTTPException(status_code=400, detail="صيغ التصدير المدعومة: html وmd وtxt وsrt.")


@app.post("/api/demo", status_code=201)
async def create_demo(payload: DemoCreate) -> dict[str, Any]:
    project = db.create_project(
        "صناعة القراءة المتأنية",
        payload.pipeline,
        "ar-en",
        "ar",
        "ar,en",
        "الانتباه\nالتدوين\nالمراجعة",
        "detailed",
    )
    import wave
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
