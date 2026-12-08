from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Pipeline = Literal["cloud", "local"]
SourceLanguage = Literal["ar", "ar-en", "ar-ur", "en", "auto"]
OutputLanguage = Literal["ar", "en", "ar-en", "ar-ur", "same"]
NotesStyle = Literal["detailed", "concise", "academic", "revision", "faithful"]


class ProjectCreate(BaseModel):
    title: str = Field(min_length=1, max_length=180)
    pipeline: Pipeline = "cloud"
    source_language: SourceLanguage = "ar"
    output_language: OutputLanguage = "ar"
    language_hints: str = "ar"
    keywords: str = ""
    notes_style: NotesStyle = "detailed"


class ProjectPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=180)
    pipeline: Pipeline | None = None
    source_language: SourceLanguage | None = None
    output_language: OutputLanguage | None = None
    language_hints: str | None = None
    keywords: str | None = None
    notes_style: NotesStyle | None = None
    status: str | None = None


class UploadStart(BaseModel):
    filename: str = Field(min_length=1, max_length=260)
    mime_type: str = "application/octet-stream"
    size_bytes: int = Field(gt=0)
    total_chunks: int = Field(gt=0, le=20000)


class UploadComplete(BaseModel):
    project_id: str
    kind: Literal["audio", "video", "image"]


class SegmentPatch(BaseModel):
    text: str = Field(min_length=1)


class DocumentSave(BaseModel):
    title: str = Field(min_length=1, max_length=220)
    html: str
    plain_text: str = ""
    outline: list[dict] = Field(default_factory=list)


class RewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=30000)
    instruction: str = Field(min_length=1, max_length=1000)
    pipeline: Pipeline | None = None


class RegenerateRequest(BaseModel):
    pipeline: Pipeline | None = None
    style: NotesStyle | None = None


class DemoCreate(BaseModel):
    pipeline: Pipeline = "cloud"
    language: Literal["ar", "en"] = "ar"
