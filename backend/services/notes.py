from __future__ import annotations

import html
import json
import re
from typing import Any, Callable

import bleach

from ..config import settings
from . import local_service, openai_service

ProgressCallback = Callable[[float, str, str], None]

STYLE_GUIDANCE = {
    "detailed": {
        "en": "Create comprehensive lecture notes that preserve explanations, examples, definitions, arguments, and practical takeaways.",
        "ar": "أنشئ ملاحظات درس شاملة تحفظ الشروح والأمثلة والتعريفات والحجج والفوائد العملية، مع ترتيب عربي واضح وأنيق.",
    },
    "concise": {
        "en": "Create a compact executive summary with only the essential ideas and takeaways.",
        "ar": "أنشئ ملخصًا مركزًا لا يضم إلا الأفكار الأساسية وأهم الفوائد.",
    },
    "academic": {
        "en": "Create formal academic notes with a clear hierarchy, terminology, definitions, evidence, and careful distinctions.",
        "ar": "أنشئ ملاحظات أكاديمية رسمية ذات تسلسل واضح، ومصطلحات منضبطة، وتعريفات، وأدلة، وفروق دقيقة.",
    },
    "revision": {
        "en": "Create revision notes with concise explanations, key facts, recall questions, and an end-of-document checklist.",
        "ar": "أنشئ ملاحظات مراجعة تتضمن شروحًا موجزة، وحقائق أساسية، وأسئلة استذكار، وقائمة مراجعة ختامية.",
    },
    "faithful": {
        "en": "Clean and structure the source faithfully without compressing or adding unsupported explanations.",
        "ar": "نظّف المصدر ورتّبه بأمانة من غير اختصار مخل ولا إضافة شروح لا يسندها المصدر.",
    },
}

SOURCE_LANGUAGE_LABELS = {
    "ar": "Arabic (العربية)",
    "ar-en": "Arabic with English code-switching (العربية والإنجليزية)",
    "ar-ur": "Arabic with Urdu code-switching (العربية والأردية)",
    "en": "English",
    "auto": "auto-detected language",
}

OUTPUT_PROFILES = {
    "ar": {
        "name": "Arabic",
        "lang": "ar",
        "dir": "rtl",
        "instruction": "Write all headings, explanations, summaries, definitions, examples, takeaways, and revision questions in polished Arabic. Preserve exact source quotations in their original language. Use Arabic punctuation and natural right-to-left prose.",
        "labels": {
            "kicker": "ملاحظات تدوين",
            "overview": "نظرة عامة",
            "example": "مثال",
            "key_idea": "فكرة محورية",
            "revision": "أسئلة المراجعة",
            "closing": "الخلاصة",
            "section": "القسم",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات دراسية منظّمة",
        },
    },
    "en": {
        "name": "English",
        "lang": "en",
        "dir": "ltr",
        "instruction": "Write headings, explanations, summaries, definitions, examples, takeaways, and revision questions in polished English. Preserve exact Arabic quotations in Arabic and do not transliterate them unless needed for clarity.",
        "labels": {
            "kicker": "TADWEEN NOTES",
            "overview": "Overview",
            "example": "Example",
            "key_idea": "Key idea",
            "revision": "Revision prompts",
            "closing": "Closing summary",
            "section": "Section",
            "untitled": "Untitled notes",
            "generated": "Generated study notes",
        },
    },
    "ar-en": {
        "name": "Arabic with English explanations",
        "lang": "ar",
        "dir": "rtl",
        "instruction": "Use Arabic as the primary language for headings and explanations. Where useful, follow important Arabic definitions or technical terms with a concise English explanation in parentheses or a separate sentence. Preserve source quotations exactly.",
        "labels": {
            "kicker": "ملاحظات تدوين · TADWEEN NOTES",
            "overview": "نظرة عامة · Overview",
            "example": "مثال · Example",
            "key_idea": "فكرة محورية · Key idea",
            "revision": "أسئلة المراجعة · Revision",
            "closing": "الخلاصة · Summary",
            "section": "القسم",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات عربية مع شرح إنجليزي",
        },
    },
    "ar-ur": {
        "name": "Arabic with Urdu explanations",
        "lang": "ar",
        "dir": "rtl",
        "instruction": "Use Arabic as the primary language for headings and explanations. Where useful, follow important Arabic definitions or difficult points with a concise Urdu explanation. Preserve source quotations exactly and keep both Arabic and Urdu right-to-left.",
        "labels": {
            "kicker": "ملاحظات تدوين · تدوین نوٹس",
            "overview": "نظرة عامة · خلاصہ",
            "example": "مثال · مثال",
            "key_idea": "فكرة محورية · بنیادی نکتہ",
            "revision": "أسئلة المراجعة · سوالات",
            "closing": "الخلاصة · خلاصہ",
            "section": "القسم",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات عربية مع شرح أردي",
        },
    },
}

ALLOWED_TAGS = [
    "h1", "h2", "h3", "h4", "p", "strong", "em", "u", "s", "ul", "ol", "li", "blockquote",
    "table", "thead", "tbody", "tr", "th", "td", "hr", "br", "span", "mark", "code", "pre", "a",
    "div", "section", "aside", "header", "footer", "button", "article",
]
ALLOWED_ATTRIBUTES = {
    "a": ["href", "target", "rel", "data-start", "data-end"],
    "span": ["class", "dir", "lang", "data-start", "data-end"],
    "div": ["class", "dir", "lang", "data-start", "data-end"],
    "section": ["id", "class", "dir", "lang", "data-start", "data-end"],
    "aside": ["class", "dir", "lang"],
    "header": ["class", "dir", "lang"],
    "footer": ["class", "dir", "lang"],
    "article": ["class", "dir", "lang"],
    "button": ["class", "type", "data-start", "data-end"],
    "p": ["dir", "lang", "data-start", "data-end"],
    "h1": ["dir", "lang"],
    "h2": ["id", "dir", "lang", "data-start", "data-end"],
    "h3": ["id", "dir", "lang", "data-start", "data-end"],
    "ul": ["dir", "lang"],
    "ol": ["dir", "lang"],
    "li": ["dir", "lang"],
    "blockquote": ["dir", "lang"],
    "td": ["dir", "lang"],
    "th": ["dir", "lang"],
}


def sanitize_html(value: str) -> str:
    return bleach.clean(value or "", tags=ALLOWED_TAGS, attributes=ALLOWED_ATTRIBUTES, protocols=["http", "https"], strip=True)


def resolve_output_language(output_language: str, source_language: str = "ar") -> str:
    output = str(output_language or "ar").strip().lower()
    if output == "same":
        return "en" if source_language == "en" else "ar"
    return output if output in OUTPUT_PROFILES else "ar"


def output_profile(output_language: str, source_language: str = "ar") -> dict[str, Any]:
    return OUTPUT_PROFILES[resolve_output_language(output_language, source_language)]


def source_language_description(source_language: str, language_hints: str = "") -> str:
    key = str(source_language or "ar").strip().lower()
    if key in SOURCE_LANGUAGE_LABELS:
        return SOURCE_LANGUAGE_LABELS[key]
    return language_hints or SOURCE_LANGUAGE_LABELS["auto"]


def language_hints_for_source(source_language: str, fallback: str = "") -> list[str]:
    mapping = {
        "ar": ["ar"],
        "ar-en": ["ar", "en"],
        "ar-ur": ["ar", "ur"],
        "en": ["en"],
        "auto": [],
    }
    key = str(source_language or "auto").strip().lower()
    values = mapping.get(key)
    if values is not None and values:
        return values
    if key == "auto":
        return []
    return [item.strip() for item in str(fallback or "").split(",") if item.strip()]


def split_transcript(segments: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        projected = current_chars + len(text)
        if current and projected > settings.notes_chunk_chars:
            groups.append(current)
            current = []
            current_chars = 0
        current.append(segment)
        current_chars += len(text) + 1
    if current:
        groups.append(current)
    return groups


def _timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _transcript_text(group: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for segment in group:
        start = float(segment.get("start_seconds", segment.get("start", 0)) or 0)
        end = float(segment.get("end_seconds", segment.get("end", 0)) or 0)
        source = str(segment.get("original_name") or "Source")
        lines.append(f"[{_timestamp(start)}–{_timestamp(end)} | {source}] {str(segment.get('text') or '').strip()}")
    return "\n".join(lines)


def _generate(pipeline: str, prompt: str, project_id: str, operation: str, *, edit: bool = False) -> str:
    if pipeline == "cloud":
        model = settings.cloud_edit_model if edit else settings.cloud_notes_model
        return openai_service.generate_text(prompt, project_id=project_id, operation=operation, model=model, effort="medium")
    model = settings.local_edit_model if edit else settings.local_notes_model
    return local_service.generate_text(prompt, project_id=project_id, operation=operation, model=model)


def _json_from_text(text: str) -> dict[str, Any] | None:
    try:
        return openai_service.parse_json_payload(text)
    except Exception:
        return None


def summarize_group(
    group: list[dict[str, Any]],
    *,
    project_id: str,
    pipeline: str,
    style: str,
    index: int,
    total: int,
    source_language: str,
    output_language: str,
) -> dict[str, Any]:
    source = _transcript_text(group)
    profile = output_profile(output_language, source_language)
    guidance = STYLE_GUIDANCE.get(style, STYLE_GUIDANCE["detailed"])["ar" if profile["lang"] == "ar" else "en"]
    prompt = f"""
You are Tadween's precision note architect for Arabic-first study material.
Source language profile: {source_language_description(source_language)}.
Output profile: {profile['name']}.
Output instruction: {profile['instruction']}
Style requirement: {guidance}
This is source part {index} of {total}.

Return ONLY valid JSON using these exact English JSON keys (the values must follow the requested output language):
{{
  "section_title": "specific title",
  "summary": "2-4 sentence section overview",
  "key_points": ["..."],
  "definitions": [{{"term":"...","definition":"..."}}],
  "examples": ["..."],
  "quotes": [{{"text":"exact or near-exact source wording","timestamp":"MM:SS"}}],
  "questions": ["useful revision question"],
  "source_start": "MM:SS",
  "source_end": "MM:SS"
}}

Rules:
- Stay grounded in the transcript. Do not invent facts, references, quotations, names, verses, hadith, or citations.
- Preserve Arabic text, names, technical terms, Quranic quotations, and visible/transcribed harakat exactly where possible.
- If an Arabic passage seems uncertain, retain it and state that the transcription needs review instead of silently repairing it.
- Keep timestamp references whenever they help the user return to the source.
- Do not transliterate Arabic unless the requested output profile clearly benefits from it.

TRANSCRIPT:
{source}
""".strip()
    raw = _generate(pipeline, prompt, project_id, f"notes_section_{index}")
    data = _json_from_text(raw)
    if data:
        return data
    return {
        "section_title": f"{profile['labels']['section']} {index}",
        "summary": raw.strip(),
        "key_points": [],
        "definitions": [],
        "examples": [],
        "quotes": [],
        "questions": [],
        "source_start": _timestamp(float(group[0].get("start_seconds", group[0].get("start", 0)) or 0)),
        "source_end": _timestamp(float(group[-1].get("end_seconds", group[-1].get("end", 0)) or 0)),
    }


def synthesize_notes(
    segments: list[dict[str, Any]],
    *,
    project_id: str,
    pipeline: str,
    style: str,
    project_title: str,
    source_language: str = "ar",
    output_language: str = "ar",
    callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    if not segments:
        raise RuntimeError("There is no extracted text to convert into notes yet.")
    profile = output_profile(output_language, source_language)
    groups = split_transcript(segments)
    section_notes: list[dict[str, Any]] = []
    for index, group in enumerate(groups, start=1):
        if callback:
            stage = "بناء أقسام الملاحظات" if profile["lang"] == "ar" else "Building section notes"
            message = f"تنظيم الجزء {index} من {len(groups)}" if profile["lang"] == "ar" else f"Structuring source part {index} of {len(groups)}"
            callback(0.08 + 0.55 * (index - 1) / max(1, len(groups)), stage, message)
        section_notes.append(
            summarize_group(
                group,
                project_id=project_id,
                pipeline=pipeline,
                style=style,
                index=index,
                total=len(groups),
                source_language=source_language,
                output_language=output_language,
            )
        )

    if callback:
        stage = "صياغة الوثيقة" if profile["lang"] == "ar" else "Composing the document"
        message = "توحيد الأقسام وإزالة التكرار وحفظ روابط المصدر" if profile["lang"] == "ar" else "Unifying sections, removing repetition, and preserving source links"
        callback(0.7, stage, message)

    guidance = STYLE_GUIDANCE.get(style, STYLE_GUIDANCE["detailed"])["ar" if profile["lang"] == "ar" else "en"]
    prompt = f"""
You are Tadween's senior Arabic-first document editor. Create a polished, source-grounded notes document from the section analyses below.

Project title: {project_title}
Source language profile: {source_language_description(source_language)}
Output profile: {profile['name']}
Output instruction: {profile['instruction']}
Document style: {guidance}

Return ONLY valid JSON using these exact English JSON keys (all content values must follow the requested output profile):
{{
  "document_language": "{profile['lang']}",
  "document_direction": "{profile['dir']}",
  "title": "final document title",
  "subtitle": "one-line descriptor",
  "abstract": "short overview",
  "sections": [
    {{
      "title": "section heading",
      "source_start": "MM:SS",
      "source_end": "MM:SS",
      "paragraphs": ["clear paragraph"],
      "bullets": ["important point"],
      "definitions": [{{"term":"...","definition":"..."}}],
      "examples": ["..."],
      "quotes": [{{"text":"...","timestamp":"MM:SS"}}],
      "callout": "optional high-value takeaway"
    }}
  ],
  "revision_questions": ["..."],
  "key_terms": ["..."],
  "closing_summary": "..."
}}

Rules:
- Do not add information that is absent from the source analyses.
- Preserve exact Arabic source passages and names; do not fabricate diacritics, quotations, references, verses, or hadith.
- Use natural Arabic typography and punctuation for Arabic output.
- Retain useful timestamps.
- Avoid repeating the same point across sections.
- The document must be elegant and readable, but fidelity is more important than decorative prose.

SECTION ANALYSES:
{json.dumps(section_notes, ensure_ascii=False)}
""".strip()
    raw = _generate(pipeline, prompt, project_id, "notes_synthesis")
    result = _json_from_text(raw)
    if result is None:
        result = {
            "document_language": profile["lang"],
            "document_direction": profile["dir"],
            "title": project_title,
            "subtitle": profile["labels"]["generated"],
            "abstract": "",
            "sections": [
                {
                    "title": item.get("section_title") or f"{profile['labels']['section']} {idx}",
                    "source_start": item.get("source_start", ""),
                    "source_end": item.get("source_end", ""),
                    "paragraphs": [item.get("summary", "")],
                    "bullets": item.get("key_points", []),
                    "definitions": item.get("definitions", []),
                    "examples": item.get("examples", []),
                    "quotes": item.get("quotes", []),
                    "callout": "",
                }
                for idx, item in enumerate(section_notes, start=1)
            ],
            "revision_questions": [q for item in section_notes for q in item.get("questions", [])][:20],
            "key_terms": [],
            "closing_summary": raw.strip(),
        }
    result.setdefault("document_language", profile["lang"])
    result.setdefault("document_direction", profile["dir"])
    return result


def _contains_arabic(value: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", str(value or "")))


def _attrs_for_text(value: str, *, default_lang: str = "en", default_dir: str = "ltr") -> str:
    if _contains_arabic(value) or default_lang == "ar":
        return ' dir="rtl" lang="ar"'
    return f' dir="{html.escape(default_dir)}" lang="{html.escape(default_lang)}"'


def structured_to_document(
    data: dict[str, Any],
    output_language: str = "ar",
    source_language: str = "ar",
) -> tuple[str, str, str, list[dict[str, Any]]]:
    profile = output_profile(output_language, source_language)
    doc_lang = str(data.get("document_language") or profile["lang"]).strip() or profile["lang"]
    doc_dir = str(data.get("document_direction") or ("rtl" if doc_lang in {"ar", "ur"} else profile["dir"])).strip()
    labels = profile["labels"]
    title = str(data.get("title") or labels["untitled"]).strip()
    subtitle = str(data.get("subtitle") or "").strip()
    abstract = str(data.get("abstract") or "").strip()
    sections = data.get("sections") if isinstance(data.get("sections"), list) else []
    root_attrs = f' dir="{html.escape(doc_dir)}" lang="{html.escape(doc_lang)}"'

    parts = [f'<div class="note-document"{root_attrs}><header class="note-hero"{root_attrs}><p class="note-kicker">{html.escape(labels["kicker"])}</p><h1>{html.escape(title)}</h1>']
    if subtitle:
        parts.append(f'<p class="note-subtitle">{html.escape(subtitle)}</p>')
    if abstract:
        parts.append(f'<div class="note-abstract"><strong>{html.escape(labels["overview"])}</strong><p>{html.escape(abstract)}</p></div>')
    parts.append("</header>")

    outline: list[dict[str, Any]] = []
    plain_parts = [title, subtitle, abstract]
    for index, section in enumerate(sections, start=1):
        section_title = str(section.get("title") or f"{labels['section']} {index}").strip()
        start = str(section.get("source_start") or "").strip()
        end = str(section.get("source_end") or "").strip()
        section_id = f"section-{index}"
        outline.append({"id": section_id, "title": section_title, "start": start, "end": end})
        parts.append(f'<section id="{section_id}" class="note-section"{root_attrs} data-start="{html.escape(start)}" data-end="{html.escape(end)}">')
        parts.append(f'<div class="note-section-heading"><span>{index:02d}</span><div><h2>{html.escape(section_title)}</h2>')
        if start or end:
            label = f"{start}–{end}".strip("–")
            parts.append(f'<button class="timestamp-link" type="button" dir="ltr" data-start="{html.escape(start)}">{html.escape(label)}</button>')
        parts.append("</div></div>")
        plain_parts.append(section_title)

        for paragraph in section.get("paragraphs", []) if isinstance(section.get("paragraphs"), list) else []:
            value = str(paragraph).strip()
            if value:
                parts.append(f"<p{_attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(value)}</p>")
                plain_parts.append(value)

        bullets = section.get("bullets", []) if isinstance(section.get("bullets"), list) else []
        if bullets:
            parts.append(f"<ul{root_attrs}>")
            for bullet in bullets:
                value = str(bullet).strip()
                if value:
                    parts.append(f"<li{_attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(value)}</li>")
                    plain_parts.append(value)
            parts.append("</ul>")

        definitions = section.get("definitions", []) if isinstance(section.get("definitions"), list) else []
        if definitions:
            parts.append('<div class="definition-grid">')
            for definition in definitions:
                if not isinstance(definition, dict):
                    continue
                term = str(definition.get("term") or "").strip()
                meaning = str(definition.get("definition") or "").strip()
                if term or meaning:
                    attrs = _attrs_for_text(f"{term} {meaning}", default_lang=doc_lang, default_dir=doc_dir)
                    parts.append(f'<article{attrs}><strong>{html.escape(term)}</strong><p>{html.escape(meaning)}</p></article>')
                    plain_parts.extend([term, meaning])
            parts.append("</div>")

        examples = section.get("examples", []) if isinstance(section.get("examples"), list) else []
        for example in examples:
            value = str(example).strip()
            if value:
                attrs = _attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)
                parts.append(f'<aside class="note-example"{attrs}><span>{html.escape(labels["example"])}</span><p>{html.escape(value)}</p></aside>')
                plain_parts.append(value)

        quotes = section.get("quotes", []) if isinstance(section.get("quotes"), list) else []
        for quote in quotes:
            if not isinstance(quote, dict):
                continue
            value = str(quote.get("text") or "").strip()
            stamp = str(quote.get("timestamp") or "").strip()
            if value:
                attrs = _attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)
                stamp_button = f'<button class="timestamp-link" type="button" dir="ltr" data-start="{html.escape(stamp)}">{html.escape(stamp)}</button>' if stamp else ""
                parts.append(f'<blockquote{attrs}><p>{html.escape(value)}</p>{stamp_button}</blockquote>')
                plain_parts.append(value)

        callout = str(section.get("callout") or "").strip()
        if callout:
            attrs = _attrs_for_text(callout, default_lang=doc_lang, default_dir=doc_dir)
            parts.append(f'<aside class="note-callout"{attrs}><span>{html.escape(labels["key_idea"])}</span><p>{html.escape(callout)}</p></aside>')
            plain_parts.append(callout)
        parts.append("</section>")

    questions = data.get("revision_questions") if isinstance(data.get("revision_questions"), list) else []
    if questions:
        parts.append(f'<section class="note-section revision-block"{root_attrs}><div class="note-section-heading"><span>م</span><div><h2>{html.escape(labels["revision"])}</h2></div></div><ol{root_attrs}>')
        for question in questions:
            value = str(question).strip()
            if value:
                parts.append(f"<li{_attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(value)}</li>")
                plain_parts.append(value)
        parts.append("</ol></section>")

    closing = str(data.get("closing_summary") or "").strip()
    if closing:
        attrs = _attrs_for_text(closing, default_lang=doc_lang, default_dir=doc_dir)
        parts.append(f'<footer class="note-closing"{attrs}><strong>{html.escape(labels["closing"])}</strong><p>{html.escape(closing)}</p></footer>')
        plain_parts.append(closing)

    parts.append("</div>")
    final_html = sanitize_html("".join(parts))
    plain = "\n\n".join(part for part in plain_parts if part)
    return title, final_html, plain, outline


def rewrite_selection(
    text: str,
    instruction: str,
    *,
    project_id: str,
    pipeline: str,
    source_language: str = "ar",
    output_language: str = "ar",
) -> str:
    profile = output_profile(output_language, source_language)
    prompt = f"""
You are editing a selected passage inside Tadween Notes Studio.
Source language profile: {source_language_description(source_language)}.
Project output profile: {profile['name']}.
Project language instruction: {profile['instruction']}
User instruction: {instruction}

Return only the revised passage as clean HTML. Use only these tags when useful: p, strong, em, ul, ol, li, blockquote, h3, table, thead, tbody, tr, th, td, mark.
Preserve the original language and factual meaning unless the instruction explicitly asks for translation. Preserve Arabic quotations, names, harakat, and technical terms. Do not add unsupported claims or references.
For Arabic or Urdu output, add dir="rtl" and the correct lang attribute to block elements.

SELECTED PASSAGE:
{text}
""".strip()
    raw = _generate(pipeline, prompt, project_id, "selection_rewrite", edit=True)
    raw = re.sub(r"```(?:html)?", "", raw, flags=re.I).replace("```", "").strip()
    return sanitize_html(raw)
