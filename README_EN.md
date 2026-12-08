# **Tadween Studio — تدوين**

A local-first web application designed for Arabic from the ground up. It transforms long recordings, videos, and handwritten images into timestamped transcripts and structured, editable Arabic notes, with the ability to convert them into English or bilingual Arabic-English formats.

## **What's new in the Arabic-ready version**

- Fully Arabic interface with RTL support on desktop and mobile.
- Arabic is the default source language and notes language for new projects.
- Independent settings for source language and notes language.
- Ready-made source modes: Arabic, Arabic and English, Arabic and Urdu, English, or automatic detection.
- Output modes: Arabic, English, Arabic with English explanations, Arabic with Urdu explanations, or the same language as the source.
- Arabic note templates with headings such as: Overview, Key Concepts, Examples, Benefits, Review Questions, and Summary.
- Selective Arabic editing actions: clarify, shorten, expand, improve phrasing, add diacritics (Tashkeel), remove diacritics, grammatical analysis, extract benefits, and translate into English or Urdu.
- Original content, transcripts, and notes are maintained as separate layers.
- Automatic and safe migration of databases from previous versions; projects, transcripts, and document versions are never deleted.

## **Two switchable processing modes**

### **Precision — Precision Cloud**

- **Audio transcription:** `gpt-transcribe`
- **Handwriting and image recognition:** `gpt-6.1-terra`
- **Note generation:** `gpt-6.2-sol`
- **Selective editing:** `gpt-6.1-terra`

Add `OPENAI_API_KEY` to your `.env` file. The key remains on the Python server and is never sent to the frontend.

### **Local Only — Local Processing**

- **Audio transcription:** Faster-Whisper `large-v3`
- **Handwriting recognition:** Ollama `qwen3-vl:8b`
- **Note generation:** Ollama `qwen3:14b`
- **Selective editing:** Ollama `qwen3:8b`

In local mode, source material is never sent to OpenAI. An internet connection is required to download the models for the first time.

## **Running on Windows**

1. Extract the ZIP file.
2. Run `run-windows.bat`.
3. Open `http://127.0.0.1:8787` if the browser does not open automatically.
4. To use Precision mode, open `.env` and add:

```
OPENAI_API_KEY=your_api_key
```

Then restart the application.

## **Running on macOS or Linux**

```
chmod +x run-mac-linux.sh
./run-mac-linux.sh
```

## **Setting up local models**

Install Ollama, then run the setup script for your operating system, or execute:

```
ollama pull qwen3-vl:8b
ollama pull qwen3:14b
ollama pull qwen3:8b
```

Model names and Faster-Whisper settings can be changed in `.env`.

## **Long recordings**

- Resumable, chunked uploads using default chunk sizes of 8 MB.
- Audio extraction using FFmpeg into mono 16 kHz FLAC format.
- Recordings are divided into time-based segments, with a default duration of ten minutes per segment.
- Each completed segment is saved in SQLite, so it does not need to be transcribed again when notes are regenerated.
- Supports keywords and expected names to improve recognition of Arabic terminology, names, and book titles.
- For Arabic-only projects, the local processing pipeline explicitly passes `language="ar"` to Faster-Whisper instead of relying on automatic language detection.

## **Handwriting Recognition**

Accepts PNG, JPEG, and WebP images. The model is instructed to:

- Preserve line order, punctuation, hamzas, and visible diacritics.
- Never complete Quranic verses, Hadith, or book titles from memory.
- Use `[unclear]` when text cannot be confidently read instead of guessing.
- Keep faithful text extraction separate from the subsequent organization and rewriting stages.

## **Notes Studio**

- Timestamp-linked transcripts.
- Rich document editor with automatic text direction based on the notes language.
- Autosave and version history.
- Edit only a selected segment without regenerating the entire document.
- Templates: Detailed, Concise, Academic, Revision, and Faithful Cleanup.
- Export to HTML, Markdown, TXT, SRT, and print to PDF.
- Tracks cloud processing usage and estimated costs.

## **Data Storage**

```
data/tadween.sqlite3    Projects, transcripts, documents, versions, and usage
data/uploads/           Original files
data/chunks/            Temporary audio segments
data/cache/             Cached files
data/exports/           Exported files
```

Copy the entire `data/` directory to preserve all your projects.

## **Upgrading from a Previous Version**

When this version runs against an older database, it automatically adds the source language and notes language fields.

Existing projects, sources, transcripts, documents, versions, jobs, and usage history are preserved.

Nevertheless, always keep a backup of your `data/` directory before upgrading.

## **Accuracy Disclaimer**

Tadween keeps source material separate from AI-generated content. Always review important text against the original recording or image, especially Quranic verses, Hadith, names, quotations, and specialized terminology.
