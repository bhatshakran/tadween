from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from ..config import settings

# Serialize headless Chrome runs so concurrent cloud workers never spawn multiple Chrome instances (saves CPU/RAM/heat)
_PDF_RENDER_LOCK = threading.Lock()

_MAC_CHROME_CANDIDATES: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Arc.app/Contents/MacOS/Arc",
)

_CLI_CHROME_CANDIDATES: tuple[str, ...] = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "brave-browser",
    "microsoft-edge",
    "msedge",
)

_PRINT_CSS = r"""
@page {
  size: A4;
  margin: 16mm 18mm 20mm;
  @bottom-center {
    content: counter(page);
    font-family: "IBM Plex Sans Arabic", "Noto Sans Arabic", sans-serif;
    font-size: 9pt;
    color: #77736b;
  }
}
@page :first {
  @bottom-center { content: none; }
}
* { box-sizing: border-box; }
:root {
  color-scheme: light;
  --paper: #ffffff;
  --ink: #1c1b19;
  --muted: #5a5751;
  --line: rgba(28, 27, 25, .16);
  --line-s: rgba(28, 27, 25, .36);
  --crimson: #9b2c2c;
  --crimson-bg: rgba(155, 44, 44, .055);
  --crimson-b: rgba(155, 44, 44, .28);
  --surf: #f7f5f0;
  --font-ar-serif: "Amiri", "Noto Naskh Arabic", "Geeza Pro", "Traditional Arabic", serif;
  --font-ar-sans: "IBM Plex Sans Arabic", "Noto Sans Arabic", "Segoe UI", Tahoma, sans-serif;
}
html, body {
  margin: 0;
  padding: 0;
  background: #ffffff;
  color: var(--ink);
  font-family: var(--font-ar-serif);
  line-height: 1.95;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
body[dir="ltr"] { font-family: Georgia, "Times New Roman", serif; line-height: 1.75; }
.print-page {
  width: 100%;
  max-width: 100%;
  padding: 4mm 6mm;
  background: #ffffff;
}
[dir="rtl"] { text-align: right; }
[dir="ltr"] { text-align: left; }
.note-hero {
  text-align: center !important;
  padding-bottom: 18px;
  margin-bottom: 28px;
  border-bottom: 1px solid var(--line);
}
.lesson-pill {
  display: inline-block;
  margin-bottom: 10px;
  padding: 2px 14px;
  border: 1.5px solid var(--line-s);
  border-radius: 999px;
  font-family: var(--font-ar-sans);
  font-size: .82rem;
  font-weight: 700;
  color: var(--muted);
}
.note-kicker, .cover-kicker, .cover-dua-label { display: none !important; }
.note-hero h1, .note-title-double {
  display: inline-block;
  margin: 0;
  padding: 0 14px 10px;
  color: var(--crimson);
  font-family: var(--font-ar-sans);
  font-size: 1.95rem;
  font-weight: 700;
  line-height: 1.38;
  border-bottom: 3px double var(--crimson);
  text-align: center !important;
}
.note-subtitle { margin: 10px 0 0; color: var(--muted); font-size: .95rem; text-align: center !important; }
.note-section { margin: 26px 0; }
.note-section-heading {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--line);
  break-after: avoid;
  page-break-after: avoid;
}
.sec-num, .note-section-heading > span {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  min-width: 30px;
  height: 30px;
  padding: 0 6px;
  border: 1.5px solid var(--crimson);
  border-radius: 50%;
  color: var(--crimson);
  font-family: var(--font-ar-sans);
  font-size: .78rem;
  font-weight: 800;
}
.sec-title-col { display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px; }
.note-section-heading h2 {
  margin: 0;
  color: var(--ink);
  font-family: var(--font-ar-sans);
  font-size: 1.28rem;
  font-weight: 700;
  line-height: 1.45;
}
.timestamp-link { display: none !important; }
.block-subhead {
  margin: 12px 0 6px;
  color: var(--muted);
  font-family: var(--font-ar-sans);
  font-size: .92rem;
  font-weight: 700;
}
.note-para { margin: 9px 0; font-size: 1.12rem; line-height: 1.9; }
.note-definitions {
  margin: 12px 0 16px;
  padding: 11px 15px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surf);
  break-inside: avoid;
  page-break-inside: avoid;
}
.note-def { margin: 0; font-size: 1.12rem; line-height: 1.85; }
.note-def-term { font-family: var(--font-ar-sans); font-weight: 700; }
ul, ol { margin: 10px 0 14px; padding-inline-start: 24px; }
li { margin: 5px 0; font-size: 1.12rem; line-height: 1.85; }
.note-numbered li::marker { color: var(--crimson); font-family: var(--font-ar-sans); font-weight: 700; }
.note-qa { display: flex; flex-direction: column; gap: 10px; margin: 12px 0; }
.qa-item {
  padding: 10px 14px;
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--surf);
  break-inside: avoid;
  page-break-inside: avoid;
}
.qa-q, .qa-a { margin: 0; line-height: 1.85; }
.qa-a { margin-top: 5px; }
.qa-badge {
  display: inline-flex; align-items: center; justify-content: center;
  width: 22px; height: 22px; margin-inline-end: 6px;
  border: 1px solid var(--crimson); border-radius: 50%;
  color: var(--crimson); font-family: var(--font-ar-sans); font-size: .72rem; font-weight: 800;
}
.qa-badge.is-a { border-color: var(--line-s); color: var(--muted); }
.note-evidence {
  margin: 14px 0;
  padding: 11px 15px;
  border: 1px solid var(--line);
  border-inline-start: 3px solid var(--line-s);
  border-radius: 6px;
  background: var(--surf);
  font-style: normal;
  break-inside: avoid;
  page-break-inside: avoid;
}
.note-evidence p { margin: 0; font-size: 1.1rem; line-height: 1.9; }
.evidence-attr { font-style: normal; font-family: var(--font-ar-sans); font-weight: 700; }
.note-evidence.is-quran {
  border-color: var(--crimson-b);
  border-inline-start: 3px solid var(--crimson);
  background: var(--crimson-bg);
  text-align: center !important;
}
.note-evidence.is-quran .evidence-attr {
  display: block; margin-bottom: 4px; color: var(--muted); font-size: .82rem; text-align: center !important;
}
.note-evidence.is-quran .quran-verse {
  color: var(--crimson); font-size: 1.24rem; font-weight: 700; line-height: 2; text-align: center !important;
}
.note-evidence.is-poetry .evidence-attr { display: block; margin-bottom: 5px; color: var(--muted); font-size: .84rem; }
.poetry-text { white-space: pre-line; }
.note-example {
  margin: 14px 0; padding: 12px 16px; border: 1px solid var(--line);
  border-inline-start: 3px solid var(--line-s); border-radius: 6px;
  background: var(--surf); color: var(--ink);
  font-size: 1.12rem; font-weight: 400; line-height: 1.9;
  break-inside: avoid; page-break-inside: avoid;
}
.note-example strong {
  color: var(--crimson); font-family: var(--font-ar-sans);
  font-size: 1rem; font-weight: 700; margin-inline-end: 4px;
}
.note-example span {
  font-family: inherit; font-size: inherit; font-weight: 400;
  letter-spacing: 0; text-transform: none;
}
.note-abstract, .note-callout {
  margin: 14px 0; padding: 11px 15px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--surf);
  break-inside: avoid; page-break-inside: avoid;
}
.note-tree {
  margin: 18px 0 20px; padding: 14px 8px 12px; border: 1px solid var(--line);
  border-radius: 8px; background: #fbfaf6; text-align: center !important;
  break-inside: avoid; page-break-inside: avoid;
}
.note-tree:has(.tree-branches .tree-branches) {
  break-inside: auto; page-break-inside: auto;
}
.tree-root {
  position: relative; display: inline-block; padding: 6px 18px;
  border: 1.5px solid var(--ink); border-radius: 6px; background: #ffffff;
  font-family: var(--font-ar-sans); font-weight: 700;
  break-inside: avoid; page-break-inside: avoid;
}
.tree-root::after {
  content: ""; position: absolute; left: 50%; top: 100%;
  width: 1.5px; height: 18px; background: var(--line-s); transform: translateX(-50%);
}
.tree-branches { display: flex; justify-content: center; align-items: flex-start; list-style: none; margin: 18px 0 0; padding: 0; }
.tree-branch {
  position: relative; display: flex; flex-direction: column; align-items: center;
  flex: 1 1 0; min-width: 0; padding: 18px 6px 0; text-align: center !important;
}
.note-tree > .tree-branches > .tree-branch:has(> .tree-branches) {
  flex: 1.45 1 0;
}
.tree-branch::before {
  content: ""; position: absolute; top: 0; left: 50%;
  width: 1.5px; height: 18px; background: var(--line-s); transform: translateX(-50%);
}
.tree-branch::after {
  content: ""; position: absolute; top: 0; left: 0; right: 0;
  height: 1.5px; background: var(--line-s);
}
.tree-branch:only-child::after { display: none; }
.note-tree[dir="ltr"] .tree-branch:first-child::after { left: 50%; }
.note-tree[dir="ltr"] .tree-branch:last-child::after { right: 50%; }
.note-tree[dir="rtl"] .tree-branch:first-child::after { right: 50%; left: 0; }
.note-tree[dir="rtl"] .tree-branch:last-child::after { left: 50%; right: 0; }
.tree-node {
  position: relative; width: 100%; max-width: 260px; padding: 7px 10px;
  border: 1px solid var(--line-s); border-radius: 6px; background: #ffffff;
  text-align: center !important; word-break: normal; overflow-wrap: break-word;
  break-inside: avoid; page-break-inside: avoid;
}
.tree-node strong { display: block; font-family: var(--font-ar-sans); font-size: .9rem; line-height: 1.48; }
.tree-note { margin: 4px 0 0; font-size: .84rem; color: var(--muted); line-height: 1.58; text-align: center !important; }
.tree-branch:has(> .tree-branches) > .tree-node::after {
  content: ""; position: absolute; left: 50%; top: 100%;
  width: 1.5px; height: 18px; background: var(--line-s); transform: translateX(-50%);
}

/* Auto vertical sub-tree whenever horizontal columns would become too narrow (3+ nested children, 3+ top-level parents, depth 3, or 5+ top branches) */
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)),
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches,
.tree-branch .tree-branch > .tree-branches,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) {
  display: flex !important;
  flex-direction: column !important;
  align-items: stretch !important;
  width: 100%;
  max-width: 100%;
  margin: 0 !important;
  padding: 10px 0 0 !important;
  padding-inline-start: 18px !important;
}
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) {
  max-width: 540px;
  margin: 14px auto 0 !important;
}
.tree-branch:has(> .tree-branches:has(> .tree-branch:nth-child(3))) > .tree-node::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch:has(> .tree-branches) > .tree-node::after,
.tree-branch .tree-branch:has(> .tree-branches) > .tree-node::after {
  display: none !important;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch,
.tree-branch .tree-branch > .tree-branches > .tree-branch,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch {
  flex: 0 0 auto !important;
  width: 100% !important;
  min-width: 0 !important;
  align-items: stretch !important;
  padding: 5px 0 !important;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch > .tree-node,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch > .tree-node,
.tree-branch .tree-branch > .tree-branches > .tree-branch > .tree-node,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch > .tree-node {
  max-width: none !important;
  width: 100% !important;
  text-align: start !important;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch > .tree-node .tree-note,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch > .tree-node .tree-note,
.tree-branch .tree-branch > .tree-branches > .tree-branch > .tree-node .tree-note,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch > .tree-node .tree-note {
  text-align: start !important;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch::before,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch::before,
.tree-branch .tree-branch > .tree-branches > .tree-branch::before,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch::before {
  top: 22px;
  inset-inline-start: -18px;
  inset-inline-end: auto;
  width: 18px;
  height: 1.5px;
  transform: none;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch::after,
.tree-branch .tree-branch > .tree-branches > .tree-branch::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch::after {
  display: block !important;
  top: 0;
  bottom: 0;
  inset-inline-start: -18px;
  inset-inline-end: auto;
  width: 1.5px;
  height: auto;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch:first-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch:first-child::after,
.tree-branch .tree-branch > .tree-branches > .tree-branch:first-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch:first-child::after {
  top: -10px;
  inset-inline-start: -18px;
  inset-inline-end: auto;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch:last-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch:last-child::after,
.tree-branch .tree-branch > .tree-branches > .tree-branch:last-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch:last-child::after {
  bottom: auto;
  height: 23.5px;
  inset-inline-start: -18px;
  inset-inline-end: auto;
}
.tree-branch > .tree-branches:has(> .tree-branch:nth-child(3)) > .tree-branch:only-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(3)) .tree-branch > .tree-branches > .tree-branch:only-child::after,
.tree-branch .tree-branch > .tree-branches > .tree-branch:only-child::after,
.note-tree > .tree-branches:has(> .tree-branch:nth-child(5)) > .tree-branch:only-child::after {
  top: -10px;
  height: 33.5px;
}
.note-chain {
  display: flex; flex-direction: column; align-items: center; gap: 4px;
  margin: 16px 0; padding: 12px; border: 1px solid var(--line); border-radius: 7px; background: #fbfaf6;
  break-inside: avoid; page-break-inside: avoid;
}
.chain-step { padding: 5px 16px; border: 1px solid var(--line-s); border-radius: 6px; background: #fff; font-family: var(--font-ar-sans); font-weight: 700; }
.comp-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; break-inside: avoid; page-break-inside: avoid; }
.comp-col { padding: 10px 14px; border: 1px solid var(--line); border-radius: 7px; background: #fbfaf6; }
.comp-head { padding-bottom: 6px; margin-bottom: 8px; border-bottom: 1px solid var(--line); color: var(--crimson); font-family: var(--font-ar-sans); }
.note-annotation {
  margin: 16px 0; padding: 12px; border: 1px solid var(--line); border-radius: 7px; background: #fbfaf6;
  text-align: center !important; break-inside: avoid; page-break-inside: avoid;
}
.ann-expr { display: inline-block; margin-bottom: 10px; padding: 4px 16px; border-bottom: 2px solid var(--crimson); font-size: 1.4rem; font-weight: 700; }
.ann-parts { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }
.ann-part { padding: 5px 10px; border: 1px solid var(--line-s); border-radius: 6px; background: #fff; font-family: var(--font-ar-sans); font-size: .86rem; }
.note-cover-page {
  min-height: 225mm;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 10px;
  border: 1.5px solid var(--line-s);
  border-radius: 6px;
  background: #ffffff;
  break-after: page;
  page-break-after: always;
}
.cover-frame {
  width: 100%;
  padding: 24mm 14mm;
  border: 1px solid var(--line);
  border-radius: 4px;
  text-align: center !important;
}
.cover-basmalah { margin: 0 0 22px; font-size: 1.2rem; color: var(--muted); text-align: center !important; }
.cover-kicker { margin: 0 0 22px; font-family: var(--font-ar-sans); font-size: .74rem; font-weight: 700; letter-spacing: .14em; color: var(--muted); text-align: center !important; }
.cover-title-block { margin: 6px 0 30px; text-align: center !important; }
.cover-book-pill {
  display: inline-block; margin: 0 auto 14px; padding: 3px 16px;
  border: 1px solid var(--line-s); border-radius: 999px;
  font-family: var(--font-ar-sans); font-size: .86rem; font-weight: 700; color: var(--muted);
}
.cover-book-pill[data-empty="true"], .cover-book-pill:empty { display: none !important; }
.cover-topic {
  display: inline-block; margin: 0 auto; padding: 0 18px 12px;
  color: var(--crimson); font-family: var(--font-ar-sans);
  font-size: 2.2rem; font-weight: 700; line-height: 1.4;
  border-bottom: 3px double var(--crimson); text-align: center !important;
}
.cover-meta-grid {
  max-width: 540px; margin: 0 auto 28px; padding: 14px 18px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--surf); text-align: start;
}
.cover-meta-row {
  display: grid; grid-template-columns: 128px minmax(0, 1fr); gap: 12px;
  align-items: baseline; padding: 8px 0; border-bottom: 1px dashed var(--line);
}
.cover-meta-row:last-child { border-bottom: 0; }
.cover-meta-row[data-empty="true"] { display: none !important; }
.cover-meta-label { margin: 0; font-family: var(--font-ar-sans); font-size: .86rem; font-weight: 700; color: var(--muted); }
.cover-meta-val { margin: 0; font-size: 1.12rem; font-weight: 600; color: var(--ink); }
.cover-dua-box {
  max-width: 540px; margin: 0 auto; padding: 14px 20px;
  border: 1px solid var(--crimson-b); border-inline-start: 3px solid var(--crimson);
  border-radius: 6px; background: var(--crimson-bg); text-align: center !important;
}
.cover-dua-box[data-empty="true"] { display: none !important; }
.cover-dua-label { display: block; margin-bottom: 4px; font-family: var(--font-ar-sans); font-size: .78rem; font-weight: 700; color: var(--muted); }
.cover-dua-text { margin: 0; color: var(--crimson); font-size: 1.16rem; font-weight: 700; line-height: 1.9; text-align: center !important; }
.note-figure {
  margin: 16px 0;
  padding: 10px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surf);
  text-align: center !important;
  break-inside: avoid;
  page-break-inside: avoid;
}
.note-figure img {
  display: block;
  max-width: 100%;
  max-height: 145mm;
  margin: 0 auto;
  border-radius: 5px;
  border: 1px solid var(--line);
}
.note-figure figcaption {
  margin-top: 8px;
  color: var(--muted);
  font-family: var(--font-ar-sans);
  font-size: .86rem;
  font-weight: 600;
  text-align: center !important;
}

/* Combined Series Book PDF (Table of Contents + Chapters) */
.book-toc-page {
  break-before: page;
  page-break-before: always;
  break-after: page;
  page-break-after: always;
  padding: 10mm 6mm;
}
.book-toc-header {
  text-align: center !important;
  margin-bottom: 22px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--line);
}
.book-toc-title {
  display: inline-block;
  margin: 0;
  padding: 0 18px 10px;
  color: var(--crimson);
  font-family: var(--font-ar-sans);
  font-size: 1.85rem;
  font-weight: 700;
  border-bottom: 3px double var(--crimson);
  text-align: center !important;
}
.book-toc-sub {
  margin: 10px 0 0;
  color: var(--muted);
  font-family: var(--font-ar-sans);
  font-size: .9rem;
  text-align: center !important;
}
.book-toc-list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.book-toc-item {
  margin: 0;
  border-bottom: 1px dashed var(--line);
}
.book-toc-item a {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 6px;
  color: var(--ink);
  text-decoration: none;
  font-family: var(--font-ar-sans);
  font-size: 1.02rem;
  font-weight: 600;
}
.book-toc-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 28px;
  height: 24px;
  padding: 0 6px;
  border: 1px solid var(--crimson-b);
  border-radius: 6px;
  background: var(--crimson-bg);
  color: var(--crimson);
  font-size: .8rem;
  font-weight: 800;
  flex: 0 0 auto;
}
.book-toc-name {
  flex: 1;
}
.book-toc-page-ref::after {
  content: target-counter(attr(href), page);
  color: var(--muted);
  font-size: .88rem;
  font-weight: 700;
}
.book-chapter {
  break-before: page;
  page-break-before: always;
}
.book-chapter-banner {
  text-align: center !important;
  margin-bottom: 8px;
}
.book-chapter-pill {
  display: inline-block;
  padding: 2px 14px;
  border: 1px solid var(--line-s);
  border-radius: 999px;
  background: var(--surf);
  color: var(--muted);
  font-family: var(--font-ar-sans);
  font-size: .8rem;
  font-weight: 700;
}
"""


def find_chrome_binary() -> str:
    configured = str(settings.chrome_path or "").strip()
    if configured and Path(configured).exists():
        return configured
    for mac_path in _MAC_CHROME_CANDIDATES:
        if Path(mac_path).exists():
            return mac_path
    for cmd in _CLI_CHROME_CANDIDATES:
        found = shutil.which(cmd)
        if found:
            return found
    return ""


def _weasyprint_available() -> bool:
    try:
        import weasyprint  # noqa: F401

        return True
    except Exception:
        return False


def pdf_engine_status() -> dict[str, Any]:
    chrome = find_chrome_binary()
    if chrome:
        return {"ready": True, "engine": "chrome", "path": chrome}
    if _weasyprint_available():
        return {"ready": True, "engine": "weasyprint", "path": "weasyprint"}
    return {"ready": False, "engine": "none", "path": ""}


def build_printable_html(
    html_body: str,
    *,
    title: str,
    output_language: str = "ar",
    source_language: str = "ar",
) -> str:
    out_l = str(output_language or "ar").strip().lower()
    src_l = str(source_language or "ar").strip().lower()
    is_en = out_l == "en" or (out_l == "same" and src_l == "en")
    lang = "en" if is_en else "ar"
    direction = "ltr" if is_en else "rtl"
    body = str(html_body or "").strip()
    if "note-hero" not in body and "note-cover-page" not in body:
        body = (
            f'<div class="note-document" dir="{direction}" lang="{lang}">'
            f'<header class="note-hero"><h1 class="note-title-double">{html.escape(title)}</h1></header>'
            f"{body}</div>"
        )
    return (
        f'<!doctype html><html lang="{lang}" dir="{direction}">'
        f'<head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{_PRINT_CSS}</style></head>"
        f'<body dir="{direction}" lang="{lang}"><main class="print-page">{body}</main></body></html>'
    )


def _render_via_chrome(chrome_bin: str, html_file: Path, out_pdf: Path, *, timeout: int = 90) -> None:
    file_url = html_file.resolve().as_uri()
    last_err = ""
    for headless_flag in ("--headless=new", "--headless"):
        cmd = [
            chrome_bin,
            headless_flag,
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            file_url,
        ]
        if os.name != "nt":
            cmd.insert(2, "--no-sandbox")
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0 and out_pdf.exists() and out_pdf.stat().st_size > 200:
                return
            last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
        except subprocess.TimeoutExpired:
            last_err = f"Headless browser timed out after {timeout}s"
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"Headless Chrome PDF export failed: {last_err}")


def _render_via_weasyprint(full_html: str, out_pdf: Path) -> None:
    import weasyprint

    weasyprint.HTML(string=full_html).write_pdf(str(out_pdf))


def render_document_pdf(
    html_body: str,
    *,
    title: str,
    output_path: Path,
    output_language: str = "ar",
    source_language: str = "ar",
) -> Path:
    """Render Tadween notes HTML into a clean, print-ready Arabic/English PDF on disk."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_html = build_printable_html(
        html_body,
        title=title,
        output_language=output_language,
        source_language=source_language,
    )

    chrome_bin = find_chrome_binary()
    with _PDF_RENDER_LOCK:
        with tempfile.TemporaryDirectory(prefix="tadween-pdf-") as tmp_dir:
            tmp_dir_p = Path(tmp_dir)
            tmp_html = tmp_dir_p / "notes.html"
            tmp_pdf = tmp_dir_p / "notes.pdf"
            tmp_html.write_text(full_html, encoding="utf-8")

            if chrome_bin:
                _render_via_chrome(chrome_bin, tmp_html, tmp_pdf)
            elif _weasyprint_available():
                _render_via_weasyprint(full_html, tmp_pdf)
            else:
                raise RuntimeError(
                    "No headless PDF engine found. Install Google Chrome (or set TADWEEN_CHROME_PATH in .env) "
                    "or install weasyprint."
                )

            if not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
                raise RuntimeError("PDF renderer produced an empty file.")
            os.replace(tmp_pdf, output_path)

    print(f"[Tadween PDF] Generated {output_path} ({output_path.stat().st_size:,} bytes)", flush=True)
    return output_path


def render_combined_book_pdf(
    *,
    series_title: str,
    cover_html: str,
    chapters: list[dict[str, Any]],
    output_path: Path,
    output_language: str = "ar",
    source_language: str = "ar",
) -> Path:
    """Compile a full series of lessons into a single print-ready Book PDF with Cover, TOC, and continuous page numbers."""
    out_l = str(output_language or "ar").strip().lower()
    src_l = str(source_language or "ar").strip().lower()
    is_en = out_l == "en" or (out_l == "same" and src_l == "en")
    lang = "en" if is_en else "ar"
    direction = "ltr" if is_en else "rtl"
    toc_heading = "Table of Contents" if is_en else "فهرس الدروس"
    toc_sub = (
        f"{len(chapters)} {'Lecture' if len(chapters) == 1 else 'Lectures'}"
        if is_en
        else f"يشتمل على {len(chapters)} درسًا"
    )
    width = max(2, len(str(max(1, len(chapters)))))

    toc_rows: list[str] = []
    chapter_blocks: list[str] = []
    for idx, ch in enumerate(chapters, start=1):
        seq = int(ch.get("order_index") or idx)
        seq_str = str(seq).zfill(width)
        ch_id = f"book-chapter-{seq_str}"
        ch_title = str(ch.get("lesson_title") or f"Lesson {seq}").strip()
        ch_body = str(ch.get("body_html") or "").strip()
        ch_label = f"Lecture {seq_str}" if is_en else f"الدرس {seq_str}"

        toc_rows.append(
            f'<li class="book-toc-item">'
            f'<a class="book-toc-page-ref" href="#{ch_id}">'
            f'<span class="book-toc-num">{html.escape(seq_str)}</span>'
            f'<span class="book-toc-name">{html.escape(ch_title)}</span>'
            f'</a></li>'
        )
        chapter_blocks.append(
            f'<article id="{ch_id}" class="book-chapter" dir="{direction}" lang="{lang}">'
            f'<div class="book-chapter-banner"><span class="book-chapter-pill">{html.escape(ch_label)}</span></div>'
            f'{ch_body}'
            f'</article>'
        )

    toc_html = (
        f'<section class="book-toc-page" dir="{direction}" lang="{lang}">'
        f'<header class="book-toc-header">'
        f'<h2 class="book-toc-title">{html.escape(toc_heading)}</h2>'
        f'<p class="book-toc-sub">{html.escape(toc_sub)}</p>'
        f'</header>'
        f'<ul class="book-toc-list">{"".join(toc_rows)}</ul>'
        f'</section>'
    )

    combined_body = f"{cover_html}{toc_html}{''.join(chapter_blocks)}"
    return render_document_pdf(
        combined_body,
        title=series_title,
        output_path=output_path,
        output_language=output_language,
        source_language=source_language,
    )
