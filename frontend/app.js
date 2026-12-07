const state = {
  route: "home",
  pipeline: localStorage.getItem("tadween.pipeline") || "cloud",
  health: null,
  projects: [],
  currentProject: null,
  transcript: [],
  document: null,
  activeSourceId: null,
  projectFiles: [],
  sourceFiles: [],
  uploadInProgress: false,
  pollTimer: null,
  saveTimer: null,
  lastSavedHtml: "",
  lastSavedTitle: "",
  currentMobilePane: "sources",
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const els = {
  homeView: $("#homeView"),
  studioView: $("#studioView"),
  contextLabel: $("#contextLabel"),
  globalPipelineSwitch: $("#globalPipelineSwitch"),
  projectPipelineSwitch: $("#projectPipelineSwitch"),
  projectsGrid: $("#projectsGrid"),
  emptyProjects: $("#emptyProjects"),
  projectSearch: $("#projectSearch"),
  projectModalBackdrop: $("#projectModalBackdrop"),
  projectForm: $("#projectForm"),
  newProjectTitle: $("#newProjectTitle"),
  newNotesStyle: $("#newNotesStyle"),
  newSourceLanguage: $("#newSourceLanguage"),
  newOutputLanguage: $("#newOutputLanguage"),
  modalFileInput: $("#modalFileInput"),
  selectedFilesList: $("#selectedFilesList"),
  addSourceBackdrop: $("#addSourceBackdrop"),
  sourceFileInput: $("#sourceFileInput"),
  sourceFilesList: $("#sourceFilesList"),
  statusBackdrop: $("#statusBackdrop"),
  statusDetails: $("#statusDetails"),
  systemOrb: $("#systemOrb"),
  systemStatusLabel: $("#systemStatusLabel"),
  cloudReadyLabel: $("#cloudReadyLabel"),
  whisperReadyLabel: $("#whisperReadyLabel"),
  ollamaReadyLabel: $("#ollamaReadyLabel"),
  projectTitleInput: $("#projectTitleInput"),
  studioSourceMeta: $("#studioSourceMeta"),
  studioSaveState: $("#studioSaveState"),
  sourceSelector: $("#sourceSelector"),
  mediaStage: $("#mediaStage"),
  transcriptList: $("#transcriptList"),
  transcriptSearch: $("#transcriptSearch"),
  segmentCount: $("#segmentCount"),
  noteEditor: $("#noteEditor"),
  documentTitle: $("#documentTitle"),
  notesStyleSelect: $("#notesStyleSelect"),
  sourceLanguageSelect: $("#sourceLanguageSelect"),
  outputLanguageSelect: $("#outputLanguageSelect"),
  languageHintsInput: $("#languageHintsInput"),
  keywordsInput: $("#keywordsInput"),
  activeJobCard: $("#activeJobCard"),
  jobStage: $("#jobStage"),
  jobMessage: $("#jobMessage"),
  jobPercent: $("#jobPercent"),
  jobProgress: $("#jobProgress"),
  pipelineCardTitle: $("#pipelineCardTitle"),
  pipelineCardCopy: $("#pipelineCardCopy"),
  modelStack: $("#modelStack"),
  projectCost: $("#projectCost"),
  exportMenu: $("#exportMenu"),
  toast: $("#toast"),
};

const STYLE_LABELS = {
  detailed: "ملاحظات مفصلة", concise: "ملخص موجز", academic: "ملاحظات أكاديمية",
  revision: "ملاحظات للمراجعة", faithful: "تنظيف أمين",
};
const SOURCE_LANGUAGE_LABELS = {
  ar: "العربية", "ar-en": "العربية + الإنجليزية", "ar-ur": "العربية + الأردية", en: "الإنجليزية", auto: "اكتشاف تلقائي",
};
const OUTPUT_LANGUAGE_LABELS = {
  ar: "العربية", "ar-en": "العربية مع شرح إنجليزي", "ar-ur": "العربية مع شرح أردي", en: "الإنجليزية", same: "مثل لغة المصدر",
};
const REWRITE_INSTRUCTIONS = {
  clarify: "وضّح هذا النص واجعله أسهل فهمًا من غير حذف أي معلومة يسندها المصدر.",
  condense: "اختصر هذا النص مع الحفاظ على معناه الأساسي وتفاصيله المدعومة بالمصدر.",
  expand: "وسّع هذا النص إلى شرح أوفى باستخدام الأفكار الموجودة فيه فقط، من غير إضافة معلومات خارجية.",
  bullets: "حوّل هذا النص إلى نقاط عربية موجزة ومنظمة.",
  polish: "حسّن الصياغة العربية والتدفق والأسلوب من غير تغيير المعنى أو إضافة معلومات.",
  tashkeel: "أضف التشكيل العربي الدقيق إلى النص مع الحفاظ على الكلمات والترتيب وعلامات الترقيم، ولا تخمّن مواضع غير واضحة.",
  removeTashkeel: "أزل جميع الحركات والتشكيل والتطويل من النص العربي من غير تغيير الحروف أو الكلمات.",
  grammar: "قدّم تحليلًا نحويًا وصرفيًا موجزًا للنص، مع بيان الوظائف الإعرابية والجذور والأوزان عند وضوحها، ولا تخمّن ما لا يدعمه النص.",
  fawaid: "استخرج الفوائد والأفكار المحورية من النص في نقاط موجزة، ملتزمًا بما ورد فيه فقط.",
  translateEn: "ترجم النص إلى الإنجليزية ترجمة دقيقة، مع إبقاء الاقتباسات العربية الأصلية بجانب الترجمة.",
  translateUr: "ترجم النص إلى الأردية ترجمة دقيقة، مع إبقاء الاقتباسات العربية الأصلية بجانب الترجمة.",
};

function hintsForSourceLanguage(value) {
  return ({ ar: "ar", "ar-en": "ar,en", "ar-ur": "ar,ur", en: "en", auto: "" })[value] ?? "ar";
}

function isRtlOutput(project = state.currentProject) {
  const output = String(project?.output_language || "ar");
  if (output === "en") return false;
  if (output === "same" && project?.source_language === "en") return false;
  return true;
}

function applyProjectDirection(project = state.currentProject) {
  const rtl = isRtlOutput(project);
  const dir = rtl ? "rtl" : "ltr";
  const lang = rtl ? "ar" : "en";
  [els.noteEditor, els.documentTitle].forEach((element) => {
    if (!element) return;
    element.dir = dir;
    element.lang = lang;
  });
  document.querySelector(".document-sheet")?.setAttribute("dir", dir);
  document.querySelector(".document-sheet")?.setAttribute("lang", lang);
  document.body.classList.toggle("project-output-ltr", !rtl);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function formatBytes(bytes) {
  const value = Number(bytes || 0);
  if (!value) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(units.length - 1, Math.floor(Math.log(value) / Math.log(1024)));
  const amount = value / (1024 ** index);
  return `${amount >= 10 || index === 0 ? amount.toFixed(0) : amount.toFixed(1)} ${units[index]}`;
}

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds || 0)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return hours ? `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}` : `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function showToast(message, kind = "info", duration = 3200) {
  els.toast.textContent = message;
  els.toast.className = `toast show ${kind}`;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { els.toast.className = "toast"; }, duration);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      ...(options.body && !(options.body instanceof Blob) && !(options.body instanceof ArrayBuffer) ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    },
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const detail = typeof payload.detail === "string" ? payload.detail : (payload.detail?.message || payload.message || `فشل الطلب (${response.status})`);
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response.text();
}

function setPipeline(pipeline, { project = false } = {}) {
  state.pipeline = pipeline;
  localStorage.setItem("tadween.pipeline", pipeline);
  [els.globalPipelineSwitch, els.projectPipelineSwitch].forEach((switcher) => {
    if (!switcher) return;
    $$('[data-pipeline]', switcher).forEach((button) => button.classList.toggle("is-active", button.dataset.pipeline === pipeline));
  });
  if (project && state.currentProject && state.currentProject.pipeline !== pipeline) {
    updateProject({ pipeline }).catch((error) => showToast(error.message, "error"));
  }
  renderPipelineCard();
}

function setRoute(route) {
  state.route = route;
  const studioAllowed = Boolean(state.currentProject);
  if (route === "studio" && !studioAllowed) route = "home";
  state.route = route;
  document.body.classList.toggle("studio-route", route === "studio");
  els.homeView.classList.toggle("is-hidden", route !== "home");
  els.studioView.classList.toggle("is-hidden", route !== "studio");
  $$('[data-route]').forEach((button) => button.classList.toggle("is-active", button.dataset.route === route));
  $("#dockStudioBtn").disabled = !studioAllowed;
  els.contextLabel.textContent = route === "studio" && state.currentProject ? state.currentProject.title : "مساحة عمل محلية";
  if (route === "studio") startPolling(); else stopPolling();
}

async function refreshHealth() {
  try {
    state.health = await api("/api/health");
    renderHealth();
  } catch (error) {
    state.health = null;
    els.systemStatusLabel.textContent = "الخادم غير متصل";
    els.systemOrb.classList.remove("ready");
    showToast(error.message, "error");
  }
}

function modelReady(models = [], expected = "") {
  const lower = expected.toLowerCase();
  return models.some((model) => String(model).toLowerCase().includes(lower));
}

function renderHealth() {
  const h = state.health;
  if (!h) return;
  const localReady = h.local.ffmpegReady && h.local.whisperInstalled && h.local.ollamaReachable;
  const cloudReady = h.cloud.ready;
  els.systemOrb.classList.toggle("ready", cloudReady || localReady);
  els.systemStatusLabel.textContent = cloudReady || localReady ? "جاهز" : "يحتاج إلى إعداد";
  els.cloudReadyLabel.textContent = cloudReady ? `${h.cloud.transcriptionModel} · مهيأ` : "أضف مفتاح API في ملف .env";
  els.whisperReadyLabel.textContent = h.local.ffmpegReady && h.local.whisperInstalled ? `${h.local.whisperModel} · متاح` : "ثبّت FFmpeg وFaster-Whisper";
  els.ollamaReadyLabel.textContent = h.local.ollamaReachable ? `${h.local.ollamaModels.length} نموذج محلي` : "شغّل Ollama";

  const statusRows = [
    { icon: "✦", title: "المسار السحابي الدقيق", copy: cloudReady ? `${h.cloud.transcriptionModel}، ${h.cloud.visionModel}، ${h.cloud.notesModel}` : "مفتاح OPENAI_API_KEY غير موجود", ready: cloudReady },
    { icon: "⌁", title: "معالجة الصوت محليًا", copy: h.local.ffmpegReady && h.local.whisperInstalled ? `${h.local.whisperModel} متاح` : "FFmpeg أو Faster-Whisper غير مثبت", ready: h.local.ffmpegReady && h.local.whisperInstalled },
    { icon: "◫", title: "قراءة الخط محليًا", copy: h.local.ollamaReachable ? `${h.local.visionModel} عبر Ollama` : "Ollama غير متاح", ready: h.local.ollamaReachable && modelReady(h.local.ollamaModels, h.local.visionModel) },
    { icon: "ت", title: "صياغة الملاحظات محليًا", copy: h.local.ollamaReachable ? `${h.local.notesModel} عبر Ollama` : "Ollama غير متاح", ready: h.local.ollamaReachable && modelReady(h.local.ollamaModels, h.local.notesModel) },
  ];
  els.statusDetails.innerHTML = statusRows.map((row) => `
    <article class="status-row">
      <span class="status-row-icon">${row.icon}</span>
      <div><strong>${escapeHtml(row.title)}</strong><small>${escapeHtml(row.copy)}</small></div>
      <span class="status-pill ${row.ready ? "ready" : ""}">${row.ready ? "جاهز" : "إعداد"}</span>
    </article>`).join("");
  renderPipelineCard();
}

async function refreshProjects() {
  state.projects = await api("/api/projects");
  renderProjects();
}

function renderProjects() {
  const query = els.projectSearch.value.trim().toLowerCase();
  const projects = state.projects.filter((project) => !query || project.title.toLowerCase().includes(query));
  els.emptyProjects.hidden = projects.length > 0;
  els.projectsGrid.innerHTML = projects.map((project) => {
    const progress = Math.round(Number(project.latest_job_progress || (project.status === "ready" ? 1 : 0)) * 100);
    const sources = Number(project.source_count || 0);
    const segments = Number(project.segment_count || 0);
    const status = project.latest_job_status === "running" ? "جارٍ المعالجة" : (project.status === "ready" ? "جاهز" : project.status === "draft" ? "مسودة" : project.status || "مسودة");
    const sourceCopy = sources ? `${sources} مصدر · ${segments} مقطع تفريغ` : "بانتظار أول مصدر.";
    return `
      <article class="project-card" data-project-id="${project.id}" tabindex="0" dir="auto">
        <div class="project-card-top">
          <span class="pipeline-tag ${project.pipeline === "local" ? "local" : ""}">${project.pipeline === "local" ? "محلي" : "دقة"}</span>
          <span class="project-status"><i></i>${escapeHtml(status)}</span>
        </div>
        <h3>${escapeHtml(project.title)}</h3>
        <p>${sourceCopy}</p>
        <footer class="project-card-footer">
          <div class="project-metrics"><span>${STYLE_LABELS[project.notes_style] || project.notes_style}</span><span>${OUTPUT_LANGUAGE_LABELS[project.output_language] || "العربية"}</span><span>$${Number(project.estimated_cost_usd || 0).toFixed(2)}</span></div>
          <div class="project-progress"><i style="--progress:${progress}%"></i></div>
        </footer>
      </article>`;
  }).join("");
  $$('[data-project-id]', els.projectsGrid).forEach((card) => {
    const open = () => openProject(card.dataset.projectId);
    card.addEventListener("click", open);
    card.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); } });
  });
}

async function openProject(projectId) {
  state.currentProject = await api(`/api/projects/${projectId}`);
  state.pipeline = state.currentProject.pipeline;
  setPipeline(state.pipeline);
  await loadProjectData();
  setRoute("studio");
  renderStudio();
}

async function loadProjectData() {
  if (!state.currentProject) return;
  const projectId = state.currentProject.id;
  const [project, transcript, document] = await Promise.all([
    api(`/api/projects/${projectId}`),
    api(`/api/projects/${projectId}/transcript`),
    api(`/api/projects/${projectId}/document`),
  ]);
  state.currentProject = project;
  state.transcript = transcript;
  state.document = document;
  if (!state.activeSourceId || !project.sources.some((source) => source.id === state.activeSourceId)) {
    state.activeSourceId = project.sources[0]?.id || null;
  }
}

function renderStudio() {
  const project = state.currentProject;
  if (!project) return;
  els.projectTitleInput.value = project.title;
  els.studioSourceMeta.textContent = `${project.sources.length} مصدر · ${state.transcript.length} مقطع`;
  els.notesStyleSelect.value = project.notes_style;
  els.sourceLanguageSelect.value = project.source_language || "ar";
  els.outputLanguageSelect.value = project.output_language || "ar";
  els.languageHintsInput.value = project.language_hints || hintsForSourceLanguage(project.source_language || "ar");
  els.keywordsInput.value = project.keywords || "";
  els.documentTitle.value = state.document?.title || project.title;
  els.noteEditor.innerHTML = state.document?.html || "";
  state.lastSavedHtml = els.noteEditor.innerHTML;
  state.lastSavedTitle = els.documentTitle.value;
  els.projectCost.textContent = `$${Number(project.usage?.estimated_cost_usd || 0).toFixed(2)}`;
  applyProjectDirection(project);
  setPipeline(project.pipeline);
  renderSources();
  renderTranscript();
  renderPipelineCard();
  renderJob();
  setMobilePane(state.currentMobilePane);
  bindTimestampLinks();
}

function renderSources() {
  const project = state.currentProject;
  if (!project) return;
  els.sourceSelector.innerHTML = project.sources.map((source) => `<button class="source-pill ${source.id === state.activeSourceId ? "is-active" : ""}" data-source-id="${source.id}" dir="auto">${escapeHtml(source.original_name)}</button>`).join("");
  $$('[data-source-id]', els.sourceSelector).forEach((button) => button.addEventListener("click", () => {
    state.activeSourceId = button.dataset.sourceId;
    renderSources();
    renderTranscript();
  }));
  const source = project.sources.find((item) => item.id === state.activeSourceId);
  if (!source) {
    els.mediaStage.innerHTML = '<div class="media-empty"><span>+</span><p>أضف تسجيلًا أو صفحة مكتوبة بخط اليد</p></div>';
    return;
  }
  const url = `/api/sources/${source.id}/media`;
  if (source.kind === "video") {
    els.mediaStage.innerHTML = `<video id="sourceMedia" controls preload="metadata" src="${url}"></video>`;
  } else if (source.kind === "audio") {
    els.mediaStage.innerHTML = `<audio id="sourceMedia" controls preload="metadata" src="${url}"></audio>`;
  } else {
    els.mediaStage.innerHTML = `<img id="sourceImage" src="${url}" alt="${escapeHtml(source.original_name)}" />`;
  }
}

function transcriptMatches(segment, query) {
  if (!query) return true;
  return String(segment.text || "").toLowerCase().includes(query.toLowerCase());
}

function renderTranscript() {
  const query = els.transcriptSearch.value.trim();
  const list = state.transcript.filter((segment) => (!state.activeSourceId || segment.source_id === state.activeSourceId) && transcriptMatches(segment, query));
  els.segmentCount.textContent = `${list.length} مقطع`;
  if (!list.length) {
    const message = state.currentProject?.jobs.some((job) => ["queued", "running"].includes(job.status)) ? "جارٍ إعداد التفريغ…" : "لا يوجد نص مستخرج بعد.";
    els.transcriptList.innerHTML = `<div class="media-empty"><p>${message}</p></div>`;
    return;
  }
  els.transcriptList.innerHTML = list.map((segment) => `
    <article class="transcript-segment" data-segment-id="${segment.id}" data-start="${segment.start_seconds}">
      <span class="segment-time" dir="ltr">${formatTime(segment.start_seconds)}</span>
      <div class="segment-text" dir="auto" lang="${segment.language || "ar"}">${escapeHtml(segment.text)}</div>
    </article>`).join("");
  $$('[data-segment-id]', els.transcriptList).forEach((card) => {
    card.addEventListener("click", () => seekTo(Number(card.dataset.start || 0)));
    card.addEventListener("dblclick", (event) => { event.stopPropagation(); startSegmentEdit(card.dataset.segmentId); });
  });
}

function startSegmentEdit(segmentId) {
  const segment = state.transcript.find((item) => item.id === segmentId);
  const card = $(`[data-segment-id="${segmentId}"]`, els.transcriptList);
  if (!segment || !card) return;
  card.innerHTML = `<textarea class="segment-edit" dir="auto">${escapeHtml(segment.text)}</textarea><div class="segment-edit-actions"><button data-cancel>إلغاء</button><button data-save>حفظ التصحيح</button></div>`;
  const textarea = $("textarea", card);
  textarea.focus();
  $("[data-cancel]", card).addEventListener("click", (event) => { event.stopPropagation(); renderTranscript(); });
  $("[data-save]", card).addEventListener("click", async (event) => {
    event.stopPropagation();
    try {
      const updated = await api(`/api/segments/${segmentId}`, { method: "PATCH", body: JSON.stringify({ text: textarea.value }) });
      segment.text = updated.text;
      renderTranscript();
      showToast("حُفظ تصحيح التفريغ.");
    } catch (error) { showToast(error.message, "error"); }
  });
}

function seekTo(secondsOrStamp) {
  let seconds = Number(secondsOrStamp);
  if (!Number.isFinite(seconds) && typeof secondsOrStamp === "string") {
    const parts = secondsOrStamp.split(":").map(Number);
    if (parts.every(Number.isFinite)) seconds = parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
  }
  const mediaElement = $("#sourceMedia");
  if (!mediaElement || !Number.isFinite(seconds)) return;
  mediaElement.currentTime = Math.max(0, seconds);
  mediaElement.play().catch(() => {});
}

function bindTimestampLinks() {
  $$(".timestamp-link", els.noteEditor).forEach((button) => button.addEventListener("click", (event) => {
    event.preventDefault();
    seekTo(button.dataset.start || button.textContent.trim());
  }));
}

function currentJob() {
  const jobs = state.currentProject?.jobs || [];
  return jobs.find((job) => ["queued", "running"].includes(job.status)) || null;
}

function renderJob() {
  const job = currentJob();
  els.activeJobCard.hidden = !job;
  if (!job) return;
  const progress = Math.round(Number(job.progress || 0) * 100);
  els.jobStage.textContent = job.stage || job.status || "جارٍ المعالجة";
  els.jobMessage.textContent = job.message || "تعمل المعالجة في الخلفية";
  els.jobPercent.textContent = `${progress}%`;
  els.jobProgress.style.width = `${progress}%`;
}

function renderPipelineCard() {
  const h = state.health;
  if (!h) return;
  const cloud = state.pipeline === "cloud";
  els.pipelineCardTitle.textContent = cloud ? "المسار السحابي الدقيق" : "محلي فقط";
  els.pipelineCardCopy.textContent = cloud
    ? "تفريغ عالي الدقة، وقراءة للصفحات المكتوبة بخط اليد، وصياغة عربية منظّمة للملاحظات."
    : "تبقى المصادر على جهازك. قد يتطلب تنزيل النماذج أول مرة اتصالًا بالإنترنت.";
  const models = cloud
    ? [["الصوت", h.cloud.transcriptionModel], ["الخط اليدوي", h.cloud.visionModel], ["الملاحظات", h.cloud.notesModel]]
    : [["الصوت", h.local.whisperModel], ["الخط اليدوي", h.local.visionModel], ["الملاحظات", h.local.notesModel]];
  els.modelStack.innerHTML = models.map(([label, model]) => `<div class="model-row"><span>${label}</span><strong>${escapeHtml(model)}</strong></div>`).join("");
}

async function updateProject(patch) {
  if (!state.currentProject) return;
  state.currentProject = await api(`/api/projects/${state.currentProject.id}`, { method: "PATCH", body: JSON.stringify(patch) });
  state.pipeline = state.currentProject.pipeline;
  setPipeline(state.pipeline);
  renderStudio();
  await refreshProjects();
}

async function saveDocument({ silent = false } = {}) {
  if (!state.currentProject) return;
  const html = els.noteEditor.innerHTML;
  const title = els.documentTitle.value.trim() || state.currentProject.title;
  if (html === state.lastSavedHtml && title === state.lastSavedTitle) return;
  els.studioSaveState.textContent = "جارٍ الحفظ…";
  try {
    const document = await api(`/api/projects/${state.currentProject.id}/document`, {
      method: "PUT",
      body: JSON.stringify({ title, html, plain_text: els.noteEditor.innerText, outline: buildOutline() }),
    });
    state.document = document;
    state.lastSavedHtml = html;
    state.lastSavedTitle = title;
    els.studioSaveState.textContent = "محفوظ";
    if (!silent) showToast("حُفظت الملاحظات.");
  } catch (error) {
    els.studioSaveState.textContent = "فشل الحفظ";
    showToast(error.message, "error");
  }
}

function buildOutline() {
  return $$('h2, h3', els.noteEditor).map((heading, index) => {
    if (!heading.id) heading.id = `note-heading-${index + 1}`;
    return { id: heading.id, title: heading.textContent.trim(), level: heading.tagName.toLowerCase() };
  });
}

function scheduleSave() {
  els.studioSaveState.textContent = "غير محفوظ";
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => saveDocument({ silent: true }), 1200);
}

function execEditorCommand(command, value = null) {
  els.noteEditor.focus();
  document.execCommand(command, false, value);
  scheduleSave();
}

function selectionInsideEditor() {
  const selection = window.getSelection();
  if (!selection || selection.rangeCount === 0 || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  if (!els.noteEditor.contains(range.commonAncestorContainer)) return null;
  return { selection, range: range.cloneRange(), text: selection.toString() };
}

async function rewriteSelection(instruction) {
  const selected = selectionInsideEditor();
  if (!selected || !selected.text.trim()) {
    showToast("حدّد مقطعًا من الملاحظات أولًا.", "error");
    return;
  }
  const original = selected.text;
  showToast("يعمل تدوين على تحسين النص المحدد…", "info", 10000);
  try {
    const result = await api(`/api/projects/${state.currentProject.id}/rewrite`, {
      method: "POST",
      body: JSON.stringify({ text: original, instruction, pipeline: state.pipeline }),
    });
    const fragment = selected.range.createContextualFragment(result.html);
    selected.range.deleteContents();
    selected.range.insertNode(fragment);
    window.getSelection().removeAllRanges();
    scheduleSave();
    bindTimestampLinks();
    showToast("تم تحديث النص المحدد.");
  } catch (error) { showToast(error.message, "error"); }
}

async function regenerateNotes() {
  if (!state.currentProject) return;
  try {
    const job = await api(`/api/projects/${state.currentProject.id}/regenerate`, {
      method: "POST",
      body: JSON.stringify({ pipeline: state.pipeline, style: els.notesStyleSelect.value }),
    });
    state.currentProject.jobs.unshift(job);
    renderJob();
    startPolling();
    showToast("أُضيفت مهمة توليد الملاحظات إلى قائمة المعالجة.");
  } catch (error) { showToast(error.message, "error"); }
}

async function createProject(event) {
  event.preventDefault();
  if (state.uploadInProgress) return;
  const title = els.newProjectTitle.value.trim();
  if (!title) return;
  try {
    const project = await api("/api/projects", {
      method: "POST",
      body: JSON.stringify({ title, pipeline: state.pipeline, source_language: els.newSourceLanguage.value, output_language: els.newOutputLanguage.value, notes_style: els.newNotesStyle.value, language_hints: hintsForSourceLanguage(els.newSourceLanguage.value), keywords: "" }),
    });
    closeModal(els.projectModalBackdrop);
    state.currentProject = await api(`/api/projects/${project.id}`);
    await uploadFiles(state.projectFiles, project.id);
    await loadProjectData();
    renderStudio();
    setRoute("studio");
    await refreshProjects();
  } catch (error) { showToast(error.message, "error"); }
}

function kindForFile(file) {
  if (file.type.startsWith("image/")) return "image";
  if (file.type.startsWith("video/")) return "video";
  return "audio";
}

async function uploadFiles(files, projectId) {
  if (!files.length) return;
  state.uploadInProgress = true;
  const health = state.health || await api("/api/health");
  const chunkBytes = Number(health.limits.uploadChunkBytes || 8 * 1024 * 1024);
  try {
    for (let fileIndex = 0; fileIndex < files.length; fileIndex += 1) {
      const file = files[fileIndex];
      const totalChunks = Math.ceil(file.size / chunkBytes);
      const upload = await api("/api/uploads/start", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, mime_type: file.type || "application/octet-stream", size_bytes: file.size, total_chunks: totalChunks }),
      });
      for (let index = 0; index < totalChunks; index += 1) {
        const start = index * chunkBytes;
        const end = Math.min(file.size, start + chunkBytes);
        const chunk = file.slice(start, end);
        const response = await fetch(`/api/uploads/${upload.id}/chunks/${index}`, { method: "PUT", body: chunk });
        if (!response.ok) throw new Error(`فشل رفع الجزء ${index + 1}.`);
        const fileProgress = (index + 1) / totalChunks;
        const overall = (fileIndex + fileProgress) / files.length;
        showUploadProgress(`جارٍ رفع ${file.name}`, overall);
      }
      await api(`/api/uploads/${upload.id}/complete`, {
        method: "POST",
        body: JSON.stringify({ project_id: projectId, kind: kindForFile(file) }),
      });
    }
    showToast("اكتمل رفع المصدر وبدأت المعالجة.");
  } finally {
    state.uploadInProgress = false;
  }
}

function showUploadProgress(label, ratio) {
  els.toast.innerHTML = `<div class="upload-progress-toast"><span>${escapeHtml(label)} · ${Math.round(ratio * 100)}%</span><div class="upload-progress-track"><i style="width:${Math.round(ratio * 100)}%"></i></div></div>`;
  els.toast.className = "toast show";
}

function openModal(backdrop) {
  backdrop.classList.remove("is-hidden");
  backdrop.setAttribute("aria-hidden", "false");
}

function closeModal(backdrop) {
  backdrop.classList.add("is-hidden");
  backdrop.setAttribute("aria-hidden", "true");
}

function openProjectModal() {
  state.projectFiles = [];
  els.modalFileInput.value = "";
  els.selectedFilesList.innerHTML = "";
  els.newProjectTitle.value = "";
  els.newSourceLanguage.value = "ar";
  els.newOutputLanguage.value = "ar";
  $$('[data-new-pipeline]').forEach((button) => button.classList.toggle("is-active", button.dataset.newPipeline === state.pipeline));
  openModal(els.projectModalBackdrop);
  setTimeout(() => els.newProjectTitle.focus(), 80);
}

function updateFilesList(files, target) {
  target.innerHTML = files.map((file) => `<span class="selected-file">${escapeHtml(file.name)} · ${formatBytes(file.size)}</span>`).join("");
}

function startPolling() {
  if (state.pollTimer || !state.currentProject) return;
  state.pollTimer = setInterval(async () => {
    try {
      const previousJobs = JSON.stringify((state.currentProject.jobs || []).map((job) => [job.id, job.status, job.progress]));
      await loadProjectData();
      const nextJobs = JSON.stringify((state.currentProject.jobs || []).map((job) => [job.id, job.status, job.progress]));
      renderJob();
      els.studioSourceMeta.textContent = `${state.currentProject.sources.length} مصدر · ${state.transcript.length} مقطع`;
      if (previousJobs !== nextJobs) {
        renderSources();
        renderTranscript();
      }
      if (state.document?.html && state.document.html !== state.lastSavedHtml && els.studioSaveState.textContent !== "غير محفوظ") {
        els.documentTitle.value = state.document.title;
        els.noteEditor.innerHTML = state.document.html;
        state.lastSavedHtml = state.document.html;
        state.lastSavedTitle = state.document.title;
        applyProjectDirection(state.currentProject);
        bindTimestampLinks();
      }
      if (!currentJob()) {
        stopPolling();
        await refreshProjects();
      }
    } catch (error) { console.warn(error); }
  }, 1700);
}

function stopPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

function setMobilePane(pane) {
  state.currentMobilePane = pane;
  $$('[data-mobile-pane]').forEach((button) => button.classList.toggle("is-active", button.dataset.mobilePane === pane));
  $$('[data-pane]').forEach((panel) => panel.classList.toggle("is-mobile-active", panel.dataset.pane === pane));
}

function attachEvents() {
  $$('[data-route]').forEach((button) => button.addEventListener("click", () => setRoute(button.dataset.route)));
  $$('[data-pipeline]', els.globalPipelineSwitch).forEach((button) => button.addEventListener("click", () => setPipeline(button.dataset.pipeline)));
  $$('[data-pipeline]', els.projectPipelineSwitch).forEach((button) => button.addEventListener("click", () => setPipeline(button.dataset.pipeline, { project: true })));

  ["#newProjectButton", "#newProjectButtonSecondary", "#emptyCreateButton"].forEach((selector) => $(selector)?.addEventListener("click", openProjectModal));
  $("#closeProjectModal").addEventListener("click", () => closeModal(els.projectModalBackdrop));
  els.projectModalBackdrop.addEventListener("click", (event) => { if (event.target === els.projectModalBackdrop) closeModal(els.projectModalBackdrop); });
  els.projectForm.addEventListener("submit", createProject);
  $$('[data-new-pipeline]').forEach((button) => button.addEventListener("click", () => {
    setPipeline(button.dataset.newPipeline);
    $$('[data-new-pipeline]').forEach((item) => item.classList.toggle("is-active", item === button));
  }));
  els.modalFileInput.addEventListener("change", () => { state.projectFiles = [...els.modalFileInput.files]; updateFilesList(state.projectFiles, els.selectedFilesList); });

  const openSourceModal = () => { state.sourceFiles = []; els.sourceFileInput.value = ""; els.sourceFilesList.innerHTML = ""; openModal(els.addSourceBackdrop); };
  $("#addSourceButton").addEventListener("click", openSourceModal);
  $("#railAddSource").addEventListener("click", openSourceModal);
  $("#closeSourceModal").addEventListener("click", () => closeModal(els.addSourceBackdrop));
  els.sourceFileInput.addEventListener("change", () => { state.sourceFiles = [...els.sourceFileInput.files]; updateFilesList(state.sourceFiles, els.sourceFilesList); });
  $("#uploadSourcesButton").addEventListener("click", async () => {
    if (!state.currentProject || !state.sourceFiles.length) return showToast("اختر ملف مصدر واحدًا على الأقل.", "error");
    try {
      closeModal(els.addSourceBackdrop);
      await uploadFiles(state.sourceFiles, state.currentProject.id);
      await loadProjectData(); renderStudio(); startPolling();
    } catch (error) { showToast(error.message, "error"); }
  });

  $("#demoButton").addEventListener("click", async () => {
    try {
      const demo = await api("/api/demo", { method: "POST", body: JSON.stringify({ pipeline: state.pipeline }) });
      await refreshProjects();
      await openProject(demo.id);
    } catch (error) { showToast(error.message, "error"); }
  });

  $("#refreshButton").addEventListener("click", async () => { await Promise.all([refreshHealth(), refreshProjects()]); if (state.currentProject) { await loadProjectData(); renderStudio(); } });
  els.projectSearch.addEventListener("input", renderProjects);
  $("#backHomeButton").addEventListener("click", () => { saveDocument({ silent: true }); setRoute("home"); });
  els.transcriptSearch.addEventListener("input", renderTranscript);

  els.projectTitleInput.addEventListener("change", () => updateProject({ title: els.projectTitleInput.value.trim() || "مشروع بلا عنوان" }));
  els.notesStyleSelect.addEventListener("change", () => updateProject({ notes_style: els.notesStyleSelect.value }));
  els.sourceLanguageSelect.addEventListener("change", () => { els.languageHintsInput.value = hintsForSourceLanguage(els.sourceLanguageSelect.value); });
  els.outputLanguageSelect.addEventListener("change", () => {
    const preview = { ...state.currentProject, output_language: els.outputLanguageSelect.value };
    applyProjectDirection(preview);
  });
  $("#saveProjectSettingsButton").addEventListener("click", () => updateProject({ source_language: els.sourceLanguageSelect.value, output_language: els.outputLanguageSelect.value, language_hints: els.languageHintsInput.value.trim() || hintsForSourceLanguage(els.sourceLanguageSelect.value), keywords: els.keywordsInput.value.trim() }));
  $("#projectSettingsToggle").addEventListener("click", () => $("#projectSettingsBody").classList.toggle("is-hidden"));
  $("#deleteProjectButton").addEventListener("click", async () => {
    if (!state.currentProject || !confirm(`هل تريد حذف «${state.currentProject.title}» وملفاته المحلية؟`)) return;
    try {
      await api(`/api/projects/${state.currentProject.id}`, { method: "DELETE" });
      state.currentProject = null; state.transcript = []; state.document = null;
      await refreshProjects(); setRoute("home"); showToast("حُذف المشروع.");
    } catch (error) { showToast(error.message, "error"); }
  });

  els.noteEditor.addEventListener("input", scheduleSave);
  els.documentTitle.addEventListener("input", scheduleSave);
  $("#saveDocumentButton").addEventListener("click", () => saveDocument());
  $$('[data-command]', $("#editorToolbar")).forEach((button) => button.addEventListener("click", () => execEditorCommand(button.dataset.command)));
  $$('[data-block]', $("#editorToolbar")).forEach((button) => button.addEventListener("click", () => execEditorCommand("formatBlock", button.dataset.block)));
  $("#toolbarAiButton").addEventListener("click", () => rewriteSelection(REWRITE_INSTRUCTIONS.polish));
  $$('[data-rewrite-key]').forEach((button) => button.addEventListener("click", () => rewriteSelection(REWRITE_INSTRUCTIONS[button.dataset.rewriteKey] || button.dataset.rewriteKey)));
  $("#customRewriteButton").addEventListener("click", () => {
    const instruction = $("#customRewriteInstruction").value.trim();
    if (!instruction) return showToast("اكتب وصف التعديل أولًا.", "error");
    rewriteSelection(instruction);
  });
  $("#regenerateButton").addEventListener("click", regenerateNotes);

  $("#exportMenuButton").addEventListener("click", () => els.exportMenu.classList.toggle("is-hidden"));
  $$('[data-export]', els.exportMenu).forEach((button) => button.addEventListener("click", () => {
    if (!state.currentProject) return;
    window.open(`/api/projects/${state.currentProject.id}/export/${button.dataset.export}`, "_blank");
    els.exportMenu.classList.add("is-hidden");
  }));
  $("#printPdfButton").addEventListener("click", () => { els.exportMenu.classList.add("is-hidden"); window.print(); });

  $$('[data-mobile-pane]').forEach((button) => button.addEventListener("click", () => setMobilePane(button.dataset.mobilePane)));
  $("#themeToggle").addEventListener("click", () => {
    const next = document.body.dataset.theme === "light" ? "dark" : "light";
    document.body.dataset.theme = next;
    localStorage.setItem("tadween.theme", next);
  });

  $("#systemStatusBtn").addEventListener("click", () => openModal(els.statusBackdrop));
  $("#closeStatusModal").addEventListener("click", () => closeModal(els.statusBackdrop));
  els.statusBackdrop.addEventListener("click", (event) => { if (event.target === els.statusBackdrop) closeModal(els.statusBackdrop); });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".export-menu-wrap")) els.exportMenu.classList.add("is-hidden");
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { [els.projectModalBackdrop, els.addSourceBackdrop, els.statusBackdrop].forEach(closeModal); els.exportMenu.classList.add("is-hidden"); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s" && state.route === "studio") { event.preventDefault(); saveDocument(); }
  });
}

async function init() {
  document.body.dataset.theme = localStorage.getItem("tadween.theme") || "dark";
  attachEvents();
  setPipeline(state.pipeline);
  setRoute("home");
  await Promise.all([refreshHealth(), refreshProjects()]);
}

init().catch((error) => showToast(error.message, "error"));
