/* Paper Analyzer — frontend logic */

(() => {
  "use strict";

  // --- element refs ---
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const docBadge = document.getElementById("doc-badge");
  const docBadgeName = document.getElementById("doc-badge-name");
  const docMeta = document.getElementById("doc-meta");
  const metaFilename = document.getElementById("meta-filename");
  const metaChars = document.getElementById("meta-chars");
  const metaChunks = document.getElementById("meta-chunks");
  const metaTables = document.getElementById("meta-tables");
  const metaFigures = document.getElementById("meta-figures");
  const uploadError = document.getElementById("upload-error");
  const uploadStatus = document.getElementById("upload-status");

  const chatLog = document.getElementById("chat-log");
  const chatEmpty = document.getElementById("chat-empty");
  const chatForm = document.getElementById("chat-form");
  const questionInput = document.getElementById("question-input");
  const askBtn = document.getElementById("ask-btn");

  // header actions + library
  const selftestBtn = document.getElementById("selftest-btn");
  const selftestResult = document.getElementById("selftest-result");
  const logoutBtn = document.getElementById("logout-btn");
  const libList = document.getElementById("lib-list");
  const libEmpty = document.getElementById("lib-empty");
  const libLoading = document.getElementById("lib-loading");

  let documentLoaded = false;
  let activePaperId = null;

  // Every gated endpoint returns 401 when the session has lapsed. Surface that
  // once (redirect to the login screen) instead of letting the UI act on a
  // stale, unauthorized desk.
  function ifUnauthorized(res) {
    if (res.status === 401) {
      window.location.href = "/login";
      return true;
    }
    return false;
  }

  // --- upload panel ---
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) uploadFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  async function uploadFile(file) {
    if (!file || !file.name.toLowerCase().endsWith(".pdf")) {
      showError("That is not a PDF file. Please choose a .pdf research paper.");
      return;
    }

    resetError();
    setBusy(true, "Uploading and indexing " + file.name + "…");

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: form });
      if (ifUnauthorized(res)) return;
      const data = await res.json();

      if (!res.ok || !data.success) {
        showError(data.error || "Could not read that PDF. It may be scanned or corrupted.");
        setBusy(false);
        return;
      }

      // success — show document metadata and a visible confirmation.
      documentLoaded = true;
      activePaperId = data.paper_id ?? null;
      docBadge.hidden = false;
      docBadge.classList.add("loaded");
      docBadgeName.textContent = data.filename;
      docMeta.hidden = false;
      metaFilename.textContent = data.filename;
      metaChars.textContent = (data.char_count || 0).toLocaleString();
      metaChunks.textContent = data.chunk_count;
      metaTables.textContent = data.table_count || 0;
      metaFigures.textContent = data.figure_count || 0;

      showUploaded(data.filename, data.chunk_count);
      enableChat(true);
      refreshLibrary();
    } catch (err) {
      showError("Could not reach the server: " + err.message);
      setBusy(false);
    }
  }

  // Confirms whether the upload succeeded. On success a green "Uploaded …"
  // line stays visible; on failure it's hidden so the error block leads.
  function showUploaded(filename, chunkCount) {
    uploadStatus.hidden = false;
    uploadStatus.classList.add("ok");
    uploadStatus.textContent =
      "Uploaded " + filename + " — " + (chunkCount || 0) +
      " segments indexed.";
  }

  function showError(msg) {
    uploadError.textContent = msg;
    uploadError.hidden = false;
    hideUploaded();
    docMeta.hidden = true;
    docBadge.classList.remove("loaded");
  }

  function resetError() {
    uploadError.hidden = true;
    uploadError.textContent = "";
    hideUploaded();
  }

  function hideUploaded() {
    uploadStatus.hidden = true;
    uploadStatus.classList.remove("ok");
  }

  function setBusy(isBusy, text) {
    if (isBusy) {
      resetError();
      hideUploaded();
      uploadStatus.textContent = text || "Working…";
      uploadStatus.hidden = false;
      uploadStatus.classList.remove("ok");
    } else {
      uploadStatus.hidden = true;
    }
  }

  // --- chat panel ---
  function enableChat(enabled) {
    questionInput.disabled = !enabled;
    askBtn.disabled = !enabled;
    if (enabled) {
      questionInput.focus();
    }
  }

  // auto-grow the composer textarea
  questionInput.addEventListener("input", () => {
    questionInput.style.height = "auto";
    questionInput.style.height = Math.min(questionInput.scrollHeight, 120) + "px";
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = questionInput.value.trim();
    if (!q) return;

    questionInput.value = "";
    questionInput.style.height = "auto";
    addMessage("user", q);

    const answerEl = addMessage("answer", "");
    askBtn.disabled = true;

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      if (ifUnauthorized(res)) return;
      const data = await res.json();

      if (!res.ok || !data.success) {
        answerEl.querySelector(".answer-text").textContent =
          data.error || "Something went wrong asking the paper.";
        askBtn.disabled = false;
        return;
      }

      renderAnswer(answerEl, data);
      askBtn.disabled = false;
      questionInput.focus();
    } catch (err) {
      answerEl.querySelector(".answer-text").textContent =
        "Could not reach the server: " + err.message;
      askBtn.disabled = false;
    }
  });

  function addMessage(kind, text) {
    if (chatEmpty) chatEmpty.remove();

    const el = document.createElement("div");
    el.className = "msg " + (kind === "user" ? "msg-user" : "msg-answer");

    if (kind === "user") {
      el.textContent = text;
    } else {
      const answerText = document.createElement("div");
      answerText.className = "answer-text";
      const p = document.createElement("p");
      p.textContent = "Fetching the relevant passages…";
      answerText.appendChild(p);
      el.appendChild(answerText);
    }

    chatLog.appendChild(el);
    chatLog.scrollTop = chatLog.scrollHeight;
    return el;
  }

  function renderAnswer(container, data) {
    container.innerHTML = "";
    const answerText = document.createElement("div");
    answerText.className = "answer-text";

    const passages = data.context_chunks || [];
    const tables = data.tables || [];
    const figures = data.figures || [];

    if (passages.length) {
      // Render the retrieved passages once, as clean numbered text.
      // (They used to be shown twice: in the answer text AND in source
      //  cards. The cards are gone; this is the single source of truth.)
      passages.forEach((chunk, i) => {
        const p = document.createElement("p");
        p.className = "passage";
        const num = document.createElement("span");
        num.className = "passage-num";
        num.textContent = String(i + 1);
        p.append(num, document.createTextNode(chunk.text));
        answerText.appendChild(p);
      });
      // Auto-attach: when the answer's own context names a figure/table the
      // server hands the real embedded assets through — show them below the
      // passages instead of only mentioning them in words.
      if (tables.length || figures.length) {
        const note = document.createElement("p");
        note.className = "asset-note";
        note.textContent = "From the document:";
        answerText.appendChild(note);
        tables.forEach((t, i) => answerText.appendChild(buildTableEl(t, i + 1)));
        figures.forEach((f, i) => answerText.appendChild(buildFigureEl(f, i + 1)));
      }
    } else if (tables.length || figures.length) {
      // Asset request ("show me the tables/figures"): intro line + the
      // actual tables and figures from the uploaded PDF.
      const intro = document.createElement("p");
      intro.textContent = data.answer;
      answerText.appendChild(intro);
      tables.forEach((t, i) => answerText.appendChild(buildTableEl(t, i + 1)));
      figures.forEach((f, i) => answerText.appendChild(buildFigureEl(f, i + 1)));
    } else {
      const p = document.createElement("p");
      p.textContent = data.answer;
      answerText.appendChild(p);
    }

    container.appendChild(answerText);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  // Server data is rendered only via textContent / property assignment,
  // never innerHTML, so table cells and captions can't inject markup.
  function buildTableEl(table, index) {
    const wrap = document.createElement("figure");
    wrap.className = "asset-table";

    const caption = document.createElement("figcaption");
    const label = ["Table " + index];
    if (table.page) label.push("· page " + table.page);
    caption.textContent = label.join(" ");
    wrap.appendChild(caption);

    const scroll = document.createElement("div");
    scroll.className = "table-scroll";

    const el = document.createElement("table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    (table.header || []).forEach((cell) => {
      const th = document.createElement("th");
      th.textContent = cell == null ? "" : String(cell);
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    el.appendChild(thead);

    const tbody = document.createElement("tbody");
    (table.rows || []).forEach((row) => {
      const tr = document.createElement("tr");
      (row || []).forEach((cell) => {
        const td = document.createElement("td");
        td.textContent = cell == null ? "" : String(cell);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    el.appendChild(tbody);

    scroll.appendChild(el);
    wrap.appendChild(scroll);
    return wrap;
  }

  function buildFigureEl(fig, index) {
    const wrap = document.createElement("figure");
    wrap.className = "asset-figure";

    const caption = document.createElement("figcaption");
    const label = ["Figure " + index];
    if (fig.page) label.push("· page " + fig.page);
    caption.textContent = label.join(" ");
    wrap.appendChild(caption);

    const img = document.createElement("img");
    img.src = fig.data; // data-URI produced by our own server
    img.alt = "Figure " + index + (fig.page ? " from page " + fig.page : "");
    if (fig.width) img.width = fig.width;
    if (fig.height) img.height = fig.height;
    wrap.appendChild(img);
    return wrap;
  }

  // --- library (per-user upload history) ---
  // Renders the user's saved papers. All server data is set via textContent,
  // never innerHTML, so a stored filename can't inject markup.
  function libMetaLine(paper) {
    const parts = [
      paper.chunk_count + " segments",
      paper.table_count + " tables",
      paper.figure_count + " figures",
    ];
    if (paper.created_at) {
      const d = new Date(paper.created_at);
      if (!isNaN(d.getTime())) parts.push(d.toLocaleDateString());
    }
    return parts.join(" · ");
  }

  async function refreshLibrary() {
    const res = await fetch("/api/papers");
    if (ifUnauthorized(res)) return;
    const data = await res.json();
    renderLibrary(data.papers || []);
  }

  function renderLibrary(papers) {
    libLoading.hidden = true;
    libList.innerHTML = "";
    libList.hidden = papers.length === 0;
    libEmpty.hidden = papers.length > 0;

    papers.forEach((paper) => {
      const li = document.createElement("li");
      li.className = "lib-item";
      li.dataset.id = paper.id;

      const info = document.createElement("div");
      info.className = "lib-info";
      const name = document.createElement("div");
      name.className = "lib-name";
      name.textContent = paper.filename;
      const meta = document.createElement("div");
      meta.className = "lib-meta";
      meta.textContent = libMetaLine(paper);
      info.append(name, meta);

      const actions = document.createElement("div");
      actions.className = "lib-actions";

      const open = document.createElement("button");
      open.type = "button";
      open.className = "lib-btn lib-open";
      open.textContent = "Open";
      open.addEventListener("click", () => activatePaper(paper.id));

      const del = document.createElement("button");
      del.type = "button";
      del.className = "lib-btn lib-delete";
      del.textContent = "Remove";
      del.addEventListener("click", () => deletePaper(paper.id));

      actions.append(open, del);
      li.append(info, actions);
      libList.appendChild(li);
    });

    markActiveItem();
  }

  function markActiveItem() {
    // Highlight the library row that matches the currently open document, if any.
    [...libList.children].forEach((li) => {
      li.classList.toggle("active", String(li.dataset.id) === String(activePaperId));
    });
  }

  // "Opened …" confirmation that mirrors the upload success line.
  function showOpened(filename, chunkCount) {
    uploadStatus.hidden = false;
    uploadStatus.classList.add("ok");
    uploadStatus.textContent =
      "Opened " + filename + " — " + (chunkCount || 0) +
      " segments ready.";
  }

  async function activatePaper(paperId) {
    resetError();
    setBusy(true, "Opening your saved paper…");

    let res;
    try {
      res = await fetch("/api/papers/" + paperId);
    } catch (err) {
      showError("Could not reach the server: " + err.message);
      setBusy(false);
      return;
    }
    if (ifUnauthorized(res)) return;
    const data = await res.json();

    if (!res.ok || !data.success) {
      showError(
        data.error || "Could not open that paper — it may be missing or unreadable."
      );
      setBusy(false);
      return;
    }

    // Success: reflect the now-open paper in the panel and show a confirmation.
    documentLoaded = true;
    activePaperId = data.paper_id ?? paperId;
    docBadge.hidden = false;
    docBadge.classList.add("loaded");
    docBadgeName.textContent = data.filename;
    docMeta.hidden = false;
    metaFilename.textContent = data.filename;
    metaChars.textContent = (data.char_count || 0).toLocaleString();
    metaChunks.textContent = data.chunk_count || 0;
    metaTables.textContent = data.table_count || 0;
    metaFigures.textContent = data.figure_count || 0;

    showOpened(data.filename, data.chunk_count);
    enableChat(true);
    markActiveItem();
  }

  async function deletePaper(paperId) {
    if (!confirm("Remove this paper from your library?")) return;
    const res = await fetch("/api/papers/" + paperId, { method: "DELETE" });
    if (ifUnauthorized(res)) return;
    if (res.ok) {
      // If the removed paper was the open one, clear the document panel.
      if (String(activePaperId) === String(paperId)) {
        activePaperId = null;
        resetDocumentPanel();
      }
      refreshLibrary();
    }
  }

  function resetDocumentPanel() {
    documentLoaded = false;
    docBadge.hidden = true;
    docBadge.classList.remove("loaded");
    docMeta.hidden = true;
    enableChat(false);
  }

  // --- self-test: verify the model + pipeline run, surface any error ---
  selftestBtn.addEventListener("click", async () => {
    selftestBtn.disabled = true;
    selftestResult.hidden = true;
    try {
      const res = await fetch("/api/selftest");
      if (ifUnauthorized(res)) return;
      const data = await res.json();
      selftestResult.hidden = false;
      if (data.ok) {
        selftestResult.textContent = "Model OK · " + data.dims + " dims";
        selftestResult.className = "selftest-result ok";
      } else {
        selftestResult.textContent = data.error || "Self-test failed.";
        selftestResult.className = "selftest-result err";
      }
    } catch (err) {
      selftestResult.hidden = false;
      selftestResult.textContent = "Could not reach the server: " + err.message;
      selftestResult.className = "selftest-result err";
    }
    selftestBtn.disabled = false;
  });

  // --- sign out ---
  logoutBtn.addEventListener("click", async () => {
    const res = await fetch("/api/logout", { method: "POST" });
    if (res.ok) window.location.href = "/login";
  });

  // --- initial status sync (in case of refresh with a loaded doc) ---
  fetch("/api/status")
    .then((res) => {
      if (res.status === 401) {
        window.location.href = "/login";
        return null;
      }
      return res.json();
    })
    .then((data) => {
      if (data && data.loaded) {
        documentLoaded = true;
        docBadge.hidden = false;
        docBadge.classList.add("loaded");
        docBadgeName.textContent = data.filename;
        docMeta.hidden = false;
        metaFilename.textContent = data.filename;
        metaChunks.textContent = data.chunk_count;
        metaTables.textContent = data.table_count || 0;
        metaFigures.textContent = data.figure_count || 0;
        enableChat(true);
      }
    })
    .catch(() => {});

  // Prime the per-user library on load.
  refreshLibrary();
})();
