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
  const uploadError = document.getElementById("upload-error");
  const uploadStatus = document.getElementById("upload-status");

  const chatLog = document.getElementById("chat-log");
  const chatEmpty = document.getElementById("chat-empty");
  const chatForm = document.getElementById("chat-form");
  const questionInput = document.getElementById("question-input");
  const askBtn = document.getElementById("ask-btn");

  let documentLoaded = false;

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
      const data = await res.json();

      if (!res.ok || !data.success) {
        showError(data.error || "Could not read that PDF. It may be scanned or corrupted.");
        setBusy(false);
        return;
      }

      // success — show document metadata
      documentLoaded = true;
      docBadge.hidden = false;
      docBadge.classList.add("loaded");
      docBadgeName.textContent = data.filename;
      docMeta.hidden = false;
      metaFilename.textContent = data.filename;
      metaChars.textContent = (data.char_count || 0).toLocaleString();
      metaChunks.textContent = data.chunk_count;

      setBusy(false);
      enableChat(true);
    } catch (err) {
      showError("Could not reach the server: " + err.message);
      setBusy(false);
    }
  }

  function showError(msg) {
    uploadError.textContent = msg;
    uploadError.hidden = false;
    docMeta.hidden = true;
    docBadge.classList.remove("loaded");
  }

  function resetError() {
    uploadError.hidden = true;
    uploadError.textContent = "";
  }

  function setBusy(isBusy, text) {
    uploadStatus.textContent = text || "Working…";
    uploadStatus.hidden = !isBusy;
    if (isBusy) resetError();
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

    if (data.matches_found) {
      // split the synthesized answer text on its passage separator
      const raw = data.answer;
      const parts = raw.split(/\n---\n/).map((s) => s.trim());
      parts.forEach((part) => {
        const p = document.createElement("p");
        p.textContent = part;
        answerText.appendChild(p);
      });
      container.appendChild(answerText);

      if (data.context_chunks && data.context_chunks.length) {
        const sources = document.createElement("div");
        sources.className = "sources";
        data.context_chunks.forEach((chunk, i) => {
          const s = document.createElement("div");
          s.className = "source";
          const cite = document.createElement("span");
          cite.className = "cite";
          cite.textContent = "#" + (i + 1);
          const body = document.createElement("p");
          body.textContent = chunk.text;
          s.append(cite, body);
          sources.appendChild(s);
        });
        container.appendChild(sources);
      }
    } else {
      const p = document.createElement("p");
      p.textContent = data.answer;
      answerText.appendChild(p);
      container.appendChild(answerText);
    }
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  // --- initial status sync (in case of refresh with a loaded doc) ---
  fetch("/api/status")
    .then((res) => res.json())
    .then((data) => {
      if (data.loaded) {
        documentLoaded = true;
        docBadge.hidden = false;
        docBadge.classList.add("loaded");
        docBadgeName.textContent = data.filename;
        docMeta.hidden = false;
        metaFilename.textContent = data.filename;
        metaChunks.textContent = data.chunk_count;
        enableChat(true);
      }
    })
    .catch(() => {});
})();
