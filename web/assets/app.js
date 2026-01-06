const apiBase = (window.APP_CONFIG?.API_BASE || "").replace(/\/+$/, "");

const $ = (id) => document.getElementById(id);

function setStatus(msg) {
  $("status").textContent = msg || "";
}

function fmtProb(x) {
  const n = Number(x);
  if (Number.isFinite(n)) return n.toFixed(4);
  return String(x ?? "");
}

function setRisk(risk) {
  const el = $("riskLevel");
  el.textContent = risk || "-";
  el.classList.remove("badge-danger", "badge-warn", "badge-ok");

  if (risk === "danger") el.classList.add("badge-danger");
  else if (risk === "review") el.classList.add("badge-warn");
  else if (risk === "safe") el.classList.add("badge-ok");
}

function fillList(listEl, items, formatter) {
  listEl.innerHTML = "";
  if (!items || !items.length) {
    const li = document.createElement("li");
    li.textContent = "-";
    listEl.appendChild(li);
    return;
  }
  for (const it of items) {
    const li = document.createElement("li");
    li.textContent = formatter ? formatter(it) : String(it);
    listEl.appendChild(li);
  }
}

async function callHealth() {
  const out = $("healthOut");
  out.textContent = "";
  try {
    const r = await fetch(`${apiBase}/health`);
    const j = await r.json();
    out.textContent = JSON.stringify(j, null, 2);
  } catch (e) {
    out.textContent = `Health check failed: ${e}`;
  }
}

async function callPredict(text) {
  const r = await fetch(`${apiBase}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });

  if (!r.ok) {
    const t = await r.text();
    throw new Error(`API error ${r.status}: ${t}`);
  }
  return await r.json();
}

function renderResult(result) {
  setRisk(result.risk_level);

  $("phishProb").textContent = fmtProb(result.phishing_probability);
  $("spamProb").textContent = fmtProb(result.spam_probability);
  $("labels").textContent = `${result.phishing_label} / ${result.spam_label}`;

  fillList($("reasons"), result.reasons, (x) => x);

  fillList($("spamExp"), result.spam_explanations, (e) =>
    `${e.feature} | contrib=${fmtProb(e.contribution)} | w=${fmtProb(e.weight)} | tfidf=${fmtProb(e.value)}`
  );

  fillList($("phishExp"), result.phishing_explanations, (e) =>
    `${e.feature} | contrib=${fmtProb(e.contribution)} | w=${fmtProb(e.weight)} | tfidf=${fmtProb(e.value)}`
  );

  $("preview").textContent = result.normalized_preview || "";
  $("rawJson").textContent = JSON.stringify(result, null, 2);
}

function init() {
  $("apiBase").textContent = apiBase || "(missing)";
  $("btnHealth").addEventListener("click", callHealth);

  $("btnAnalyze").addEventListener("click", async () => {
    const text = $("textInput").value || "";
    if (!text.trim()) {
      setStatus("Please paste some text.");
      return;
    }

    setStatus("Analyzing...");
    $("btnAnalyze").disabled = true;

    try {
      const res = await callPredict(text);
      renderResult(res);
      setStatus("");
    } catch (e) {
      setStatus(String(e));
    } finally {
      $("btnAnalyze").disabled = false;
    }
  });
}

init();
