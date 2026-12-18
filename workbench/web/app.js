// Model Workbench web app. No build step and no third-party code.
// All DOM is created with h(), never innerHTML, so data from datasets or models cannot inject markup.

const app = document.getElementById("app");
let cleanup = [];

// ------------------------------------------------------------------ helpers
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "style") el.style.cssText = value; // CSSOM is allowed by the strict CSP; style attributes are not
    else if (key === "value") el.value = value;
    else if (key === "checked") el.checked = Boolean(value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

// replaceChildren() stringifies arrays and nulls; fill() flattens and drops empty values first.
function fill(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function svg(tag, attrs = {}, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) if (value !== undefined) el.setAttribute(key, value);
  for (const child of children.flat(Infinity)) if (child !== null && child !== undefined && child !== false) el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  return el;
}

class ApiError extends Error {
  constructor(message, issues = []) { super(message); this.issues = issues; }
}

async function api(method, path, body, raw) {
  const options = { method, headers: { "X-Workbench": "1" } };
  if (raw !== undefined) { options.body = raw; options.headers["Content-Type"] = "application/octet-stream"; }
  else if (body !== undefined) { options.body = JSON.stringify(body); options.headers["Content-Type"] = "application/json"; }
  const response = await fetch(path, options);
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) throw new ApiError((data && data.error) || `HTTP ${response.status}`, (data && data.issues) || []);
  return data;
}
const get = (path) => api("GET", path);
const post = (path, body) => api("POST", path, body ?? {});

function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 3500);
}

function errorBox(error) {
  if (!error) return null;
  return h("div", { class: "notice bad" }, error.message,
    error.issues && error.issues.length ? h("ul", {}, error.issues.map((i) => h("li", {}, i.field ? `${i.field}: ${i.message}` : i.message))) : null);
}

const fmt = {
  date: (ts) => (ts ? new Date(ts * 1000).toLocaleString() : "—"),
  ago(ts) {
    if (!ts) return "—";
    const s = Date.now() / 1000 - ts;
    if (s < 60) return `${Math.max(0, Math.round(s))}s ago`;
    if (s < 3600) return `${Math.round(s / 60)}m ago`;
    if (s < 86400) return `${Math.round(s / 3600)}h ago`;
    return `${Math.round(s / 86400)}d ago`;
  },
  duration(seconds) {
    if (seconds === null || seconds === undefined) return "—";
    seconds = Math.max(0, Math.round(seconds));
    const hh = Math.floor(seconds / 3600), mm = Math.floor((seconds % 3600) / 60), ss = seconds % 60;
    return hh ? `${hh}h ${mm}m` : mm ? `${mm}m ${ss}s` : `${ss}s`;
  },
  usd: (v, provider) => (provider === "local" ? "$0.00" : v === null || v === undefined ? "—" : `$${Number(v).toFixed(2)}`),
  params(n) {
    if (!n) return "?";
    if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}B`;
    return `${Math.round(n / 1e6)}M`;
  },
  num(v, digits = 4) {
    if (v === null || v === undefined || v === "") return "—";
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v);
    if (n !== 0 && Math.abs(n) < 0.001) return n.toExponential(2);
    return Number(n.toFixed(digits)).toString();
  },
  pct: (v) => (v === null || v === undefined ? "—" : `${(Number(v) * 100).toFixed(1)}%`),
  bytes(n) {
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i += 1; }
    return `${i ? n.toFixed(1) : n} ${units[i]}`;
  },
};

const STATUS_CLASS = { completed: "ok", ready: "ok", published: "ok", running: "info", starting: "info", queued: "", uploading: "info",
  failed: "bad", cancelled: "warn", stopped: "", terminated: "" };
const badge = (status) => h("span", { class: `badge ${STATUS_CLASS[status] ?? ""}` }, status);
const progress = (value) => h("div", { class: "progress", title: fmt.pct(value) }, h("span", { style: `width:${Math.round((value || 0) * 100)}%` }));

function head(title, description, ...actions) {
  return h("div", { class: "page-head" }, h("div", {}, h("h1", {}, title), description ? h("p", {}, description) : null), h("div", { class: "row" }, actions));
}

function field(labelText, input, help, error) {
  const id = input.id || `f-${Math.random().toString(36).slice(2)}`;
  input.id = id;
  return h("div", { class: "field" }, h("label", { for: id }, labelText), input, help ? h("div", { class: "help" }, help) : null,
    error ? h("div", { class: "error" }, error) : null);
}

function select(options, value, attrs = {}) {
  return h("select", attrs, options.map((o) => h("option", { value: o.value, selected: String(o.value) === String(value) ? true : null, disabled: o.disabled || null }, o.label)));
}

function table(columns, rows, onClick) {
  if (!rows.length) return h("div", { class: "empty" }, "Nothing here yet.");
  return h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { class: c.num ? "num" : null }, c.label)))),
    h("tbody", {}, rows.map((row) => h("tr", { class: onClick ? "clickable" : null, onclick: onClick ? () => onClick(row) : null },
      columns.map((c) => h("td", { class: c.num ? "num" : null }, c.render ? c.render(row) : row[c.key] ?? "—")))))));
}

function confirmDialog({ title, body, phrase, action = "Confirm" }) {
  return new Promise((resolve) => {
    const input = h("input", { type: "text", autocomplete: "off", placeholder: phrase });
    const ok = h("button", { class: "primary", disabled: Boolean(phrase) }, action);
    const dialog = h("dialog", {}, h("h2", {}, title), body,
      phrase ? field(`Type ${phrase} to continue`, input) : null,
      h("div", { class: "row" }, h("span", { class: "spacer" }), h("button", { onclick: () => { dialog.close(); resolve(null); } }, "Cancel"), ok));
    input.addEventListener("input", () => { ok.disabled = input.value !== phrase; });
    ok.addEventListener("click", () => { dialog.close(); resolve(phrase ? input.value : true); });
    dialog.addEventListener("cancel", () => resolve(null));
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog);
    dialog.showModal();
    (phrase ? input : ok).focus();
  });
}

// ------------------------------------------------------------------ charts
function lineChart(series, { xLabel = "step", yLabel = "", baseline = null, height = 220 } = {}) {
  const width = 640, pad = { l: 52, r: 12, t: 10, b: 30 };
  const points = series.flatMap((s) => s.points);
  if (!points.length) return h("div", { class: "empty" }, "No data yet.");
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]).concat(baseline !== null ? [baseline] : []);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { y0 -= Math.abs(y0 * 0.1) || 1; y1 += Math.abs(y1 * 0.1) || 1; }
  const span = y1 - y0; y0 -= span * 0.05; y1 += span * 0.05;
  const X = (x) => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (y) => pad.t + (1 - (y - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => y0 + t * (y1 - y0));
  const root = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${yLabel} by ${xLabel}` },
    ticks.map((t) => [svg("line", { class: "grid", x1: pad.l, x2: width - pad.r, y1: Y(t), y2: Y(t) }),
      svg("text", { x: pad.l - 6, y: Y(t) + 4, "text-anchor": "end" }, fmt.num(t, 3))]),
    svg("line", { class: "axis", x1: pad.l, x2: width - pad.r, y1: height - pad.b, y2: height - pad.b }),
    svg("text", { x: pad.l, y: height - 8 }, `${xLabel} ${fmt.num(x0, 0)}`),
    svg("text", { x: width - pad.r, y: height - 8, "text-anchor": "end" }, fmt.num(x1, 0)),
    baseline !== null ? svg("line", { class: "baseline", x1: pad.l, x2: width - pad.r, y1: Y(baseline), y2: Y(baseline) }) : null,
    series.map((s, i) => {
      const sorted = [...s.points].sort((a, b) => a[0] - b[0]);
      const d = sorted.map((p, j) => `${j ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
      return [svg("path", { d, fill: "none", class: `series-${i % 3}`, "stroke-width": 2 }),
        sorted.length <= 40 ? sorted.map((p) => svg("circle", { cx: X(p[0]), cy: Y(p[1]), r: 3, class: `dot-${i % 3}` },
          svg("title", {}, `${s.name}: ${fmt.num(p[1])} at ${xLabel} ${p[0]}`))) : null];
    }));
  return h("div", {}, root, h("div", { class: "legend" }, series.map((s, i) => h("span", {}, h("i", { class: `l${i % 3}` }), s.name)),
    baseline !== null ? h("span", {}, h("i", { class: "lb" }), "base model") : null));
}

// ------------------------------------------------------------------ pages
async function homePage() {
  const [system, models, datasets, recipes, runs, deployments] = await Promise.all([
    get("/api/system"), get("/api/models"), get("/api/datasets"), get("/api/recipes"), get("/api/runs"), get("/api/deployments")]);
  const trained = runs.filter((r) => r.kind === "train" && r.status === "completed");
  const evaluated = runs.some((r) => r.kind === "evaluate" && r.status === "completed") || trained.length > 0;
  const steps = [
    { done: models.length > 0, title: "Add a model from Hugging Face", text: "Paste a model id such as Qwen/Qwen2.5-0.5B-Instruct. It is pinned to an exact commit.", href: "#/models" },
    { done: datasets.length > 0, title: "Bring your training data", text: "Upload JSONL or CSV in chat, prompt/completion or text format. Each upload becomes an immutable version.", href: "#/datasets" },
    { done: recipes.length > 0, title: "Create a recipe", text: "Pick LoRA or full fine-tuning and adjust the settings. Recipes are reusable across models.", href: "#/recipes" },
    { done: trained.length > 0, title: "Train", text: "Run on this computer or on a RunPod GPU. Progress, checkpoints and scores stream live.", href: "#/runs/new" },
    { done: evaluated, title: "Evaluate", text: "Score base models and checkpoints on the same suite and compare them.", href: "#/evaluations" },
    { done: deployments.length > 0, title: "Deploy and try it", text: "Serve locally or on RunPod, then chat with it in the playground.", href: "#/deploy" },
  ];
  const loadExamples = h("button", { onclick: async (event) => {
    event.target.disabled = true;
    try { await post("/api/demo", {}); toast("Example dataset, suite and recipes added."); render(); }
    catch (error) { toast(error.message); event.target.disabled = false; }
  } }, "Load examples");
  const active = runs.filter((r) => ["queued", "starting", "running"].includes(r.status));
  return [
    head("Get started", "Fine-tune an open model on your own data, check that it got better, and put it somewhere you can use it.", loadExamples,
      h("a", { class: "button primary", href: "#/runs/new" }, "New run")),
    h("div", { class: "grid two" },
      h("div", { class: "card" }, h("ol", { class: "steps" }, steps.map((s, i) => h("li", { class: s.done ? "done" : null },
        h("span", { class: "dot" }, s.done ? "✓" : i + 1), h("div", {}, h("a", { href: s.href }, h("strong", {}, s.title)), h("div", { class: "muted small" }, s.text)))))),
      h("div", {},
        h("div", { class: "card" }, h("h2", {}, "This computer"),
          system.ml_ready
            ? h("div", { class: "notice ok" }, "Training libraries are installed. Local training is ready.")
            : h("div", { class: "notice warn" }, "Training libraries are not installed. You can still use simulated runs and RunPod. ",
              "For local training run ", h("code", {}, "pip install 'model-workbench[train]'"), " and restart."),
          h("div", { class: "small muted" }, "Data folder: ", h("code", {}, system.home)),
          h("div", { class: "small muted" }, "RunPod: ", system.runpod.blockers.length ? "not configured" : "ready", " · Hugging Face token: ", system.hf_token ? "set" : "not set")),
        h("div", { class: "card" }, h("h2", {}, "Active runs"),
          active.length ? table([{ label: "Run", render: (r) => r.name }, { label: "Status", render: (r) => badge(r.status) }, { label: "Progress", render: (r) => progress(r.progress) }],
            active, (r) => go(`#/runs/${r.id}`)) : h("div", { class: "muted" }, "No runs in progress.")))),
  ];
}

async function modelsPage() {
  const models = await get("/api/models");
  let error = null;
  const repo = h("input", { type: "text", placeholder: "Qwen/Qwen2.5-0.5B-Instruct", required: true });
  const revision = h("input", { type: "text", value: "main" });
  const offline = h("input", { type: "checkbox" });
  const errorSlot = h("div");
  const form = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    const button = form.querySelector("button");
    button.disabled = true; fill(errorSlot, );
    try {
      const model = await post("/api/models", { repo: repo.value, revision: revision.value, offline: offline.checked });
      toast(`Added ${model.repo}`); render();
    } catch (e) { fill(errorSlot, errorBox(e)); button.disabled = false; }
  } },
  h("h2", {}, "Add a model"),
  h("div", { class: "form-grid" }, field("Hugging Face model id", repo, "The model's weights are downloaded later, by the machine that trains."),
    field("Branch, tag or commit", revision, "Resolved to an exact commit so runs are reproducible.")),
  h("div", { class: "checks field" }, h("label", {}, offline, "Use only my local Hugging Face cache (offline)")),
  errorSlot, h("button", { class: "primary", type: "submit" }, "Add model"));
  return [
    head("Models", "Base models you can fine-tune. Text-generation models (causal language models) are supported for training."),
    form,
    h("div", { class: "card" }, table([
      { label: "Model", render: (m) => h("a", { href: `https://huggingface.co/${m.repo}/tree/${m.sha}`, target: "_blank", rel: "noopener noreferrer" }, m.repo) },
      { label: "Commit", render: (m) => h("code", {}, m.sha.slice(0, 10)) },
      { label: "Size", render: (m) => fmt.params(m.parameters) + (m.metadata?.parameters_estimated ? " (est.)" : "") },
      { label: "Architecture", key: "architecture" },
      { label: "Trainable", render: (m) => (m.interface === "causal-lm" ? h("span", { class: "badge ok" }, "yes") : h("span", { class: "badge warn", title: "No reviewed trainer supports this architecture yet." }, "not supported")) },
      { label: "License", render: (m) => m.license || "—" },
      { label: "", render: (m) => (m.gated ? h("span", { class: "badge warn" }, "gated") : "") },
    ], models), error ? errorBox(error) : null),
  ];
}

async function datasetsPage() {
  const [datasets, suites] = await Promise.all([get("/api/datasets"), get("/api/suites")]);
  const name = h("input", { type: "text", placeholder: "Support replies" });
  const file = h("input", { type: "file", accept: ".jsonl,.json,.csv" });
  const format = select([{ value: "", label: "Detect automatically" }, { value: "chat/v1", label: "Chat (messages)" },
    { value: "instruction/v1", label: "Prompt and completion" }, { value: "text/v1", label: "Plain text" }], "");
  const share = h("input", { type: "number", value: "0.1", min: "0", max: "0.5", step: "0.05" });
  const errorSlot = h("div");
  const upload = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    if (!file.files[0]) { fill(errorSlot, errorBox(new Error("Choose a file."))); return; }
    const params = new URLSearchParams({ name: name.value || file.files[0].name.replace(/\.[^.]+$/, ""), filename: file.files[0].name,
      format: format.value, eval_fraction: share.value });
    fill(errorSlot, h("div", { class: "muted" }, "Validating…"));
    try {
      const dataset = await api("POST", `/api/datasets?${params}`, undefined, file.files[0]);
      toast(`Imported ${dataset.rows} records`); go(`#/datasets/${dataset.id}`);
    } catch (e) { fill(errorSlot, errorBox(e)); }
  } },
  h("h2", {}, "Upload training data"),
  h("p", { class: "muted small" }, "One record per line. Chat: ", h("code", {}, '{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}'),
    " · Prompt and completion: ", h("code", {}, '{"prompt":"…","completion":"…"}'), " · Text: ", h("code", {}, '{"text":"…"}'), ". CSV with the same column names works too."),
  h("div", { class: "form-grid" }, field("Name", name, "Uploading the same name again creates version 2, 3, …"), field("File", file),
    field("Format", format), field("Held-out share", share, "Kept out of training to measure held-out loss.")),
  errorSlot, h("button", { class: "primary", type: "submit" }, "Upload"));

  const hfRepo = h("input", { type: "text", placeholder: "owner/dataset" });
  const hfFile = h("input", { type: "text", placeholder: "data/train.jsonl" });
  const hfError = h("div");
  const hfForm = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    fill(hfError, h("div", { class: "muted" }, "Downloading and validating…"));
    try {
      const dataset = await post("/api/datasets/import-hf", { repo: hfRepo.value, file: hfFile.value, eval_fraction: Number(share.value) });
      toast(`Imported ${dataset.rows} records`); go(`#/datasets/${dataset.id}`);
    } catch (e) { fill(hfError, errorBox(e)); }
  } }, h("h2", {}, "Import from Hugging Face"),
  h("div", { class: "form-grid" }, field("Dataset repository", hfRepo), field("File in the repository", hfFile, ".jsonl, .json or .csv. Check the dataset's license first.")),
  hfError, h("button", { type: "submit" }, "Import"));

  return [
    head("Training data", "Every upload is validated, deduplicated, split into train and held-out sets, and stored as an immutable version with a content digest."),
    h("div", { class: "card" }, table([
      { label: "Name", render: (d) => h("a", { href: `#/datasets/${d.id}` }, d.name) },
      { label: "Version", render: (d) => `v${d.version}` },
      { label: "Format", key: "format" },
      { label: "Train", key: "train_rows", num: true },
      { label: "Held out", key: "eval_rows", num: true },
      { label: "Digest", render: (d) => h("code", { title: d.digest }, d.digest.slice(0, 12)) },
      { label: "Added", render: (d) => fmt.ago(d.created_at) },
    ], datasets, (d) => go(`#/datasets/${d.id}`))),
    h("div", { class: "grid two" }, upload, hfForm),
    h("p", { class: "muted small" }, `${suites.length} evaluation suite(s) are managed on the Evaluations page.`),
  ];
}

async function datasetPage(id) {
  const dataset = await get(`/api/datasets/${id}`);
  const state = { split: "train", offset: 0, q: "" };
  const list = h("div");
  const pager = h("div", { class: "row" });
  async function load() {
    const page = await get(`/api/datasets/${id}/items?split=${state.split}&offset=${state.offset}&limit=20&q=${encodeURIComponent(state.q)}`);
    fill(list, page.items.length ? h("div", {}, page.items.map((item, i) => h("details", { open: i < 3 ? true : null },
      h("summary", {}, `#${state.offset + i + 1} `, preview(item)), h("pre", {}, JSON.stringify(item, null, 2))))) : h("div", { class: "empty" }, "No matching records."));
    fill(pager, h("span", { class: "muted small" }, `${page.total} record(s)`), h("span", { class: "spacer" }),
      h("button", { disabled: state.offset === 0, onclick: () => { state.offset = Math.max(0, state.offset - 20); load(); } }, "Previous"),
      h("button", { disabled: state.offset + 20 >= page.total, onclick: () => { state.offset += 20; load(); } }, "Next"));
  }
  const search = h("input", { type: "text", placeholder: "Search records" });
  search.addEventListener("input", () => { clearTimeout(search.timer); search.timer = setTimeout(() => { state.q = search.value; state.offset = 0; load(); }, 250); });
  const split = select([{ value: "train", label: `Training (${dataset.train_rows})` }, { value: "eval", label: `Held out (${dataset.eval_rows})` }], "train",
    { onchange: (e) => { state.split = e.target.value; state.offset = 0; load(); } });
  await load();
  return [
    h("a", { class: "back", href: "#/datasets" }, "← Training data"),
    head(`${dataset.name} v${dataset.version}`, dataset.description || `${dataset.format} · imported from ${dataset.source}`,
      h("a", { class: "button primary", href: `#/runs/new?dataset=${dataset.id}` }, "Train on this")),
    h("div", { class: "stats" }, stat("Records", dataset.rows), stat("Training", dataset.train_rows), stat("Held out", dataset.eval_rows),
      stat("Format", dataset.format), stat("Digest", h("code", { title: dataset.digest }, dataset.digest.slice(0, 12)))),
    h("div", { class: "card" }, h("div", { class: "row", style: "margin-bottom:12px" }, h("div", { style: "flex:1;min-width:200px" }, search), split), list, pager),
  ];
}

function preview(item) {
  const text = item.messages ? item.messages.filter((m) => m.role === "user").map((m) => m.content).join(" / ") : item.prompt || item.text || "";
  return text.length > 110 ? `${text.slice(0, 110)}…` : text;
}

function stat(label, value) {
  return h("div", { class: "stat" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value));
}

async function recipesPage() {
  const recipes = await get("/api/recipes");
  return [
    head("Recipes", "A recipe is a reusable set of training settings. Runs copy the recipe when they start, so editing it later never changes past runs.",
      h("a", { class: "button primary", href: "#/recipes/new" }, "New recipe")),
    h("div", { class: "card" }, table([
      { label: "Name", render: (r) => h("a", { href: `#/recipes/${r.id}` }, r.name) },
      { label: "Method", render: (r) => (r.executor === "sft" ? (r.config.method === "lora" ? "LoRA" : "Full fine-tune") : "Simulated") },
      { label: "Providers", render: (r) => r.providers.join(", ") },
      { label: "Revision", key: "revision", num: true },
      { label: "Updated", render: (r) => fmt.ago(r.updated_at) },
    ], recipes, (r) => go(`#/recipes/${r.id}`))),
  ];
}

async function recipeEditor(id) {
  const [executors, suites, datasets, models] = await Promise.all([get("/api/executors"), get("/api/suites"), get("/api/datasets"), get("/api/models")]);
  const recipe = id ? await get(`/api/recipes/${id}`) : { name: "", description: "", executor: "sft", config: {}, providers: ["local", "runpod"] };
  const name = h("input", { type: "text", value: recipe.name, required: true });
  const description = h("textarea", { style: "min-height:60px;font-family:inherit" }, recipe.description);
  const executorSelect = select(executors.map((e) => ({ value: e.id, label: e.title })), recipe.executor);
  const suite = select([{ value: "", label: "None" }, ...suites.map((s) => ({ value: s.id, label: `${s.name} v${s.version} (${s.items} items)` }))], recipe.suite_id || "");
  const defaultDataset = select([{ value: "", label: "None" }, ...datasets.map((d) => ({ value: d.id, label: `${d.name} v${d.version}` }))], recipe.default_dataset_id || "");
  const defaultModel = select([{ value: "", label: "None" }, ...models.map((m) => ({ value: m.id, label: m.repo }))], recipe.default_model_id || "");
  const paramsSlot = h("div");
  const providersSlot = h("div", { class: "checks field" });
  let inputs = {};
  function drawParams() {
    const ex = executors.find((e) => e.id === executorSelect.value);
    inputs = {};
    const make = (p) => {
      const current = executorSelect.value === recipe.executor && recipe.config[p.name] !== undefined ? recipe.config[p.name] : p.default;
      let input;
      if (p.kind === "choice") input = select(p.choices.map((c) => ({ value: c, label: c })), current);
      else if (p.kind === "bool") input = h("input", { type: "checkbox", checked: current });
      else input = h("input", { type: p.kind === "str" ? "text" : "number", value: current, step: p.kind === "int" ? "1" : "any", min: p.minimum ?? null, max: p.maximum ?? null });
      inputs[p.name] = { input, param: p };
      return field(p.label, input, p.help);
    };
    fill(paramsSlot, h("p", { class: "muted small" }, ex.description),
      h("div", { class: "form-grid" }, ex.params.filter((p) => !p.advanced).map(make)),
      ex.params.some((p) => p.advanced) ? h("details", {}, h("summary", {}, "Advanced settings"),
        h("div", { class: "form-grid", style: "margin-top:12px" }, ex.params.filter((p) => p.advanced).map(make))) : null);
    fill(providersSlot, h("label", { style: "font-weight:550" }, "Allowed providers"),
      ex.providers.map((p) => h("label", {}, h("input", { type: "checkbox", value: p, checked: recipe.providers.includes(p) || null }), p === "local" ? "This computer" : "RunPod")));
  }
  executorSelect.addEventListener("change", drawParams);
  drawParams();
  const errorSlot = h("div");
  const form = h("form", { onsubmit: async (event) => {
    event.preventDefault();
    const config = {};
    for (const [key, { input, param }] of Object.entries(inputs)) config[key] = param.kind === "bool" ? input.checked : input.value;
    const body = { name: name.value, description: description.value, executor: executorSelect.value, config,
      providers: [...providersSlot.querySelectorAll("input:checked")].map((i) => i.value),
      suite_id: suite.value || null, default_dataset_id: defaultDataset.value || null, default_model_id: defaultModel.value || null };
    try {
      const saved = id ? await api("PUT", `/api/recipes/${id}`, body) : await post("/api/recipes", body);
      toast("Recipe saved"); go(`#/recipes/${saved.id}`);
    } catch (e) { fill(errorSlot, errorBox(e)); }
  } },
  h("div", { class: "card" }, h("div", { class: "form-grid" }, field("Name", name), field("Training method", executorSelect)), field("Description", description)),
  h("div", { class: "card" }, h("h2", {}, "Settings"), paramsSlot),
  h("div", { class: "card" }, h("h2", {}, "Defaults and evaluation"),
    h("div", { class: "form-grid" }, field("Evaluation suite", suite, "Every checkpoint is scored on it after training; the best one is selected."),
      field("Default dataset", defaultDataset), field("Default model", defaultModel)), providersSlot),
  errorSlot,
  h("div", { class: "row" }, h("button", { class: "primary", type: "submit" }, id ? "Save changes" : "Create recipe"),
    id ? h("button", { type: "button", class: "danger", onclick: async () => {
      if (await confirmDialog({ title: "Delete this recipe?", body: h("p", {}, "Past runs keep their own copy of the settings."), action: "Delete" })) {
        await api("DELETE", `/api/recipes/${id}`); go("#/recipes");
      }
    } }, "Delete") : null));
  return [h("a", { class: "back", href: "#/recipes" }, "← Recipes"),
    head(id ? recipe.name : "New recipe", id ? `Revision ${recipe.revision}` : "Choose a method, adjust the settings, and attach an evaluation suite."), form];
}

async function runsPage() {
  const runs = await get("/api/runs?kind=train");
  return [
    head("Runs", "Training runs, newest first. Active runs are listed at the top.", h("a", { class: "button primary", href: "#/runs/new" }, "New run")),
    h("div", { class: "card" }, table([
      { label: "Run", render: (r) => h("a", { href: `#/runs/${r.id}` }, r.name) },
      { label: "Status", render: (r) => badge(r.status) },
      { label: "Progress", render: (r) => (["queued", "starting", "running"].includes(r.status) ? progress(r.progress) : r.phase || "—") },
      { label: "Model", render: (r) => r.model_repo || "—" },
      { label: "Data", render: (r) => (r.dataset_name ? `${r.dataset_name} v${r.dataset_version}` : "—") },
      { label: "Where", render: (r) => (r.provider === "local" ? "This computer" : "RunPod") },
      { label: "Cost", render: (r) => fmt.usd(r.cost_usd, r.provider), num: true },
      { label: "Started", render: (r) => fmt.ago(r.started_at || r.created_at) },
    ], runs, (r) => go(`#/runs/${r.id}`))),
  ];
}

async function newRunPage(query) {
  const [system, models, recipes, datasets] = await Promise.all([get("/api/system"), get("/api/models"), get("/api/recipes"), get("/api/datasets")]);
  const executors = Object.fromEntries(system.executors.map((e) => [e.id, e]));
  if (!models.length || !recipes.length || !datasets.length) {
    return [head("New run", "A run needs a model, a recipe and a dataset."),
      h("div", { class: "card" }, h("ul", {},
        !models.length ? h("li", {}, h("a", { href: "#/models" }, "Add a model")) : null,
        !datasets.length ? h("li", {}, h("a", { href: "#/datasets" }, "Upload training data")) : null,
        !recipes.length ? h("li", {}, h("a", { href: "#/recipes/new" }, "Create a recipe")) : null),
        h("p", { class: "muted" }, "Or load the examples from the ", h("a", { href: "#/" }, "Get started"), " page."))];
  }
  const firstTrainable = models.find((m) => m.interface === "causal-lm");
  const state = { model: query.get("model") || firstTrainable?.id || "", recipe: "", dataset: query.get("dataset") || "", provider: "local", gpu: "", rate: null };
  const slots = { model: h("div"), recipe: h("div"), dataset: h("div"), provider: h("div"), runpod: h("div"), check: h("div"), error: h("div") };
  const name = h("input", { type: "text", placeholder: "Optional" });
  const costCap = h("input", { type: "number", min: "0", step: "0.5", value: "5" });
  const deadline = h("input", { type: "number", min: "0", step: "0.5", placeholder: "No deadline" });
  const shareToken = h("input", { type: "checkbox" });
  const submit = h("button", { class: "primary", type: "submit", disabled: true }, "Start run");
  let check = null;

  const recipeFits = (r, m) => !m || executors[r.executor]?.interfaces.includes(m.interface);
  function draw() {
    const model = models.find((m) => m.id === state.model);
    const usable = recipes.filter((r) => recipeFits(r, model));
    if (!usable.find((r) => r.id === state.recipe)) state.recipe = usable[0]?.id || "";
    const recipe = recipes.find((r) => r.id === state.recipe);
    if (recipe && !state.dataset && recipe.default_dataset_id) state.dataset = recipe.default_dataset_id;
    const ex = recipe && executors[recipe.executor];
    const fitting = datasets.filter((d) => !ex || ex.formats.includes(d.format));
    if (!fitting.find((d) => d.id === state.dataset)) state.dataset = fitting[0]?.id || "";
    const providers = recipe ? recipe.providers : ["local"];
    if (!providers.includes(state.provider)) state.provider = providers[0];
    fill(slots.model, field("1. Base model", select([{ value: "", label: "Choose a model" }, ...models.map((m) =>
      ({ value: m.id, label: `${m.repo} · ${fmt.params(m.parameters)}${m.interface === "causal-lm" ? "" : " (not trainable)"}` }))], state.model,
    { onchange: (e) => { state.model = e.target.value; draw(); } })));
    fill(slots.recipe, field("2. Recipe", select(usable.map((r) => ({ value: r.id, label: r.name })), state.recipe,
      { onchange: (e) => { state.recipe = e.target.value; draw(); } }), usable.length < recipes.length ? `${recipes.length - usable.length} recipe(s) hidden because they cannot train this model.` : null));
    fill(slots.dataset, field("3. Training data", select(fitting.map((d) => ({ value: d.id, label: `${d.name} v${d.version} · ${d.train_rows} records` })), state.dataset,
      { onchange: (e) => { state.dataset = e.target.value; draw(); } })));
    fill(slots.provider, field("4. Where to train", select(providers.map((p) => ({ value: p, label: p === "local" ? "This computer" : "RunPod (cloud GPU)" })), state.provider,
      { onchange: (e) => { state.provider = e.target.value; state.gpu = ""; draw(); } })));
    if (state.provider === "runpod") drawRunpod(); else fill(slots.runpod, );
    runCheck();
  }

  async function drawRunpod() {
    fill(slots.runpod, h("div", { class: "muted" }, "Loading RunPod GPUs…"));
    if (system.runpod.blockers.length) {
      fill(slots.runpod, h("div", { class: "notice warn" }, "RunPod is not ready:", h("ul", {}, system.runpod.blockers.map((b) => h("li", {}, b))),
        h("div", { class: "small" }, "See the RunPod guide in docs/runpod.md.")));
      return;
    }
    try {
      const minimum = check?.estimated_memory_gb || 0;
      const gpus = await get(`/api/providers/runpod/gpus?min_vram=${minimum}`);
      fill(slots.runpod, h("div", { class: "card" }, h("h2", {}, "Choose a GPU"),
        minimum ? h("p", { class: "muted small" }, `Showing GPUs with at least ${minimum} GB, a rough estimate for this model and recipe.`) : null,
        table([
          { label: "", render: (g) => h("input", { type: "radio", name: "gpu", value: g.id, disabled: !g.available || null, checked: state.gpu === g.id || null,
            onchange: () => { state.gpu = g.id; state.rate = g.hourly_rate_usd; runCheck(); } }) },
          { label: "GPU", key: "name" }, { label: "Memory", render: (g) => `${g.memory_gb ?? "?"} GB`, num: true },
          { label: "Price", render: (g) => (g.hourly_rate_usd ? `$${g.hourly_rate_usd.toFixed(2)}/h` : "—"), num: true },
          { label: "Stock", render: (g) => badge(g.available ? g.availability.toLowerCase() : "unavailable") },
        ], gpus.slice(0, 25)),
        h("div", { class: "form-grid", style: "margin-top:12px" }, field("Spending cap (USD)", costCap, "The run is stopped when estimated spend reaches this."),
          field("Deadline (hours)", deadline, "Optional emergency stop.")),
        h("div", { class: "checks" }, h("label", {}, shareToken, "Give the pod my Hugging Face token (needed only for gated or private models)"))));
    } catch (e) { fill(slots.runpod, errorBox(e)); }
  }

  async function runCheck() {
    if (!state.model || !state.recipe || !state.dataset) { submit.disabled = true; fill(slots.check, ); return; }
    try {
      check = await post("/api/compatibility", { model_id: state.model, recipe_id: state.recipe, dataset_id: state.dataset, provider: state.provider });
    } catch (e) { fill(slots.check, errorBox(e)); return; }
    fill(slots.check, 
      check.ok ? h("div", { class: "notice ok" }, "Ready to run.", check.estimated_memory_gb ? ` Rough memory need: ${check.estimated_memory_gb} GB.` : "") :
        h("div", { class: "notice bad" }, "This combination cannot run yet:", h("ul", {}, check.issues.map((i) => h("li", {}, i.message)))),
      check.warnings.map((w) => h("div", { class: "notice warn" }, w)));
    submit.disabled = !check.ok || (state.provider === "runpod" && !state.gpu);
  }

  const form = h("form", { onsubmit: async (event) => {
    event.preventDefault();
    const body = { model_id: state.model, recipe_id: state.recipe, dataset_id: state.dataset, provider: state.provider, name: name.value,
      deadline_hours: deadline.value || null };
    if (state.provider === "runpod") {
      const phrase = system.launch_confirmation;
      const ok = await confirmDialog({ title: "Start a billable RunPod GPU?", phrase, action: "Launch",
        body: h("div", {}, h("p", {}, `This creates a pod on RunPod at about $${(state.rate || 0).toFixed(2)} per hour, charged to your RunPod account.`),
          h("p", {}, `It stops when the run finishes, when you press Stop, or when estimated spend reaches $${Number(costCap.value || 0).toFixed(2)}.`)) });
      if (!ok) return;
      Object.assign(body, { gpu_type: state.gpu, cost_cap_usd: costCap.value, confirm: ok, accepted_hourly_rate_usd: state.rate, share_hf_token: shareToken.checked });
    }
    submit.disabled = true;
    try { const run = await post("/api/runs", body); go(`#/runs/${run.id}`); }
    catch (e) { fill(slots.error, errorBox(e)); submit.disabled = false; }
  } },
  h("div", { class: "card" }, h("div", { class: "form-grid" }, slots.model, slots.recipe, slots.dataset, slots.provider), field("Run name", name)),
  slots.runpod, slots.check, slots.error, submit);
  draw();
  return [h("a", { class: "back", href: "#/runs" }, "← Runs"),
    head("New run", "Choices are filtered so only combinations that can actually run are offered."), form];
}

async function runPage(id) {
  let run = await get(`/api/runs/${id}`);
  const events = await get(`/api/runs/${id}/events`);
  const metrics = [], logs = [];
  let resource = null;
  const absorb = (event) => {
    if (event.type === "metric") metrics.push(event.payload);
    else if (event.type === "log" || event.type === "failed") logs.push({ ts: event.ts, level: event.type === "failed" ? "error" : event.payload.level || "info",
      message: event.payload.message || event.payload.error });
    else if (event.type === "phase" && event.payload.message) logs.push({ ts: event.ts, level: "info", message: `${event.payload.phase}: ${event.payload.message}` });
    else if (event.type === "resource") resource = event.payload;
  };
  events.forEach(absorb);
  let lastSeq = events.length ? events[events.length - 1].seq : 0;
  const root = h("div");
  const draw = () => fill(root, ...[runView(run, metrics, logs, resource)].flat(Infinity).filter(Boolean));
  draw();
  if (!["completed", "failed", "cancelled"].includes(run.status)) {
    const source = new EventSource(`/api/runs/${id}/stream?after=${lastSeq}`);
    let pending = false;
    const refresh = async () => {
      if (pending) return;
      pending = true;
      setTimeout(async () => { pending = false; run = await get(`/api/runs/${id}`); draw(); }, 600);
    };
    source.onmessage = (message) => { const event = JSON.parse(message.data); lastSeq = event.seq; absorb(event); refresh(); };
    source.addEventListener("run", (message) => { Object.assign(run, JSON.parse(message.data)); refresh(); });
    source.addEventListener("end", () => { source.close(); refresh(); });
    cleanup.push(() => source.close());
  }
  return [h("a", { class: "back", href: run.kind === "train" ? "#/runs" : "#/evaluations" }, run.kind === "train" ? "← Runs" : "← Evaluations"), root];
}

function runSummary(run) {
  const where = run.provider === "local" ? "on this computer" : `on RunPod (${run.snapshot.provider.gpu_name || run.snapshot.provider.gpu_type})`;
  const started = run.started_at ? `Started ${fmt.date(run.started_at)} ${where}` : `Queued ${fmt.date(run.created_at)} to run ${where}`;
  const end = run.finished_at || Date.now() / 1000;
  const duration = run.started_at ? `, ${["completed", "failed", "cancelled"].includes(run.status) ? "took" : "running for"} ${fmt.duration(end - run.started_at)}` : "";
  const cost = run.provider === "local" ? "" : `, cost about ${fmt.usd(run.cost_usd)}${run.cost_cap_usd ? ` of a $${run.cost_cap_usd.toFixed(2)} cap` : ""}`;
  const outcome = { completed: run.best_step ? ` Finished; checkpoint ${run.best_step} was selected.` : " Finished.", failed: " It failed.", cancelled: " It was stopped." }[run.status] || "";
  return `${started}${duration}${cost}.${outcome}`;
}

function runView(run, metrics, logs, resource) {
  const active = ["queued", "starting", "running"].includes(run.status);
  const snapshot = run.snapshot;
  const actions = [];
  if (active) actions.push(h("button", { class: "danger", disabled: Boolean(run.stop_requested_at) || null, onclick: async () => {
    if (await confirmDialog({ title: "Stop this run?", body: h("p", {}, "The trainer saves its latest checkpoint and stops. Cloud resources are shut down."), action: "Stop run" })) {
      await post(`/api/runs/${run.id}/stop`); toast("Stopping…");
    }
  } }, run.stop_requested_at ? "Stopping…" : "Stop"));
  if (run.kind === "train" && run.status === "completed" && run.executor !== "simulate") {
    actions.push(h("a", { class: "button", href: `#/deploy?run=${run.id}` }, "Deploy"),
      h("a", { class: "button", href: `#/evaluations?run=${run.id}` }, "Evaluate"));
  }
  const heartbeat = active && run.heartbeat_at ? h("span", { class: "muted small" }, `last heartbeat ${fmt.ago(run.heartbeat_at)}`) : null;
  const evaluations = run.evaluations || [];
  const base = evaluations.find((e) => e.target === "base");
  const scorePoints = run.checkpoints.filter((c) => c.score !== null).map((c) => [c.step, c.score]);
  const lossPoints = metrics.filter((m) => typeof m.values.loss === "number").map((m) => [m.step, m.values.loss]);
  const evalLossPoints = run.checkpoints.filter((c) => c.eval_loss !== null).map((c) => [c.step, c.eval_loss]);
  const lastMetric = metrics[metrics.length - 1];
  const view = [
    head(run.name, null, ...actions),
    h("p", { class: "summary" }, runSummary(run)),
    h("div", { class: "row", style: "margin-bottom:14px" }, badge(run.status), run.phase ? h("span", { class: "muted" }, run.phase) : null,
      active ? h("div", { style: "flex:1;max-width:320px" }, progress(run.progress)) : null, heartbeat),
    run.error ? h("div", { class: `notice ${run.status === "failed" ? "bad" : "warn"}` }, h("pre", { style: "background:none;border:none;padding:0;max-height:240px" }, run.error)) : null,
    (snapshot.warnings || []).map((w) => h("div", { class: "notice warn" }, w)),
  ];
  if (run.kind === "train") {
    view.push(h("div", { class: "stats" },
      stat("Model", snapshot.model.repo), stat("Recipe", `${snapshot.recipe.name} (rev ${snapshot.recipe.revision})`),
      stat("Data", `${snapshot.dataset.name} v${snapshot.dataset.version}`),
      stat("Step", lastMetric ? lastMetric.step : "—"), stat("Loss", lastMetric ? fmt.num(lastMetric.values.loss) : "—"),
      stat("Best checkpoint", run.best_step ?? "—")));
    view.push(h("div", { class: "grid two" },
      h("div", { class: "card" }, h("h2", {}, "Training loss"), lineChart([{ name: "training loss", points: lossPoints }, ...(evalLossPoints.length ? [{ name: "held-out loss", points: evalLossPoints }] : [])])),
      h("div", { class: "card" }, h("h2", {}, "Suite score by checkpoint"), snapshot.suite
        ? lineChart([{ name: snapshot.suite.name, points: scorePoints }], { baseline: base ? base.metrics.score : null })
        : h("div", { class: "empty" }, "This recipe has no evaluation suite, so checkpoints are ranked by held-out loss."))));
    view.push(h("div", { class: "card" }, h("h2", {}, "Checkpoints"), table([
      { label: "Step", key: "step", num: true },
      { label: "Held-out loss", render: (c) => fmt.num(c.eval_loss), num: true },
      { label: "Suite score", render: (c) => fmt.pct(c.score), num: true },
      { label: "", render: (c) => (c.is_best ? h("span", { class: "badge ok" }, "selected") : "") },
      { label: "", render: (c) => (run.status === "completed" && run.executor !== "simulate" ? h("a", { href: `#/evaluations?run=${run.id}&step=${c.step}` }, "Evaluate") : "") },
    ], run.checkpoints), base ? h("p", { class: "muted small", style: "margin-top:8px" }, `Base model score on the same suite: ${fmt.pct(base.metrics.score)}.`) : null));
  }
  if (evaluations.length && run.kind === "evaluate") {
    const result = evaluations[0];
    view.push(h("div", { class: "stats" }, stat("Score", fmt.pct(result.metrics.score)), stat("Fully correct", fmt.pct(result.metrics.fully_correct)),
      stat("Items", result.metrics.items), stat("Target", result.target)));
    view.push(h("div", { class: "card" }, h("h2", {}, "Answers"), table([
      { label: "Item", key: "id" }, { label: "Output", render: (s) => h("code", {}, s.output) },
      { label: "Expected", render: (s) => h("code", {}, typeof s.expected === "string" ? s.expected : JSON.stringify(s.expected)) },
      { label: "Score", render: (s) => fmt.pct(s.score), num: true },
    ], result.samples || [])));
  }
  if (resource) view.push(h("div", { class: "card" }, h("h2", {}, "Hardware"), h("div", { class: "row small" },
    Object.entries(resource).map(([k, v]) => h("span", { class: "badge" }, `${k}: ${v}`)))));
  view.push(h("div", { class: "card" }, h("h2", {}, "Log"), logs.length ? h("div", { class: "log" }, logs.slice(-300).map((l) =>
    h("div", { class: l.level }, `${new Date(l.ts * 1000).toLocaleTimeString()}  ${l.message}`))) : h("div", { class: "muted" }, "No log lines yet.")));
  if (run.artifacts?.length) view.push(h("div", { class: "card" }, h("h2", {}, "Saved files"), table([
    { label: "File", render: (a) => h("code", {}, a.name) }, { label: "Kind", key: "kind" }, { label: "Size", render: (a) => fmt.bytes(a.bytes), num: true },
    { label: "SHA-256", render: (a) => h("code", { title: a.sha256 }, a.sha256.slice(0, 12)) },
    { label: "Verified", render: (a) => (a.verified ? h("span", { class: "badge ok" }, "yes") : h("span", { class: "badge warn" }, "no")) },
  ], run.artifacts.filter((a) => a.kind === "final" || run.artifacts.length < 40))));
  if (run.kind === "train" && run.status === "completed" && run.executor !== "simulate") view.push(publishCard(run));
  view.push(h("details", { class: "card" }, h("summary", {}, "Exact run configuration"), h("pre", { style: "margin-top:10px" }, JSON.stringify(snapshot, null, 2))));
  return view;
}

function publishCard(run) {
  const repo = h("input", { type: "text", placeholder: "your-name/my-fine-tuned-model" });
  const isPublic = h("input", { type: "checkbox" });
  const slot = h("div");
  return h("div", { class: "card" }, h("h2", {}, "Publish to Hugging Face"),
    h("p", { class: "muted small" }, "Uploads the selected checkpoint (and a model card) to a Hugging Face repository, private unless you choose otherwise. RunPod deployments pull the model from there."),
    (run.publications || []).map((p) => h("div", { class: "notice" }, badge(p.status), " ", h("a", { href: `https://huggingface.co/${p.repo}`, target: "_blank", rel: "noopener noreferrer" }, p.repo),
      p.revision ? h("code", {}, ` @ ${p.revision.slice(0, 10)}`) : null, p.error ? ` ${p.error}` : null)),
    h("div", { class: "form-grid" }, field("Repository", repo)), h("div", { class: "checks field" }, h("label", {}, isPublic, "Make it public")), slot,
    h("button", { onclick: async () => {
      const phrase = "PUBLISH";
      const ok = await confirmDialog({ title: `Upload to ${repo.value || "Hugging Face"}?`, phrase, action: "Publish",
        body: h("p", {}, `The model files will be uploaded to ${isPublic.checked ? "a public" : "a private"} repository using the server's HF_TOKEN.`) });
      if (!ok) return;
      try { await post(`/api/runs/${run.id}/publish`, { repo: repo.value, public: isPublic.checked, confirm: ok }); toast("Publishing started"); render(); }
      catch (e) { fill(slot, errorBox(e)); }
    } }, "Publish"));
}

async function evaluationsPage(query) {
  const [suites, models, runs, results, system] = await Promise.all([get("/api/suites"), get("/api/models"), get("/api/runs"), get("/api/evaluations"), get("/api/system")]);
  const trainRuns = runs.filter((r) => r.kind === "train" && r.status === "completed" && r.executor !== "simulate");
  const target = select([{ value: "base", label: "A base model" }, { value: "checkpoint", label: "A trained checkpoint" }], query.get("run") ? "checkpoint" : "base");
  const modelSelect = select(models.filter((m) => m.interface === "causal-lm").map((m) => ({ value: m.id, label: m.repo })), "");
  const runSelect = select(trainRuns.map((r) => ({ value: r.id, label: `${r.name} (best: step ${r.best_step ?? "?"})` })), query.get("run") || "");
  const step = h("input", { type: "number", min: "1", placeholder: "Best checkpoint", value: query.get("step") || "" });
  const suiteSelect = select(suites.map((s) => ({ value: s.id, label: `${s.name} v${s.version} (${s.items} items)` })), "");
  const maxItems = h("input", { type: "number", min: "0", value: "0" });
  const targetSlot = h("div");
  const drawTarget = () => fill(targetSlot, target.value === "base" ? field("Model", modelSelect) : h("div", { class: "form-grid" }, field("Training run", runSelect), field("Checkpoint step", step)));
  target.addEventListener("change", drawTarget);
  drawTarget();
  const slot = h("div");
  const form = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    const body = { target: target.value, suite_id: suiteSelect.value, provider: "local", config: { max_items: Number(maxItems.value) || 0 } };
    if (target.value === "base") body.model_id = modelSelect.value; else Object.assign(body, { run_id: runSelect.value, step: step.value || null });
    try { const run = await post("/api/evaluations", body); go(`#/runs/${run.id}`); } catch (e) { fill(slot, errorBox(e)); }
  } }, h("h2", {}, "Run an evaluation"),
  !system.ml_ready ? h("div", { class: "notice warn" }, "Evaluations generate text with the model, so they need the training libraries on this computer.") : null,
  h("div", { class: "form-grid" }, field("Evaluate", target), field("Suite", suiteSelect), field("Max items", maxItems, "0 means every item.")), targetSlot, slot,
  h("button", { class: "primary", type: "submit", disabled: !suites.length || null }, "Evaluate"));

  const suiteName = h("input", { type: "text", placeholder: "My checks" });
  const suiteFile = h("input", { type: "file", accept: ".jsonl,.json,.csv" });
  const suiteSlot = h("div");
  const suiteForm = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    if (!suiteFile.files[0]) return;
    const params = new URLSearchParams({ name: suiteName.value || suiteFile.files[0].name.replace(/\.[^.]+$/, ""), filename: suiteFile.files[0].name });
    try { await api("POST", `/api/suites?${params}`, undefined, suiteFile.files[0]); toast("Suite added"); render(); } catch (e) { fill(suiteSlot, errorBox(e)); }
  } }, h("h2", {}, "Add an evaluation suite"),
  h("p", { class: "muted small" }, "One item per line with a prompt (or messages) and the expected answer: ",
    h("code", {}, '{"prompt":"…","expected":"…","scorer":"exact"}'), ". Scorers: exact, contains, regex, json (field-by-field)."),
  h("div", { class: "form-grid" }, field("Name", suiteName), field("File", suiteFile)), suiteSlot, h("button", { type: "submit" }, "Add suite"));

  const bySuite = {};
  for (const row of results) (bySuite[row.suite_id] ||= []).push(row);
  return [
    head("Evaluations", "Score base models and checkpoints on the same suite. Results are only compared when the suite version matches exactly."),
    form,
    Object.entries(bySuite).map(([suiteId, rows]) => {
      const suite = suites.find((s) => s.id === suiteId);
      const best = new Map();
      for (const row of rows) {
        const key = `${row.model_repo}|${row.source_run_id || "base"}|${row.target}`;
        if (!best.has(key)) best.set(key, row);
      }
      // Simulated scores are placeholders, so they sort after every real result.
      const ranked = [...best.values()].sort((a, b) => Number(Boolean(a.metrics.simulated)) - Number(Boolean(b.metrics.simulated))
        || (b.metrics.score ?? -1) - (a.metrics.score ?? -1));
      return h("div", { class: "card" }, h("h2", {}, suite ? `${suite.name} v${suite.version}` : "Suite"), table([
        { label: "Model", render: (r) => r.model_repo || "—" },
        { label: "What", render: (r) => [r.target === "base" ? "base model" : r.target.replace("checkpoint:", "checkpoint "),
          r.metrics.simulated ? h("span", { class: "badge warn", style: "margin-left:6px" }, "simulated") : null] },
        { label: "From run", render: (r) => h("a", { href: `#/runs/${r.run_id}` }, r.run_name) },
        { label: "Score", render: (r) => h("strong", {}, fmt.pct(r.metrics.score)), num: true },
        { label: "Items", render: (r) => r.metrics.items ?? "—", num: true },
        { label: "When", render: (r) => fmt.ago(r.created_at) },
      ], ranked));
    }),
    h("div", { class: "card" }, h("h2", {}, "Suites"), table([
      { label: "Name", render: (s) => `${s.name} v${s.version}` }, { label: "Items", key: "items", num: true },
      { label: "Digest", render: (s) => h("code", {}, s.digest.slice(0, 12)) }, { label: "Added", render: (s) => fmt.ago(s.created_at) }], suites)),
    suiteForm,
  ];
}

async function deployPage(query) {
  const [deployments, runs, models, system] = await Promise.all([get("/api/deployments"), get("/api/runs?kind=train"), get("/api/models"), get("/api/system")]);
  const done = runs.filter((r) => r.status === "completed" && r.executor !== "simulate");
  const source = select([...done.map((r) => ({ value: `run:${r.id}`, label: `Fine-tuned: ${r.name}` })),
    ...models.filter((m) => m.interface === "causal-lm").map((m) => ({ value: `model:${m.id}`, label: `Base: ${m.repo}` }))], query.get("run") ? `run:${query.get("run")}` : "");
  const provider = select([{ value: "local", label: "This computer (for testing)" }, { value: "runpod", label: "RunPod GPU (vLLM, OpenAI-compatible)" }], "local");
  const runpodSlot = h("div");
  const gpu = h("input", { type: "text", placeholder: "GPU type id, e.g. from the New run page" });
  const cap = h("input", { type: "number", value: "5", min: "0" });
  const hours = h("input", { type: "number", value: "2", min: "0.25", step: "0.25" });
  const share = h("input", { type: "checkbox" });
  provider.addEventListener("change", () => fill(runpodSlot, provider.value === "runpod" ? h("div", {},
    system.runpod.blockers.filter((b) => !b.includes("PUBLIC_URL") && !b.includes("GATEWAY")).map((b) => h("div", { class: "notice warn" }, b)),
    h("p", { class: "muted small" }, "Fine-tuned models must be published to Hugging Face first; the pod downloads them from there."),
    h("div", { class: "form-grid" }, field("GPU type", gpu), field("Spending cap (USD)", cap), field("Stop automatically after (hours)", hours)),
    h("div", { class: "checks field" }, h("label", {}, share, "Give the pod my Hugging Face token (for private or gated models)"))) : ""));
  const slot = h("div");
  const form = h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    const [kind, id] = source.value.split(":");
    const body = { provider: provider.value, [kind === "run" ? "run_id" : "model_id"]: id };
    if (provider.value === "runpod") {
      let quote = null;
      try { quote = (await get("/api/providers/runpod/gpus")).find((g) => g.id === gpu.value); } catch (e) { fill(slot, errorBox(e)); return; }
      const ok = await confirmDialog({ title: "Start a billable RunPod server?", phrase: system.launch_confirmation, action: "Launch",
        body: h("p", {}, `About $${(quote?.hourly_rate_usd || 0).toFixed(2)}/hour until you stop it, it reaches $${cap.value}, or ${hours.value} hours pass.`) });
      if (!ok) return;
      Object.assign(body, { gpu_type: gpu.value, cost_cap_usd: cap.value, auto_stop_hours: hours.value, confirm: ok, share_hf_token: share.checked,
        accepted_hourly_rate_usd: quote?.hourly_rate_usd });
    }
    try { await post("/api/deployments", body); toast("Starting the model server…"); render(); } catch (e) { fill(slot, errorBox(e)); }
  } }, h("h2", {}, "New deployment"), h("div", { class: "form-grid" }, field("Model", source), field("Where", provider)), runpodSlot, slot,
  h("button", { class: "primary", type: "submit", disabled: !source.options.length || null }, "Deploy"));

  const ready = deployments.filter((d) => d.status === "ready");
  const playground = ready.length ? playgroundCard(ready) : h("div", { class: "card" }, h("h2", {}, "Playground"), h("div", { class: "muted" }, "Start a deployment to chat with it here."));
  if (deployments.some((d) => d.status === "starting")) {
    const timer = setTimeout(render, 3000);
    cleanup.push(() => clearTimeout(timer));
  }
  return [
    head("Deploy", "Serve a model on this computer to try it, or on a RunPod GPU behind an OpenAI-compatible endpoint."),
    h("div", { class: "card" }, table([
      { label: "Name", key: "name" }, { label: "Status", render: (d) => badge(d.status) },
      { label: "Model", render: (d) => d.adapter_repo || d.model_repo },
      { label: "Where", render: (d) => (d.provider === "local" ? "This computer" : "RunPod") },
      { label: "Endpoint", render: (d) => (d.provider === "runpod" ? h("code", {}, `${d.endpoint_url}/v1`) : h("span", { class: "muted small" }, "local only")) },
      { label: "", render: (d) => (["starting", "ready"].includes(d.status) ? h("button", { class: "danger", onclick: async (e) => {
        e.stopPropagation(); await post(`/api/deployments/${d.id}/stop`); toast("Stopped"); render(); } }, "Stop") : d.error ? h("span", { class: "muted small", title: d.error }, "see error") : "") },
    ], deployments)),
    h("div", { class: "grid two" }, form, playground),
  ];
}

function playgroundCard(ready) {
  const which = select(ready.map((d) => ({ value: d.id, label: d.name })), ready[0].id);
  const system = h("textarea", { style: "min-height:60px;font-family:inherit", placeholder: "Optional system prompt" });
  const input = h("textarea", { style: "min-height:70px;font-family:inherit", placeholder: "Write a message" });
  const log = h("div", { class: "chat" });
  const history = [];
  const send = h("button", { class: "primary", type: "submit" }, "Send");
  return h("form", { class: "card", onsubmit: async (event) => {
    event.preventDefault();
    if (!input.value.trim()) return;
    history.push({ role: "user", content: input.value });
    log.append(h("div", { class: "bubble user" }, input.value));
    input.value = "";
    send.disabled = true;
    try {
      const messages = (system.value.trim() ? [{ role: "system", content: system.value }] : []).concat(history);
      const reply = await post(`/api/deployments/${which.value}/chat`, { messages, max_tokens: 256 });
      const text = reply.choices[0].message.content;
      history.push({ role: "assistant", content: text });
      log.append(h("div", { class: "bubble assistant" }, text));
    } catch (e) { log.append(errorBox(e)); }
    send.disabled = false;
    log.scrollTop = log.scrollHeight;
  } }, h("h2", {}, "Playground"), field("Deployment", which), field("System prompt", system), log, field("Message", input),
  h("div", { class: "row" }, send, h("button", { type: "button", onclick: () => { history.length = 0; fill(log, ); } }, "Clear")));
}

async function resourcesPage() {
  const data = await get("/api/resources");
  const terminate = (provider, id) => async () => {
    const ok = await confirmDialog({ title: "Terminate this resource?", phrase: id, action: "Terminate",
      body: h("p", {}, provider === "runpod" ? "The pod and its container disk are deleted. Anything not uploaded is lost." : "The local process is killed.") });
    if (!ok) return;
    try { await post("/api/resources/terminate", { provider, id, confirm: ok }); toast("Terminated"); render(); } catch (e) { toast(e.message); }
  };
  return [
    head("Resources and spend", "Everything the workbench started, and any other RunPod pods on your account so nothing keeps billing unnoticed."),
    h("div", { class: "stats" }, stat("Estimated RunPod spend", `$${data.estimated_spend_usd.toFixed(2)}`),
      stat("Running now", data.tracked.filter((r) => !r.stopped_at).length), stat("Other RunPod pods", data.untracked_runpod.length)),
    data.runpod_error ? h("div", { class: "notice warn" }, `Could not list RunPod pods: ${data.runpod_error}`) : null,
    h("div", { class: "card" }, h("h2", {}, "Started by the workbench"), table([
      { label: "Provider", key: "provider" }, { label: "Id", render: (r) => h("code", {}, r.external_id) },
      { label: "For", render: (r) => (r.owner_kind === "run" ? h("a", { href: `#/runs/${r.owner_id}` }, "run") : "deployment") },
      { label: "State", render: (r) => badge(r.stopped_at ? "terminated" : r.state) },
      { label: "Rate", render: (r) => (r.provider === "local" ? "—" : `$${(r.hourly_rate_usd || 0).toFixed(2)}/h`), num: true },
      { label: "Started", render: (r) => fmt.ago(r.started_at) },
      { label: "", render: (r) => (!r.stopped_at ? h("button", { class: "danger", onclick: terminate(r.provider, r.external_id) }, "Terminate") : "") },
    ], data.tracked)),
    data.untracked_runpod.length ? h("div", { class: "card" }, h("h2", {}, "Other RunPod pods on your account"), table([
      { label: "Name", key: "name" }, { label: "Id", render: (r) => h("code", {}, r.id) }, { label: "State", render: (r) => badge(r.state) },
      { label: "Rate", render: (r) => (r.hourly_rate_usd ? `$${r.hourly_rate_usd.toFixed(2)}/h` : "—"), num: true },
      { label: "", render: (r) => h("button", { class: "danger", onclick: terminate("runpod", r.id) }, "Terminate") },
    ], data.untracked_runpod)) : null,
  ];
}

async function settingsPage() {
  const system = await get("/api/system");
  const row = (name, ok, detail) => h("tr", {}, h("td", {}, name), h("td", {}, ok === true ? h("span", { class: "badge ok" }, "ready") : ok === false ? h("span", { class: "badge warn" }, "not set up") : h("span", { class: "badge" }, "optional")), h("td", {}, detail));
  return [
    head("Settings", "Configuration comes from environment variables or a .env file in the data folder. Secrets stay on the server and are never sent to the browser."),
    h("div", { class: "card" }, h("table", {}, h("tbody", {},
      row("Local training", system.ml_ready, system.ml_ready ? `Using ${system.python}` : h("span", {}, "Install with ", h("code", {}, "pip install 'model-workbench[train]'"), " or set WORKBENCH_PYTHON")),
      row("Hugging Face token", system.hf_token || null, "HF_TOKEN: needed for gated models and publishing"),
      row("Publishing", system.hf_publishing_enabled || null, "WORKBENCH_HF_PUBLISHING_ENABLED=1"),
      row("RunPod", system.runpod.blockers.length ? false : true, system.runpod.blockers.length ? h("ul", {}, system.runpod.blockers.map((b) => h("li", {}, b))) : `${system.runpod.cloud} cloud, image ${system.runpod.train_image}`)))),
    h("div", { class: "card" }, h("h2", {}, "Where things are"), h("p", {}, "Data folder: ", h("code", {}, system.home)),
      h("p", { class: "muted" }, "Run `workbench doctor` in a terminal for a full check. See docs/runpod.md for RunPod setup."), h("p", { class: "muted small" }, `Version ${system.version}`)),
  ];
}

// ------------------------------------------------------------------ router
function go(hash) { if (location.hash === hash) render(); else location.hash = hash; }

const routes = [
  [/^#?\/?$/, homePage], [/^#\/models$/, modelsPage], [/^#\/datasets$/, datasetsPage], [/^#\/datasets\/(\w+)$/, datasetPage],
  [/^#\/recipes$/, recipesPage], [/^#\/recipes\/new$/, () => recipeEditor(null)], [/^#\/recipes\/(\w+)$/, recipeEditor],
  [/^#\/runs$/, runsPage], [/^#\/runs\/new$/, newRunPage], [/^#\/runs\/(\w+)$/, runPage], [/^#\/evaluations$/, evaluationsPage],
  [/^#\/deploy$/, deployPage], [/^#\/resources$/, resourcesPage], [/^#\/settings$/, settingsPage],
];

async function render() {
  cleanup.forEach((fn) => fn());
  cleanup = [];
  const [path, search] = (location.hash || "#/").split("?");
  const query = new URLSearchParams(search || "");
  for (const link of document.querySelectorAll("#nav a")) link.classList.toggle("active", path.startsWith(link.getAttribute("href")));
  for (const [pattern, page] of routes) {
    const match = path.match(pattern);
    if (!match) continue;
    try {
      const content = await page(match[1] && pattern.source.includes("(\\w+)") ? match[1] : query, query);
      fill(app, ...[content].flat(Infinity).filter(Boolean));
    } catch (error) {
      fill(app, h("div", { class: "notice bad" }, `Could not load this page: ${error.message}`));
    }
    return;
  }
  fill(app, h("div", { class: "empty" }, "Page not found. ", h("a", { href: "#/" }, "Go home")));
}

window.addEventListener("hashchange", render);
render();
