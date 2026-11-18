// Web UI (PoC) for the visual clothing search API. Uses only public endpoints:
// GET /health, GET /filters, POST /detect (step 1), POST /search (step 2), GET /images/...
"use strict";

const CATEGORY_UK = {
  "t-shirt": "Футболка / топ", shirt: "Сорочка", blouse: "Блуза", sweatshirt: "Світшот", sweater: "Светр",
  cardigan: "Кардиган", vest: "Жилет / безрукавка", jacket: "Куртка / жакет", coat: "Пальто", cape: "Накидка",
  pants: "Штани", shorts: "Шорти", skirt: "Спідниця", tights: "Колготки", dress: "Сукня", jumpsuit: "Комбінезон",
  shoes: "Взуття", sock: "Шкарпетки", hat: "Головний убір", scarf: "Шарф",
};
const COLOR_UK = {
  black: "чорний", white: "білий", gray: "сірий", beige: "бежевий", brown: "коричневий", red: "червоний",
  orange: "помаранчевий", yellow: "жовтий", green: "зелений", blue: "синій", purple: "фіолетовий", pink: "рожевий",
};
const COLOR_CSS = {
  black: "#1b1b1b", white: "#ffffff", gray: "#9a9a9a", beige: "#e3d3b5", brown: "#7a5134", red: "#c8312b",
  orange: "#ec8a2c", yellow: "#f2d33c", green: "#3f8f4f", blue: "#2f5fb3", purple: "#7b4fa8", pink: "#ec8fb5",
};
const ERRORS_UK = {
  invalid_image: "Не вдалося прочитати зображення (потрібен JPEG або PNG до 10 МБ).",
  invalid_filters: "Некоректні фільтри.",
  invalid_request: "Некоректний запит.",
  service_unavailable: "Пошуковий індекс (Qdrant) зараз недоступний.",
};

const $ = (id) => document.getElementById(id);
const state = { file: null, imageId: null, imageSize: null, items: [], selected: null, busy: false };

const catLabel = (c) => CATEGORY_UK[c] || (c ? c[0].toUpperCase() + c.slice(1) : "—");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

class ApiError extends Error {
  constructor(status, body) {
    const detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? "");
    super(ERRORS_UK[body?.error] ? `${ERRORS_UK[body.error]} ${detail}` : detail || `HTTP ${status}`);
    this.status = status;
    this.code = body?.error;
  }
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, body);
  return body;
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 6000);
}

// --- service status and filter options ---------------------------------------------------------

async function loadStatus() {
  const el = $("status");
  try {
    const res = await fetch("/health");
    const h = await res.json();
    const q = h.components.qdrant;
    const ok = h.status === "ok";
    el.innerHTML = `<span class="dot ${ok ? "ok" : "bad"}"></span>${ok ? "Працює" : "Обмежено"} · колекція <b>${esc(q.collection)}</b>` +
      (q.points != null ? ` · ${q.points.toLocaleString("uk-UA")} зображень` : "");
  } catch {
    el.innerHTML = `<span class="dot bad"></span>Сервіс недоступний`;
  }
  try {
    const f = await api("/filters");
    const model = f.embedding_model.replace("hf-hub:", "") + (f.finetuned_weights ? " (донавчена)" : "");
    el.innerHTML += `<br>модель ${esc(model)}`;
    fillFilters(f);
  } catch { /* filters stay empty */ }
}

function fillFilters(f) {
  const cat = $("f-category");
  for (const c of [...(f.values.category || [])].sort((a, b) => catLabel(a).localeCompare(catLabel(b), "uk"))) {
    cat.add(new Option(catLabel(c), c));
  }
  const brand = $("f-brand");
  for (const b of [...(f.values.brand || [])].sort()) brand.add(new Option(b, b));
  const colors = $("f-color");
  const order = Object.keys(COLOR_CSS);
  for (const c of [...(f.values.color || [])].sort((a, b) => order.indexOf(a) - order.indexOf(b))) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "swatch";
    b.dataset.color = c;
    b.title = COLOR_UK[c] || c;
    b.setAttribute("aria-label", b.title);
    b.setAttribute("aria-pressed", "false");
    b.style.background = COLOR_CSS[c] || "#ccc";
    b.onclick = () => {
      b.classList.toggle("active");
      b.setAttribute("aria-pressed", b.classList.contains("active"));
    };
    colors.append(b);
  }
  const price = f.ranges.price;
  if (price) {
    $("f-price-min").placeholder = `від ${Math.floor(price[0])}`;
    $("f-price-max").placeholder = `до ${Math.ceil(price[1])}`;
  }
}

function currentFilters() {
  const f = {};
  if ($("f-category").value) f.category = $("f-category").value;
  if ($("f-brand").value) f.brand = $("f-brand").value;
  const colors = [...document.querySelectorAll(".swatch.active")].map((b) => b.dataset.color);
  if (colors.length) f.color = colors;
  const lo = parseFloat($("f-price-min").value), hi = parseFloat($("f-price-max").value);
  if (!isNaN(lo) || !isNaN(hi)) {
    f.price = {};
    if (!isNaN(lo)) f.price.gte = lo;
    if (!isNaN(hi)) f.price.lte = hi;
  }
  return f;
}

// --- step 1: photo upload and detection --------------------------------------------------------

async function setFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) return toast("Підтримуються лише JPEG і PNG.");
  state.file = file;
  const url = URL.createObjectURL(file);
  $("photo").src = url;
  $("stage").hidden = false;
  $("drop").classList.add("has-image");
  $("other-photo").hidden = false;
  $("boxes").innerHTML = "";
  setItems([], null);
  $("detect-info").textContent = "Шукаю речі на фото…";
  await detect();
}

async function detect() {
  const form = new FormData();
  form.append("file", state.file);
  try {
    const d = await api("/detect", { method: "POST", body: form });
    state.imageId = d.image_id;
    state.imageSize = d.image_size;
    setItems(d.items, d.default_item_id);
    $("detect-info").textContent = d.items.length
      ? `Знайдено речей: ${d.items.length} · ${Math.round(d.processing_time_ms)} мс. Оберіть річ у списку, на фото або нижче.`
      : `Одяг не знайдено (${Math.round(d.processing_time_ms)} мс) — пошук буде за всім фото.`;
    return d;
  } catch (e) {
    state.imageId = null;
    $("detect-info").textContent = "";
    toast(e.message);
    $("search").disabled = true;
    throw e;
  }
}

function setItems(items, defaultId) {
  state.items = items;
  const sel = $("item");
  sel.innerHTML = "";
  items.forEach((it) => sel.add(new Option(`${catLabel(it.category)} · ${Math.round(it.confidence * 100)}%`, String(it.item_id))));
  if (state.file) sel.add(new Option("Усе фото (без вирізання речі)", "full"));
  else sel.add(new Option("Спершу завантажте фото", ""));
  sel.disabled = !state.file;

  const box = $("items");
  box.innerHTML = "";
  for (const it of items) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.dataset.id = it.item_id;
    b.innerHTML = `<img src="${it.thumbnail}" alt=""><span>${esc(catLabel(it.category))}<br><span class="conf">${Math.round(it.confidence * 100)}%</span></span>`;
    b.onclick = () => select(String(it.item_id));
    box.append(b);
  }
  drawBoxes();
  select(defaultId != null ? String(defaultId) : state.file ? "full" : null);
  $("search").disabled = !state.imageId;
}

function drawBoxes() {
  const svg = $("boxes");
  svg.innerHTML = "";
  if (!state.imageSize) return;
  const [w, h] = state.imageSize;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("preserveAspectRatio", "none");
  const fontScale = w / Math.max(1, $("photo").clientWidth || w);
  // Larger boxes first so that smaller ones stay clickable on top.
  const sorted = [...state.items].sort((a, b) => area(b.box) - area(a.box));
  for (const it of sorted) {
    const [x1, y1, x2, y2] = it.box;
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    Object.entries({ x: x1, y: y1, width: x2 - x1, height: y2 - y1, rx: 6 * fontScale }).forEach(([k, v]) => r.setAttribute(k, v));
    r.dataset.id = it.item_id;
    r.addEventListener("click", (ev) => { ev.preventDefault(); select(String(it.item_id)); });
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", x1 + 6 * fontScale);
    t.setAttribute("y", y1 + 18 * fontScale);
    t.style.fontSize = `${13 * fontScale}px`;
    t.style.strokeWidth = `${3 * fontScale}px`;
    t.textContent = catLabel(it.category);
    svg.append(r, t);
  }
  markActive();
}

const area = ([x1, y1, x2, y2]) => (x2 - x1) * (y2 - y1);

function select(id) {
  state.selected = id;
  if (id != null) $("item").value = id;
  markActive();
}

function markActive() {
  document.querySelectorAll("#boxes rect, #items .chip").forEach((el) => el.classList.toggle("active", el.dataset.id === state.selected));
}

// --- step 2: search ----------------------------------------------------------------------------

async function search() {
  if (state.busy || !state.imageId) return;
  state.busy = true;
  $("search").disabled = true;
  showSkeleton(parseInt($("k").value, 10));
  const send = () => {
    const form = new FormData();
    form.append("image_id", state.imageId);
    form.append("item_id", state.selected ?? "full");
    form.append("k", $("k").value);
    const filters = currentFilters();
    if (Object.keys(filters).length) form.append("filters", JSON.stringify(filters));
    return api("/search", { method: "POST", body: form });
  };
  try {
    let r;
    try {
      r = await send();
    } catch (e) {
      if (e.code !== "image_not_found") throw e;
      const chosen = state.selected; // image_id expired (10 min): detect again, keep the chosen item
      await detect();
      if (chosen === "full" || state.items.some((it) => String(it.item_id) === chosen)) select(chosen);
      r = await send();
    }
    showResults(r);
  } catch (e) {
    $("grid").innerHTML = "";
    message(e.message, true);
  } finally {
    state.busy = false;
    $("search").disabled = !state.imageId;
  }
}

function showSkeleton(n) {
  message("");
  $("timing").textContent = "";
  $("grid").innerHTML = Array.from({ length: Math.min(n, 12) }, () => `<div class="card skeleton"><div class="pic"></div><div class="body"></div></div>`).join("");
}

function message(text, error = false) {
  const m = $("message");
  m.textContent = text;
  m.hidden = !text;
  m.classList.toggle("error", error);
}

function showResults(r) {
  const stages = Object.entries(r.timings_ms || {}).map(([k, v]) => `${STAGE_UK[k] || k} ${Math.round(v)}`).join(" · ");
  $("timing").textContent = `${Math.round(r.processing_time_ms)} мс${stages ? ` (${stages})` : ""}`;
  if (!r.results.length) {
    $("grid").innerHTML = "";
    return message("Нічого не знайдено. Спробуйте послабити фільтри.");
  }
  message("");
  const top = r.results[0].score;
  $("grid").innerHTML = r.results.map((h, i) => card(h, i + 1, top)).join("");
}

const STAGE_UK = { decode: "декодування", detection: "детекція", extraction: "вирізання", embedding: "вектор", search: "пошук" };

function card(h, rank, top) {
  const m = h.metadata || {};
  const img = m.image_url ? `/images/${m.image_url.split("/").map(encodeURIComponent).join("/")}` : "";
  const color = m.color ? `<span><span class="dotc" style="background:${COLOR_CSS[m.color] || "#ccc"}"></span>${esc(COLOR_UK[m.color] || m.color)}</span>` : "<span></span>";
  const price = m.price != null ? `<span class="price-tag">${Number(m.price).toFixed(2)} у.о.</span>` : "";
  const pct = Math.max(0, Math.min(100, (h.score / Math.max(top, 1e-6)) * 100));
  return `<article class="card">
    <div class="pic">${img ? `<img src="${img}" alt="${esc(catLabel(m.category))}" loading="lazy">` : ""}<span class="rank">#${rank}</span></div>
    <div class="body">
      <div class="title">${esc(catLabel(m.category))}</div>
      <div class="row">${color}${price}</div>
      <div class="row"><span>${esc(m.brand || "")}</span><span title="Косинусна подібність">${h.score.toFixed(3)}</span></div>
      <div class="score"><i style="width:${pct}%"></i></div>
      <div class="pid" title="${esc(h.product_id)}">${esc(h.product_id)}</div>
    </div>
  </article>`;
}

// --- wiring ------------------------------------------------------------------------------------

function init() {
  const drop = $("drop"), input = $("file");
  input.onchange = () => setFile(input.files[0]);
  drop.addEventListener("click", (e) => {
    if (drop.classList.contains("has-image")) e.preventDefault(); // clicks on the photo select boxes
  });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
  document.addEventListener("paste", (e) => {
    const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
    if (f) setFile(f);
  });
  $("photo").addEventListener("load", drawBoxes);
  window.addEventListener("resize", drawBoxes);
  $("item").onchange = (e) => select(e.target.value);
  $("search").onclick = search;
  $("reset").onclick = () => {
    $("f-category").value = "";
    $("f-brand").value = "";
    $("f-price-min").value = "";
    $("f-price-max").value = "";
    document.querySelectorAll(".swatch.active").forEach((b) => { b.classList.remove("active"); b.setAttribute("aria-pressed", "false"); });
  };
  // Changing the photo: a "Інше фото" link under the image.
  const other = document.createElement("button");
  other.type = "button";
  other.className = "ghost small";
  other.textContent = "Інше фото";
  other.style.marginTop = "8px";
  other.id = "other-photo";
  other.hidden = true;
  other.onclick = () => input.click();
  $("detect-info").after(other);
  loadStatus();
}

init();
