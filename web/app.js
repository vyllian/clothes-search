// Web UI (PoC) for the visual clothing search API. Uses only public endpoints:
// GET /health, GET /filters, POST /detect (step 1), POST /search (step 2), GET /images/...
"use strict";

const CATEGORY_UK = {
  "t-shirt": "Футболка / топ", shirt: "Сорочка", blouse: "Блуза", sweatshirt: "Світшот", sweater: "Светр",
  cardigan: "Кардиган", vest: "Жилет / безрукавка", jacket: "Куртка / жакет", coat: "Пальто", cape: "Накидка",
  pants: "Штани", shorts: "Шорти", skirt: "Спідниця", tights: "Колготки", dress: "Сукня", jumpsuit: "Комбінезон",
  shoes: "Взуття", sock: "Шкарпетки", hat: "Головний убір", scarf: "Шарф",
};
const CATEGORY_PLURAL_UK = {
  "t-shirt": "футболки й топи", shirt: "сорочки", blouse: "блузи", sweatshirt: "світшоти", sweater: "светри",
  cardigan: "кардигани", vest: "жилети", jacket: "куртки й жакети", coat: "пальта", cape: "накидки",
  pants: "штани", shorts: "шорти", skirt: "спідниці", tights: "колготки", dress: "сукні", jumpsuit: "комбінезони",
  shoes: "взуття", sock: "шкарпетки", hat: "головні убори", scarf: "шарфи",
};
// Labels for the detector's own classes (DeepFashion2), more precise than the canonical category.
const DETECTOR_UK = {
  short_sleeved_shirt: "Топ з коротким рукавом", long_sleeved_shirt: "Топ з довгим рукавом",
  short_sleeved_outwear: "Верхній одяг", long_sleeved_outwear: "Верхній одяг", vest: "Жилет / безрукавка",
  sling: "Топ на бретелях", shorts: "Шорти", trousers: "Штани", skirt: "Спідниця",
  short_sleeved_dress: "Сукня", long_sleeved_dress: "Сукня з довгим рукавом", vest_dress: "Сукня-сарафан",
  sling_dress: "Сукня на бретелях",
};
const itemLabel = (it) => DETECTOR_UK[it.detector_class] || catLabel(it.category);
const COLOR_UK = {
  black: "чорний", white: "білий", gray: "сірий", beige: "бежевий", brown: "коричневий", red: "червоний",
  orange: "помаранчевий", yellow: "жовтий", green: "зелений", blue: "синій", purple: "фіолетовий", pink: "рожевий",
};
const COLOR_CSS = {
  black: "#1b1b1b", white: "#ffffff", gray: "#a3a3a3", beige: "#e6d6ba", brown: "#7a5134", red: "#d23a2f",
  orange: "#f08a35", yellow: "#f2d33c", green: "#4a9a5c", blue: "#3566c4", purple: "#8457b3", pink: "#ef97bb",
};
const ERRORS_UK = {
  invalid_image: "Не вдалося прочитати зображення (потрібен JPEG або PNG до 10 МБ).",
  invalid_filters: "Некоректні фільтри.",
  invalid_request: "Некоректний запит.",
  service_unavailable: "Пошуковий індекс (Qdrant) зараз недоступний.",
};
// Body-zone groups (core/categories.py CATEGORY_GROUPS): the detector vocabulary is coarser than catalog
// labels (e.g. DeepFashion2 "short_sleeved_shirt" -> shirt, while the DF2 catalog says t-shirt).
const CATEGORY_GROUPS = {
  upper: ["t-shirt", "shirt", "blouse", "sweatshirt", "sweater", "cardigan", "vest", "jacket", "coat", "cape"],
  lower: ["pants", "shorts", "skirt", "tights"],
  full: ["dress", "jumpsuit"],
};
const GROUP_UK = { upper: "речі для верху", lower: "речі для низу", full: "сукні й комбінезони" };
const GENDER_UK = { women: "Жінкам", men: "Чоловікам", kids: "Дітям", unisex: "Унісекс" };
const SHOP_UK = { hm: "H&M", myntra: "Myntra" };
const CURRENCY = { INR: "₹", USD: "$", EUR: "€", UAH: "₴" };
const isShopCatalog = (sources) => sources.some((s) => s in SHOP_UK);
// Real shop price with its currency; demo catalogs have generated prices in arbitrary units.
function money(m, digits = 0) {
  if (m.price == null) return "";
  const v = Number(m.price);
  const sym = CURRENCY[m.currency];
  return sym ? `${sym}${v.toLocaleString("uk-UA", { maximumFractionDigits: digits })}` : `${v.toFixed(digits)} у.о.`;
}
const productTitle = (m) => m.title || catLabel(m.category);
const STAGE_UK = { decode: "декодування", detection: "детекція", extraction: "вирізання", embedding: "вектор", search: "пошук" };

const $ = (id) => document.getElementById(id);
const state = { results: [], file: null, imageId: null, imageSize: null, items: [], selected: null, busy: false, catalogCategories: new Set() };

const catLabel = (c) => CATEGORY_UK[c] || (c ? c[0].toUpperCase() + c.slice(1) : "—");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
const area = ([x1, y1, x2, y2]) => (x2 - x1) * (y2 - y1);
const selectedItem = () => state.items.find((it) => String(it.item_id) === state.selected) || null;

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
  const row = (k, v) => `<div class="pop-row"><span>${k}</span><b>${v}</b></div>`;
  const rows = [];
  let ok = false;
  try {
    const h = await (await fetch("/health")).json();
    const q = h.components.qdrant;
    ok = h.status === "ok";
    rows.push(`<div class="pop-row"><span><span class="dot ${ok ? "ok" : "bad"}"></span>Сервіс</span><b>${ok ? "онлайн" : "обмежено"}</b></div>`);
    rows.push(row("Каталог", esc(q.collection)));
    if (q.points != null) rows.push(row("Фото в індексі", q.points.toLocaleString("uk-UA")));
  } catch {
    rows.push(`<div class="pop-row"><span><span class="dot bad"></span>Сервіс</span><b>недоступний</b></div>`);
  }
  try {
    const f = await api("/filters");
    rows.push(row("Модель", f.finetuned_weights ? "донавчена" : "базова"));
    fillFilters(f);
  } catch { /* filters stay empty */ }
  $("status").innerHTML = rows.join("");
  $("status-dot").className = `dot ${ok ? "ok" : "bad"}`;
}

function fillFilters(f) {
  state.catalogCategories = new Set(f.values.category || []);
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
  $("price-field").hidden = !price;

  const genders = (f.values.gender || []).filter((g) => g in GENDER_UK);
  for (const g of Object.keys(GENDER_UK).filter((g) => genders.includes(g))) $("f-gender").add(new Option(GENDER_UK[g], g));
  const sources = f.values.source_dataset || [];
  const shopSources = sources.filter((s) => s in SHOP_UK);
  for (const s of shopSources) $("f-source").add(new Option(SHOP_UK[s], s));
  $("f-gender-wrap").hidden = genders.length < 2;
  $("f-source-wrap").hidden = shopSources.length < 2;
  $("shop-filters").hidden = $("f-gender-wrap").hidden && $("f-source-wrap").hidden;
  if (isShopCatalog(sources)) {
    const shops = shopSources.map((x) => SHOP_UK[x]).join(" і ");
    $("price-label").textContent = shopSources.includes("hm") ? "Ціна, ₹ (є лише в Myntra)" : "Ціна, ₹";
    $("catalog-note").textContent = `Справжні товари ${shops}: назви, бренди й кольори${price ? ", ціни" : ""} — з даних `
      + `магазин${shopSources.length > 1 ? "ів" : "у"}${price ? "" : " (цін у датасеті немає)"}. Посилання на сторінки товарів можуть бути вже неактуальні.`;
  }
  updateCategorySwitch();
}

// The category comes from the chosen item; the switch only decides whether to restrict to it.
// Exact catalog category when the catalog has it, otherwise the catalog categories of the same body zone.
function itemScope(it) {
  if (!it) return null;
  if (state.catalogCategories.has(it.category)) {
    return { values: [it.category], label: CATEGORY_PLURAL_UK[it.category] || catLabel(it.category).toLowerCase() };
  }
  const group = Object.keys(CATEGORY_GROUPS).find((g) => CATEGORY_GROUPS[g].includes(it.category));
  const values = group ? CATEGORY_GROUPS[group].filter((c) => state.catalogCategories.has(c)) : [];
  return values.length ? { values, label: GROUP_UK[group] } : null;
}

function categoryFilter() {
  const scope = itemScope(selectedItem());
  if (!scope || !$("same-cat").checked) return null;
  return scope.values.length === 1 ? scope.values[0] : scope.values;
}

function currentFilters() {
  const f = {};
  const cat = categoryFilter();
  if (cat) f.category = cat;
  if ($("f-brand").value) f.brand = $("f-brand").value;
  if ($("f-gender").value) f.gender = $("f-gender").value;
  if ($("f-source").value) f.source_dataset = $("f-source").value;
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

function updateCategorySwitch() {
  const scope = itemScope(selectedItem());
  $("same-cat-wrap").hidden = !scope;
  if (scope) $("same-cat-label").textContent = `Шукати лише ${scope.label}`;
}

// --- step 1: photo upload and detection --------------------------------------------------------

async function setFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) return toast("Підтримуються лише JPEG і PNG.");
  state.file = file;
  $("photo").src = URL.createObjectURL(file);
  $("stage").hidden = false;
  $("drop").classList.add("has-image");
  document.body.classList.add("has-photo");
  $("other-photo").hidden = false;
  $("boxes").innerHTML = "";
  state.imageSize = null;
  setItems([], null);
  $("detect-info").textContent = "Шукаю речі на фото…";
  await detect().catch(() => {});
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
      ? `Знайдено речей: ${d.items.length} · ${Math.round(d.processing_time_ms)} мс. Оберіть потрібну на фото або в списку.`
      : `Одяг не знайдено (${Math.round(d.processing_time_ms)} мс) — шукатимемо за всім фото.`;
    return d;
  } catch (e) {
    state.imageId = null;
    $("detect-info").textContent = "";
    $("search").disabled = true;
    toast(e.message);
    throw e;
  }
}

function setItems(items, defaultId) {
  state.items = items;
  const sel = $("item");
  sel.innerHTML = "";
  items.forEach((it) => sel.add(new Option(`${itemLabel(it)} · ${Math.round(it.confidence * 100)}%`, String(it.item_id))));
  sel.add(state.file ? new Option("Усе фото (без вирізання речі)", "full") : new Option("Спершу завантажте фото", ""));
  sel.disabled = !state.file;

  const box = $("items");
  box.innerHTML = "";
  for (const it of items) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.dataset.id = it.item_id;
    b.innerHTML = `<img src="${it.thumbnail}" alt=""><span class="t">${esc(itemLabel(it))}<small>${Math.round(it.confidence * 100)}% впевненості</small></span>`;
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
  const s = w / Math.max(1, $("photo").clientWidth || w); // image pixels per screen pixel
  const NS = "http://www.w3.org/2000/svg";
  const make = (tag, attrs) => {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    return el;
  };
  // Larger boxes first so that smaller ones stay clickable on top; labels last.
  const sorted = [...state.items].sort((a, b) => area(b.box) - area(a.box));
  for (const it of sorted) {
    const [x1, y1, x2, y2] = it.box;
    const r = make("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, rx: 10 * s });
    r.dataset.id = it.item_id;
    r.addEventListener("click", (ev) => { ev.preventDefault(); select(String(it.item_id)); });
    svg.append(r);
  }
  // Labels: smaller boxes first (their corner is often covered by a larger box, e.g. a top under a
  // dress); a label that would collide with an earlier one moves to the bottom of its box.
  const tags = [], placed = [];
  for (const it of [...sorted].reverse()) {
    const [x1, y1, , y2] = it.box;
    const label = itemLabel(it);
    const g = make("g", { class: "tag" });
    g.dataset.id = it.item_id;
    const tw = (label.length * 6.6 + 16) * s, th = 22 * s;
    const tx = Math.min(x1 + 6 * s, w - tw - 2 * s);
    const hits = (y) => placed.some((p) => tx < p.x + p.w && p.x < tx + tw && y < p.y + p.h && p.y < y + th);
    let ty = Math.max(y1 + 6 * s, 2 * s);
    if (hits(ty)) ty = Math.max(y2 - th - 6 * s, 2 * s);
    placed.push({ x: tx, y: ty, w: tw, h: th });
    g.append(make("rect", { x: tx, y: ty, width: tw, height: th, rx: th / 2 }));
    const t = make("text", { x: tx + 8 * s, y: ty + 15 * s });
    t.style.fontSize = `${12 * s}px`;
    t.textContent = label;
    g.append(t);
    tags.push(g);
  }
  tags.forEach((g) => svg.append(g));
  markActive();
}

function select(id) {
  state.selected = id;
  if (id != null) $("item").value = id;
  markActive();
  updateCategorySwitch();
}

function markActive() {
  document.querySelectorAll("#boxes rect[data-id], #boxes .tag, #items .chip")
    .forEach((el) => el.classList.toggle("active", el.dataset.id === state.selected));
}

// --- step 2: search ----------------------------------------------------------------------------

async function search() {
  if (state.busy || !state.imageId) return;
  state.busy = true;
  $("search").disabled = true;
  const k = resultCount();
  await enterResults(() => showSkeleton(k));
  const send = () => {
    const form = new FormData();
    form.append("image_id", state.imageId);
    form.append("item_id", state.selected ?? "full");
    form.append("k", String(k));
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

// First search: the centred upload column becomes the sidebar, animated with the View Transitions API
// where the browser supports it (Chrome/Edge), otherwise switched instantly.
// Resolves once the new layout is applied, so the request is sent only after the skeleton is shown
// (otherwise a late transition callback could overwrite results that arrived first).
function enterResults(render) {
  if (document.body.classList.contains("has-results")) {
    render();
    return Promise.resolve();
  }
  let applied = false;
  const apply = () => {
    if (applied) return;
    applied = true;
    document.body.classList.add("has-results");
    render();
    window.scrollTo({ top: 0 });
  };
  const after = () => {
    drawBoxes();
    if (window.innerWidth <= 920) document.querySelector(".results").scrollIntoView({ behavior: "smooth" });
  };
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!document.startViewTransition || reduced || document.hidden) {
    apply();
    after();
    return Promise.resolve();
  }
  const t = document.startViewTransition(apply);
  t.finished.finally(after);
  // The callback waits for the next rendered frame; a page that is not being painted (background
  // tab, hidden pane) would never get it, so after 400 ms switch without the animation.
  const fallback = new Promise((resolve) => setTimeout(() => {
    if (!applied) {
      t.skipTransition();
      apply();
      after();
    }
    resolve();
  }, 400));
  return Promise.race([t.updateCallbackDone.catch(() => {}), fallback]);
}

function showSkeleton(n) {
  message("");
  $("timing-info").hidden = true;
  $("grid").innerHTML = Array.from({ length: Math.min(n, 12) },
    () => `<div class="card skeleton"><div class="pic"></div><div class="meta"><span></span><span></span></div></div>`).join("");
}

function message(text, error = false) {
  const m = $("message");
  m.hidden = !text;
  m.classList.toggle("error", error);
  m.querySelector("p").textContent = text;
}

// Number of results: whole number within the input's [min, max]; an empty or invalid value -> default.
function resultCount() {
  const el = $("k");
  const min = Number(el.min) || 1, max = Number(el.max) || 100;
  let v = Math.round(Number(el.value));
  if (!Number.isFinite(v) || el.value === "") v = Number(el.defaultValue) || 5;
  v = Math.min(max, Math.max(min, v));
  el.value = v;
  return v;
}

function showResults(r) {
  const it = selectedItem();
  $("results-title").innerHTML = `${r.results.length} схожих <em>— ${esc(it ? itemLabel(it).toLowerCase() : "усе фото")}</em>`;
  const stages = Object.entries(r.timings_ms || {}).filter(([, v]) => v >= 1)
    .map(([k, v]) => `<div class="pop-row"><span>${cap(STAGE_UK[k] || k)}</span><b>${Math.round(v)} мс</b></div>`).join("");
  $("timing").innerHTML = `<div class="pop-row"><span>Усього</span><b>${Math.round(r.processing_time_ms)} мс</b></div>${stages ? "<hr>" + stages : ""}`;
  $("timing-info").hidden = false;
  if (!r.results.length) {
    $("grid").innerHTML = "";
    return message("Нічого не знайдено. Спробуйте послабити фільтри.");
  }
  message("");
  state.results = r.results;
  $("grid").innerHTML = r.results.map((h, i) => card(h, i + 1)).join("");
}

const imageUrl = (m) => (m.image_url ? `/images/${m.image_url.split("/").map(encodeURIComponent).join("/")}` : "");

function card(h, rank) {
  const m = h.metadata || {};
  const img = imageUrl(m);
  const color = m.color
    ? `<span><span class="cdot" style="background:${COLOR_CSS[m.color] || "#ccc"}"></span>${esc(COLOR_UK[m.color] || m.color)}</span>` : "<span></span>";
  const price = m.price != null ? `<span class="price-tag">${money(m)}</span>` : "";
  const match = (Math.max(0, h.score) * 100).toFixed(1);
  return `<article class="card" style="animation-delay:${Math.min(rank, 12) * 30}ms" data-rank="${rank}"
    tabindex="0" role="button" aria-label="${esc(productTitle(m))}: деталі">
    <div class="pic">
      ${img ? `<img src="${img}" alt="${esc(catLabel(m.category))}" loading="lazy">` : ""}
      <span class="match" title="Косинусна подібність ${h.score.toFixed(3)}">${match}% схожість</span>
      <span class="rank">${rank}</span>
    </div>
    <div class="meta">
      <div class="line1"><span class="title" title="${esc(productTitle(m))}">${esc(productTitle(m))}</span>${price}</div>
      <div class="line2">${color}<span>${esc(m.brand || "")}</span></div>
    </div>
  </article>`;
}

// --- product details (modal) --------------------------------------------------------------------

const SOURCE_UK = { hm: "H&M", myntra: "Myntra", "lookbench/real_streetlook": "LookBench · RealStreetLook", "lookbench/noise": "LookBench · відволікаючий товар" };
const KNOWN_FIELDS = new Set(["category", "category_raw", "color", "color_source", "brand", "price", "material", "style",
  "attributes", "source_dataset", "matchable", "detection_found", "item_extracted", "detection_class", "embedding_model",
  "image_url", "synthetic", "synthetic_fields", "title", "description", "color_name", "gender", "department", "season",
  "usage", "price_original", "currency", "url", "brand_source"]);

function openProduct(rank) {
  const h = state.results[rank - 1];
  if (!h) return;
  const m = h.metadata || {};
  const synthetic = new Set(m.synthetic_fields || []);
  const tag = (t) => `<span class="tagline">${t}</span>`;
  const row = (label, value, note = "") =>
    value == null || value === "" ? "" : `<div class="kv"><dt>${label}</dt><dd>${value}${note ? ` ${tag(note)}` : ""}</dd></div>`;

  let source = null;
  if (m.source_dataset) {
    source = SOURCE_UK[m.source_dataset]
      || (m.source_dataset.startsWith("deepfashion2/") ? `DeepFashion2 · ${m.source_dataset.split("/")[1]}` : m.source_dataset);
  }
  const pair = m.matchable === true ? "товар з парою (є фото покупців)" : m.matchable === false ? "відволікаючий товар (без пари)" : null;
  const color = m.color
    ? `<span class="cdot" style="background:${COLOR_CSS[m.color] || "#ccc"}"></span>${esc(COLOR_UK[m.color] || m.color)}` : null;
  const attrs = Array.isArray(m.attributes) && m.attributes.length
    ? `<span class="attrs">${m.attributes.map((a) => `<span class="attr">${esc(a)}</span>`).join("")}</span>` : null;
  const extra = Object.entries(m).filter(([k, v]) => !KNOWN_FIELDS.has(k) && v != null && typeof v !== "object")
    .map(([k, v]) => row(esc(k), esc(v))).join("");

  const it = selectedItem();
  const query = it && it.thumbnail
    ? `<figure class="pm-query"><img src="${it.thumbnail}" alt=""><figcaption>Ваш запит<b>${esc(itemLabel(it))}</b></figcaption></figure>` : "";
  const pct = Math.max(0, Math.min(100, h.score * 100));
  const img = imageUrl(m);

  $("pm-body").innerHTML = `
    <div class="pm-media">
      <div class="pm-pic">${img ? `<img src="${img}" alt="${esc(catLabel(m.category))}">` : ""}<span class="rank">${rank}</span></div>
      ${query}
    </div>
    <div class="pm-info">
      <p class="pm-kicker">${source ? esc(source) : "Товар"}</p>
      <h3 id="pm-title">${esc(productTitle(m))}</h3>
      <div class="pm-price">${money(m, 2)}${m.price_original && m.price_original > m.price
        ? `<s>${money({ ...m, price: m.price_original }, 2)}</s>` : ""}${m.brand ? `<span>${esc(m.brand)}</span>` : ""}</div>
      ${m.description ? `<p class="pm-desc">${esc(m.description)}</p>` : ""}
      ${m.url ? `<a class="pm-link" href="${esc(m.url)}" target="_blank" rel="noopener noreferrer">Сторінка товару в магазині ↗</a>
        <p class="pm-link-note">Посилання з датасету — товар міг уже зникнути з продажу.</p>` : ""}
      <div class="pm-score">
        <div class="pm-score-head"><span>Схожість із запитом</span><b>${pct.toFixed(1)}%</b></div>
        <div class="bar"><i style="width:${pct}%"></i></div>
        <small>Косинусна подібність ${h.score.toFixed(4)} · місце ${rank} з ${state.results.length}</small>
      </div>
      <dl class="kvs">
        ${row("Категорія", esc(catLabel(m.category)), m.category_raw && m.category_raw !== m.category ? esc(m.category_raw) : "")}
        ${row("Колір", color, m.color_source === "estimated" ? "оцінено за пікселями" : m.color_name ? esc(m.color_name) : "")}
        ${row("Бренд", m.brand ? esc(m.brand) : null, synthetic.has("brand") ? "згенеровано" : m.brand_source === "title" ? "з назви товару" : "")}
        ${row("Ціна", m.price != null ? money(m, 2) : null, synthetic.has("price") ? "згенеровано" : "")}
        ${row("Для кого", m.gender ? esc(GENDER_UK[m.gender] || m.gender) : null)}
        ${row("Відділ", m.department ? esc(m.department) : null)}
        ${row("Сезон", m.season ? esc(m.season) : null)}
        ${row("Призначення", m.usage ? esc(m.usage) : null)}
        ${row("Матеріал", m.material ? esc(m.material) : null)}
        ${row("Стиль", m.style ? esc(m.style) : null)}
        ${row("Атрибути", attrs)}
        ${row("ID товару", `<code>${esc(h.product_id)}</code>`)}
        ${row("У каталозі", pair)}
        ${extra}
      </dl>
      <details class="pm-tech">
        <summary>Як фото проіндексовано</summary>
        <dl class="kvs">
          ${row("Детектор", m.detection_found === false ? "одяг не знайдено" : m.detection_class ? esc(m.detection_class) : null)}
          ${row("Вектор з", m.item_extracted === true ? "вирізаної речі" : m.item_extracted === false ? "усього фото" : null)}
          ${row("Модель", m.embedding_model ? esc(m.embedding_model.replace("hf-hub:", "")) : null)}
          ${row("Файл", m.image_url ? `<code>${esc(m.image_url)}</code>` : null)}
        </dl>
      </details>
    </div>`;
  const dlg = $("product");
  dlg.showModal();
  dlg.querySelector(".modal-close").focus();
}

function initModal() {
  const dlg = $("product");
  $("grid").addEventListener("click", (e) => {
    const c = e.target.closest(".card[data-rank]");
    if (c) openProduct(Number(c.dataset.rank));
  });
  $("grid").addEventListener("keydown", (e) => {
    const c = e.target.closest(".card[data-rank]");
    if (c && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      openProduct(Number(c.dataset.rank));
    }
  });
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg || e.target.closest("[data-close]")) dlg.close(); // backdrop or the close button
  });
}

// --- wiring ------------------------------------------------------------------------------------

function init() {
  const drop = $("drop"), input = $("file");
  input.onchange = () => {
    setFile(input.files[0]);
    input.value = ""; // choosing the same file again still fires "change"
  };
  drop.addEventListener("click", (e) => {
    // Clicks on the photo select boxes; the input's own click (from "Інше фото") bubbles here too and
    // must not be cancelled, or the file dialog never opens.
    if (drop.classList.contains("has-image") && e.target !== input) e.preventDefault();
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
  new ResizeObserver(() => drawBoxes()).observe($("photo")); // labels are sized in screen pixels
  $("item").onchange = (e) => select(e.target.value);
  $("other-photo").onclick = () => input.click();
  $("search").onclick = search;
  $("reset").onclick = () => {
    $("f-brand").value = "";
    $("f-gender").value = "";
    $("f-source").value = "";
    $("f-price-min").value = "";
    $("f-price-max").value = "";
    $("same-cat").checked = true;
    document.querySelectorAll(".swatch.active").forEach((b) => { b.classList.remove("active"); b.setAttribute("aria-pressed", "false"); });
  };
  $("k").addEventListener("change", resultCount);
  $("k").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); resultCount(); search(); } });
  initModal();
  loadStatus();
}

init();
