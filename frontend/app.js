/* ==========================================================================
   Term Deposit Subscription Predictor — front-end behaviour
   Plain ES2020. No build step, no framework.

   Sections
     1. Small helpers
     2. Theme
     3. Scroll reveals, count-ups, nav state
     4. Ripples
     5. Options: build the form from /api/options
     6. Sliders and the value bubbles
     7. The three-step wizard
     8. Live validation (the pdays / previous rule)
     9. Examples
    10. Predict and render the result
    11. Insights: Chart.js, scenario toggle, tables
    12. Boot
   ========================================================================== */
"use strict";

/* ------------------------------------------------------- 1. small helpers */
const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)");

/** Model identity colours, read from the stylesheet so there is one source. */
const MODEL_VAR = {
  "ID3 (from scratch)": "--m-id3",
  "ID3":                "--m-id3",
  "Naive Bayes":        "--m-nb",
  "Decision tree":      "--m-tree",
  "Linear SVM":         "--m-linear",
  "RBF SVM":            "--m-rbf",
};
/** Fixed draw order, so a colour always means the same model. */
const MODEL_ORDER = ["ID3", "Naive Bayes", "Decision tree", "Linear SVM", "RBF SVM"];

const cssVar = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const modelColour = (name) => cssVar(MODEL_VAR[name] || "--muted") || "#4A5568";

/** "ID3 (from scratch)" -> "ID3", for short axis labels. */
const shortName = (name) => name.replace(" (from scratch)", "");

const fmt = (value, dp = 4) =>
  value === null || value === undefined || Number.isNaN(value)
    ? "—"
    : Number(value).toFixed(dp);

const signed = (value, dp = 4) =>
  value === null || value === undefined || Number.isNaN(value)
    ? "—"
    : (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(dp);

const titleCase = (text) =>
  String(text).replace(/(^|[\s-])([a-z])/g, (m, a, b) => a + b.toUpperCase());

/* --------------------------------------------------------------- 2. theme */
function initTheme() {
  const button = $("#theme-toggle");
  const root = document.documentElement;
  const media = window.matchMedia("(prefers-color-scheme: dark)");

  const label = () => {
    const dark = root.dataset.theme === "dark";
    button.setAttribute("aria-label",
      dark ? "Switch to light theme" : "Switch to dark theme");
  };

  const apply = (theme, remember) => {
    root.dataset.theme = theme;
    if (remember) {
      try { localStorage.setItem("tdp-theme", theme); } catch (e) { /* ignore */ }
    }
    label();
    // Charts carry baked-in colours, so they are redrawn on a theme change.
    document.dispatchEvent(new CustomEvent("themechange"));
  };

  button.addEventListener("click", () => {
    apply(root.dataset.theme === "dark" ? "light" : "dark", true);
  });

  // Follow the system until the user picks a side.
  media.addEventListener("change", (event) => {
    let saved = null;
    try { saved = localStorage.getItem("tdp-theme"); } catch (e) { /* ignore */ }
    if (!saved) apply(event.matches ? "dark" : "light", false);
  });

  label();
}

/* -------------------------------------- 3. reveals, count-ups, nav state */
function initReveals() {
  const items = $$(".reveal, .tl");
  if (!("IntersectionObserver" in window) || REDUCED.matches) {
    items.forEach((el) => el.classList.add("in"));
    // countUp jumps straight to the target under reduced motion, and still
    // applies the thousands separator and decimal places.
    $$(".count").forEach(countUp);
    const line = $("#timeline");
    if (line) line.style.setProperty("--run", "100%");
    return;
  }

  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("in");
      $$(".count", entry.target).forEach(countUp);
      observer.unobserve(entry.target);
    });
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0.12 });

  items.forEach((el) => observer.observe(el));

  // The timeline's coloured rail grows as the list scrolls through view.
  const line = $("#timeline");
  if (line) {
    const rail = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) line.style.setProperty("--run", "100%");
      });
    }, { threshold: 0.18 });
    rail.observe(line);
  }
}

/** Animate 0 -> data-to. Height is reserved in CSS, so nothing shifts. */
function countUp(el) {
  if (el.dataset.done === "1") return;
  el.dataset.done = "1";

  const target = Number(el.dataset.to);
  const dp = Number(el.dataset.dp || 0);
  const sep = el.dataset.sep === "1";
  const show = (value) => {
    const fixed = value.toFixed(dp);
    el.textContent = sep ? Number(fixed).toLocaleString("en-US") : fixed;
  };

  if (REDUCED.matches) { show(target); return; }

  const duration = 1100;
  const start = performance.now();
  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);           // ease-out cubic
    show(target * eased);
    if (t < 1) requestAnimationFrame(tick);
    else show(target);
  };
  requestAnimationFrame(tick);
}

function initNav() {
  const nav = $("#nav");
  const links = $$(".nav-links a");
  const sections = links
    .map((a) => $(a.getAttribute("href")))
    .filter(Boolean);

  const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 8);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  if (!("IntersectionObserver" in window) || !sections.length) return;

  const seen = new Map();
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => seen.set(entry.target.id, entry.intersectionRatio));
    let best = null;
    let bestRatio = 0;
    seen.forEach((ratio, id) => {
      if (ratio > bestRatio) { bestRatio = ratio; best = id; }
    });
    links.forEach((a) => {
      const on = best && a.getAttribute("href") === "#" + best;
      if (on) a.setAttribute("aria-current", "true");
      else a.removeAttribute("aria-current");
    });
  }, { threshold: [0, 0.15, 0.35, 0.6, 0.85] });

  sections.forEach((s) => observer.observe(s));
}

/* ------------------------------------------------------------ 4. ripples */
function initRipples() {
  document.addEventListener("pointerdown", (event) => {
    const host = event.target.closest(".btn, .example");
    if (!host || host.disabled || REDUCED.matches) return;

    const box = host.getBoundingClientRect();
    const size = Math.max(box.width, box.height);
    const ink = document.createElement("span");
    ink.className = "ripple";
    ink.style.width = ink.style.height = size + "px";
    ink.style.left = (event.clientX - box.left - size / 2) + "px";
    ink.style.top = (event.clientY - box.top - size / 2) + "px";
    host.appendChild(ink);
    ink.addEventListener("animationend", () => ink.remove());
  });
}

/* ------------------------------------------------- 5. options / the form */
const state = {
  scorer: null,
  options: null,
  step: 1,
  results: null,
  scenario: "A",
  charts: {},
};

/** Labels nicer than the raw dataset codes. */
const PRETTY = {
  "admin.": "Admin", "blue-collar": "Blue-collar", "self-employed": "Self-employed",
  "unknown": "Unknown", "yes": "Yes", "no": "No", "cellular": "Cellular (mobile)",
  "telephone": "Telephone (landline)", "nonexistent": "No previous campaign",
  "other": "Other", "failure": "Failure — said no", "success": "Success — said yes",
  "primary": "Primary", "secondary": "Secondary", "tertiary": "Tertiary",
  "divorced": "Divorced", "married": "Married", "single": "Single",
  jan: "January", feb: "February", mar: "March", apr: "April", may: "May",
  jun: "June", jul: "July", aug: "August", sep: "September", oct: "October",
  nov: "November", dec: "December",
};
const pretty = (value) => PRETTY[value] || titleCase(value);

/** Month order as a calendar, not as the file happens to list it. */
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"];

const DEFAULTS = {
  job: "management", marital: "married", education: "secondary",
  default: "no", housing: "yes", loan: "no",
  contact: "cellular", month: "may", poutcome: "unknown",
};

/** Slider bounds. Age and balance are widened past the training range so the
 *  form does not silently clip an unusual customer; the models only ever see
 *  the binned value. Kept in step with SLIDERS in server.py. */
const SLIDERS = {
  age:      { min: 18, max: 95, step: 1, default: 41 },
  balance:  { min: -2000, max: 20000, step: 50, default: 1500 },
  day:      { min: 1, max: 31, step: 1, default: 15 },
  campaign: { min: 1, max: 30, step: 1, default: 1 },
  pdays:    { min: -1, max: 900, step: 1, default: -1 },
  previous: { min: 0, max: 25, step: 1, default: 0 },
};

/**
 * Everything the form needs, from the scorer's own parameter bundle.
 * The page scores in the browser, so there is no server call here: it works
 * the same opened from a file, from a static host, or from server.py.
 */
async function loadOptions() {
  if (!state.scorer) state.scorer = await Scorer.load("model/");
  // handy from the console, and used by the test harness
  window.__appScorer = state.scorer;
  const p = state.scorer.params;
  return {
    choices: p.choices,
    sliders: SLIDERS,
    base_rate: p.base_rate,
    dataset_rows: p.dataset_rows,
    test_rows: p.test_rows,
  };
}

function buildForm(options) {
  // dropdowns
  Object.entries(options.choices).forEach(([field, values]) => {
    const select = $("#" + field);
    if (!select) return;

    let list = values.slice();
    if (field === "month") {
      list.sort((a, b) => MONTHS.indexOf(a) - MONTHS.indexOf(b));
    } else {
      list.sort((a, b) => pretty(a).localeCompare(pretty(b)));
    }

    select.innerHTML = "";
    list.forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = pretty(value);
      select.appendChild(option);
    });
    if (DEFAULTS[field] && list.includes(DEFAULTS[field])) {
      select.value = DEFAULTS[field];
    }
  });

  // sliders
  Object.entries(options.sliders).forEach(([field, spec]) => {
    const input = $("#" + field);
    if (!input) return;
    input.min = spec.min;
    input.max = spec.max;
    input.step = spec.step;
    input.value = spec.default;
    const low = $("#" + field + "-min");
    const high = $("#" + field + "-max");
    if (low) low.textContent = Number(spec.min).toLocaleString("en-US");
    if (high) high.textContent = Number(spec.max).toLocaleString("en-US");
    syncSlider(input, false);
  });
}

/* ----------------------------------------------- 6. sliders and bubbles */
function syncSlider(input, bump = true) {
  const min = Number(input.min);
  const max = Number(input.max);
  const value = Number(input.value);
  const pct = max === min ? 0 : ((value - min) / (max - min)) * 100;
  input.style.setProperty("--fill", pct.toFixed(2) + "%");

  const out = $("#" + input.id + "-out");
  if (out) {
    out.textContent = value.toLocaleString("en-US");
    if (bump && !REDUCED.matches) {
      out.classList.add("bump");
      clearTimeout(out._timer);
      out._timer = setTimeout(() => out.classList.remove("bump"), 150);
    }
  }
}

function initSliders() {
  $$('input[type="range"]').forEach((input) => {
    input.addEventListener("input", () => {
      syncSlider(input);
      if (input.id === "pdays" || input.id === "previous") validateHistory();
    });
  });
}

/* ------------------------------------------------------- 7. the wizard */
function goToStep(next, { focus = true } = {}) {
  next = Math.min(3, Math.max(1, next));
  const from = state.step;
  if (next === from) return;

  const direction = next > from ? "from-right" : "from-left";

  $$(".panel").forEach((panel) => {
    panel.classList.remove("active", "from-right", "from-left");
  });
  const panel = $("#step-" + next);
  panel.classList.add("active", direction);

  $$(".step-dot").forEach((dot) => {
    const n = Number(dot.dataset.step);
    dot.classList.toggle("done", n < next);
    if (n === next) dot.setAttribute("aria-current", "step");
    else dot.removeAttribute("aria-current");
  });

  const bar = $("#progress");
  bar.setAttribute("aria-valuenow", String(next));
  $("#progress-fill").style.transform = "scaleX(" + (next / 3).toFixed(4) + ")";

  state.step = next;

  if (focus) {
    const heading = $("h3", panel);
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
  }
}

function initWizard() {
  $$("[data-go]").forEach((button) => {
    button.addEventListener("click", () => goToStep(Number(button.dataset.go)));
  });
  $$(".step-dot").forEach((dot) => {
    dot.addEventListener("click", () => goToStep(Number(dot.dataset.step)));
    dot.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight") { event.preventDefault(); goToStep(state.step + 1); }
      if (event.key === "ArrowLeft")  { event.preventDefault(); goToStep(state.step - 1); }
    });
  });
}

/* ------------------------------------------------------- 8. validation */
/**
 * The one cross-field rule in the dataset: pdays is -1 exactly when the
 * customer has never been contacted before. Checked here for an instant
 * message, and again on the server, which is the authority.
 */
function historyProblem() {
  const previous = Number($("#previous").value);
  const pdays = Number($("#pdays").value);

  if (previous === 0 && pdays !== -1) {
    return {
      field: "pdays",
      message: "This customer has never been contacted before, so days since " +
               "last contact must be −1. You chose " + pdays + ".",
    };
  }
  if (previous > 0 && pdays < 0) {
    return {
      field: "pdays",
      message: "This customer was contacted " + previous + " time" +
               (previous === 1 ? "" : "s") + " before, so days since last " +
               "contact must be 0 or more.",
    };
  }
  return null;
}

function showFieldError(field, message) {
  const holder = $("#" + field).closest(".field");
  const box = $("#" + field + "-error");
  if (!holder || !box) return;
  holder.classList.add("invalid");
  $("span", box).textContent = message;
  $("#" + field).setAttribute("aria-invalid", "true");
  $("#" + field).setAttribute("aria-describedby", field + "-error");
}

function clearFieldErrors() {
  ["pdays", "previous"].forEach((field) => {
    const input = $("#" + field);
    const holder = input.closest(".field");
    if (holder) holder.classList.remove("invalid");
    input.removeAttribute("aria-invalid");
    input.removeAttribute("aria-describedby");
  });
}

function validateHistory() {
  clearFieldErrors();
  const problem = historyProblem();
  if (problem) showFieldError(problem.field, problem.message);
  const submit = $("#submit");
  submit.disabled = Boolean(problem);
  return !problem;
}

/* --------------------------------------------------------- 9. examples */
const EXAMPLES = {
  a: { age: 64, job: "retired", marital: "married", education: "secondary",
       default: "no", balance: 3200, housing: "no", loan: "no",
       contact: "cellular", day: 10, month: "mar", campaign: 1,
       pdays: 90, previous: 2, poutcome: "success" },
  b: { age: 38, job: "blue-collar", marital: "married", education: "secondary",
       default: "no", balance: 400, housing: "yes", loan: "no",
       contact: "unknown", day: 15, month: "may", campaign: 3,
       pdays: -1, previous: 0, poutcome: "unknown" },
  c: { age: 24, job: "student", marital: "single", education: "tertiary",
       default: "no", balance: 900, housing: "no", loan: "no",
       contact: "cellular", day: 12, month: "oct", campaign: 1,
       pdays: -1, previous: 0, poutcome: "unknown" },
};

function fillForm(record) {
  Object.entries(record).forEach(([field, value]) => {
    const input = $("#" + field);
    if (!input) return;
    input.value = value;
    if (input.type === "range") syncSlider(input, false);
  });
  validateHistory();
}

function initExamples() {
  $$("[data-example]").forEach((button) => {
    button.addEventListener("click", async () => {
      fillForm(EXAMPLES[button.dataset.example]);
      goToStep(3, { focus: false });
      await predict();
      // On a narrow screen the result sits below the form, so scroll to it.
      if (window.matchMedia("(max-width: 1023px)").matches) {
        $("#result-card").scrollIntoView({
          behavior: REDUCED.matches ? "auto" : "smooth",
          block: "start",
        });
      }
    });
  });
}

/* ----------------------------------------------- 10. predict and render */
function readForm() {
  const record = {};
  ["age", "job", "marital", "education", "default", "balance", "housing",
   "loan", "contact", "day", "month", "campaign", "pdays", "previous",
   "poutcome"].forEach((field) => {
    const input = $("#" + field);
    const numeric = ["age", "balance", "day", "campaign", "pdays", "previous"];
    record[field] = numeric.includes(field) ? Number(input.value) : input.value;
  });
  return record;
}

function setBanner(message) {
  const banner = $("#api-banner");
  if (!message) { banner.classList.remove("show"); return; }
  $("#api-banner-text").textContent = message;
  banner.classList.add("show");
}

function showResultState(which) {
  $("#result-empty").hidden = which !== "empty";
  $("#result-loading").hidden = which !== "loading";
  $("#result-body").hidden = which !== "ready";
}

let inFlight = 0;

async function predict() {
  if (!validateHistory()) {
    $("#pdays").focus();
    return;
  }

  const token = ++inFlight;
  const submit = $("#submit");
  submit.disabled = true;
  showResultState("loading");
  setBanner(null);

  try {
    if (!state.scorer) state.scorer = await Scorer.load("model/");
    if (token !== inFlight) return;              // a newer request won

    const record = readForm();

    // The scorer applies the same rule the Python server enforced, so a
    // contradictory record is refused here rather than scored on a
    // combination the models never saw.
    const message = state.scorer.validate(record);
    if (message) {
      showFieldError("pdays", message);
      showResultState("empty");
      $("#pdays").focus();
      return;
    }

    // Let the skeleton paint before the RBF sum blocks the thread.
    await new Promise((resolve) => requestAnimationFrame(() => resolve()));
    if (token !== inFlight) return;

    renderResult(state.scorer.predict(record));
    showResultState("ready");
  } catch (error) {
    if (token !== inFlight) return;
    console.error(error);
    showResultState("empty");
    setBanner("Could not load the models. Check your connection, then retry.");
  } finally {
    if (token === inFlight) submit.disabled = Boolean(historyProblem());
  }
}

function renderResult(data) {
  const votes = data.votes;
  const total = data.model_count || data.models.length;

  // --- gauge
  const circumference = 2 * Math.PI * 52;
  const fill = $("#gauge-fill");
  fill.setAttribute("stroke-dasharray", circumference.toFixed(1));
  // start from empty so the sweep is visible on every new prediction
  fill.style.transition = "none";
  fill.setAttribute("stroke-dashoffset", circumference.toFixed(1));
  requestAnimationFrame(() => {
    fill.style.transition = "";
    const shown = circumference * (1 - votes / total);
    fill.setAttribute("stroke-dashoffset", shown.toFixed(1));
  });

  $("#gauge-votes").textContent = String(votes);

  const verdict = $("#verdict");
  verdict.classList.remove("verdict-yes", "verdict-no", "verdict-split");
  let title;
  let text;
  if (votes === total) {
    verdict.classList.add("verdict-yes");
    title = "All five models say yes";
    text = "Every model puts this customer above its own threshold. This is as " +
           "strong as the agreement gets.";
  } else if (votes === 0) {
    verdict.classList.add("verdict-no");
    title = "No model says yes";
    text = "Every model scores this customer below its threshold. On the test " +
           "split, customers like this subscribed rarely.";
  } else if (votes > total / 2) {
    verdict.classList.add("verdict-split");
    title = votes + " of " + total + " models say yes";
    text = "A majority leans yes, but the models disagree. Treat it as a maybe.";
  } else {
    verdict.classList.add("verdict-split");
    title = votes + " of " + total + " models say yes";
    text = "Only a minority leans yes. The models disagree, so the signal is weak.";
  }
  $("#verdict-title").textContent = title;
  $("#verdict-text").textContent = text;

  // --- per-model cards, in the fixed order, staggered in
  const ordered = MODEL_ORDER
    .map((key) => data.models.find((m) => shortName(m.model) === key))
    .filter(Boolean);
  // anything the API adds later still shows, at the end
  data.models.forEach((m) => { if (!ordered.includes(m)) ordered.push(m); });

  const list = $("#model-list");
  list.innerHTML = "";
  ordered.forEach((item, index) => {
    const card = document.createElement("div");
    card.className = "model-card";
    card.style.setProperty("--hue", modelColour(shortName(item.model)));
    card.style.animationDelay = REDUCED.matches ? "0ms" : (index * 70) + "ms";

    const unit = item.kind === "probability" ? "probability" : "decision value";
    card.innerHTML =
      '<span class="stripe" aria-hidden="true"></span>' +
      '<span class="who"><b></b><span></span></span>' +
      '<span class="verdict"><span class="pill"></span></span>';
    $("b", card).textContent = shortName(item.model);
    $(".who span", card).textContent =
      unit + " " + fmt(item.score) + "  ·  threshold " + fmt(item.threshold);

    const pill = $(".pill", card);
    pill.classList.add(item.yes ? "pill-yes" : "pill-no");
    pill.textContent = item.yes ? "YES" : "NO";
    list.appendChild(card);
  });

  // --- ranking bars: percentile of the score, with the threshold's tick
  const ranks = $("#rank-list");
  ranks.innerHTML = "";
  ordered.forEach((item) => {
    const row = document.createElement("div");
    row.className = "rank";
    row.style.setProperty("--hue", modelColour(shortName(item.model)));
    row.innerHTML =
      '<div class="rank-top"><b></b><span></span></div>' +
      '<div class="rank-track"><i></i><u></u></div>';
    $("b", row).textContent = shortName(item.model);

    const pct = Number(item.percentile);
    const tick = Number(item.threshold_percentile);
    $(".rank-top span", row).textContent =
      Number.isFinite(pct) ? pct.toFixed(1) + "th percentile" : "—";

    const bar = $(".rank-track i", row);
    const mark = $(".rank-track u", row);
    if (Number.isFinite(tick)) {
      mark.style.left = Math.min(99.6, Math.max(0.4, tick)) + "%";
      mark.title = "Threshold sits at the " + tick.toFixed(1) + "th percentile";
    } else {
      mark.style.display = "none";
    }
    ranks.appendChild(row);

    if (Number.isFinite(pct)) {
      requestAnimationFrame(() => {
        bar.style.transform = "scaleX(" + (pct / 100).toFixed(4) + ")";
      });
    }
  });

  // --- linear SVM contributions, biggest magnitude first
  const rows = (data.contributions && data.contributions.rows) || [];
  const top = rows.slice(0, 10);
  const peak = top.reduce((max, [, w]) => Math.max(max, Math.abs(w)), 0) || 1;

  const contrib = $("#contrib");
  contrib.innerHTML = "";
  top.forEach(([label, weight]) => {
    const row = document.createElement("div");
    row.className = "contrib-row";
    const positive = weight >= 0;
    row.innerHTML =
      '<span class="lab"></span>' +
      '<span class="contrib-bar"><i class="' + (positive ? "pos" : "neg") + '"></i></span>' +
      '<span class="val"></span>';
    $(".lab", row).textContent = label.replace(/_/g, " ");
    $(".val", row).textContent = signed(weight, 3);

    const bar = $(".contrib-bar i", row);
    bar.style.setProperty("--origin", positive ? "left" : "right");
    bar.style.width = (50 * Math.abs(weight) / peak).toFixed(2) + "%";
    contrib.appendChild(row);
    requestAnimationFrame(() => { bar.style.transform = "scaleX(1)"; });
  });

  const bias = data.contributions ? data.contributions.bias : null;
  const sum = data.contributions ? data.contributions.total : null;
  $("#contrib-foot").innerHTML =
    "<span>Bias <b>" + signed(bias, 3) + "</b></span>" +
    "<span>Total decision value <b>" + signed(sum, 3) + "</b></span>" +
    "<span class='faint'>Showing the " + top.length + " largest of " +
    rows.length + " active indicators</span>";

  // --- the 15 prepared features
  const body = $("#feature-rows");
  body.innerHTML = "";
  Object.entries(data.features).forEach(([name, value]) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = name.replace(/_/g, " ");
    const td = document.createElement("td");
    td.className = "mono";
    td.textContent = value;
    tr.append(th, td);
    body.appendChild(tr);
  });
}

/* ---------------------------------------------------------- 11. insights */

/** Used if /api/results cannot be read, so the section is never blank. */
const FALLBACK_RESULTS = {
  shares: {
    A: { train: 11.7, validation: 11.7, test: 11.7 },
    B: { train: 5.8, validation: 11.4, test: 40.7 },
  },
  scenarios: {
    A: {
      label: "Scenario A \u2014 random 60/20/20",
      rows: [
        { model: "Always no", threshold: null, F1_yes: 0.0000, precision_yes: 0.0000, recall_yes: 0.0000, ROC_AUC: 0.5000, average_precision: 0.1170, accuracy: 0.8830 },
        { model: "Always yes", threshold: null, F1_yes: 0.2096, precision_yes: 0.1170, recall_yes: 1.0000, ROC_AUC: 0.5000, average_precision: 0.1170, accuracy: 0.1170 },
        { model: "ID3", threshold: 0.2600, F1_yes: 0.4647, precision_yes: 0.5028, recall_yes: 0.4319, ROC_AUC: 0.7547, average_precision: 0.4084, accuracy: 0.8835 },
        { model: "Naive Bayes", threshold: 0.4100, F1_yes: 0.4061, precision_yes: 0.3959, recall_yes: 0.4168, ROC_AUC: 0.7606, average_precision: 0.3838, accuracy: 0.8573 },
        { model: "Decision tree", threshold: 0.2500, F1_yes: 0.4643, precision_yes: 0.4471, recall_yes: 0.4830, ROC_AUC: 0.7579, average_precision: 0.3828, accuracy: 0.8696 },
        { model: "Linear SVM", threshold: 0.6267, F1_yes: 0.4217, precision_yes: 0.4287, recall_yes: 0.4149, ROC_AUC: 0.7737, average_precision: 0.3867, accuracy: 0.8668 },
        { model: "RBF SVM", threshold: 0.3671, F1_yes: 0.4549, precision_yes: 0.4134, recall_yes: 0.5057, ROC_AUC: 0.7917, average_precision: 0.4025, accuracy: 0.8582 },
      ],
    },
    B: {
      label: "Scenario B \u2014 time-ordered 70/15/15",
      rows: [
        { model: "Always no", threshold: null, F1_yes: 0.0000, precision_yes: 0.0000, recall_yes: 0.0000, ROC_AUC: 0.5000, average_precision: 0.4071, accuracy: 0.5929 },
        { model: "Always yes", threshold: null, F1_yes: 0.5786, precision_yes: 0.4071, recall_yes: 1.0000, ROC_AUC: 0.5000, average_precision: 0.4071, accuracy: 0.4071 },
        { model: "ID3", threshold: 0.0900, F1_yes: 0.4508, precision_yes: 0.4330, recall_yes: 0.4702, ROC_AUC: 0.5362, average_precision: 0.4394, accuracy: 0.5337 },
        { model: "Naive Bayes", threshold: 0.0700, F1_yes: 0.5859, precision_yes: 0.4672, recall_yes: 0.7854, ROC_AUC: 0.6382, average_precision: 0.5377, accuracy: 0.5480 },
        { model: "Decision tree", threshold: 0.0800, F1_yes: 0.4932, precision_yes: 0.4378, recall_yes: 0.5647, ROC_AUC: 0.5461, average_precision: 0.4367, accuracy: 0.5276 },
        { model: "Linear SVM", threshold: -0.9946, F1_yes: 0.5769, precision_yes: 0.4424, recall_yes: 0.8290, ROC_AUC: 0.5981, average_precision: 0.5099, accuracy: 0.5051 },
        { model: "RBF SVM", threshold: -0.1319, F1_yes: 0.5797, precision_yes: 0.4483, recall_yes: 0.8203, ROC_AUC: 0.6111, average_precision: 0.5104, accuracy: 0.5159 },
      ],
    },
  },
};
const METRIC_KEYS = [
  { key: "F1_yes",            label: "F1 (yes)" },
  { key: "average_precision", label: "Average precision" },
  { key: "ROC_AUC",           label: "ROC AUC" },
];

async function loadResults() {
  try {
    const response = await fetch("model/results.json");
    if (!response.ok) throw new Error("results " + response.status);
    const data = await response.json();
    if (!data.scenarios || !data.scenarios.A) throw new Error("results shape");
    return data;
  } catch (error) {
    console.warn("Falling back to the built-in results table:", error.message);
    return FALLBACK_RESULTS;
  }
}

const isBaseline = (name) => name === "Always yes" || name === "Always no";

function chartFonts() {
  return {
    family: cssVar("--font") || "Inter, sans-serif",
    size: 12,
  };
}

/** Chart.js defaults that follow the theme tokens. */
function chartTheme() {
  return {
    ink: cssVar("--ink"),
    muted: cssVar("--muted"),
    line: cssVar("--line"),
    surface: cssVar("--surface"),
  };
}

function drawMetricsChart(rows) {
  const theme = chartTheme();
  const models = rows.filter((r) => !isBaseline(r.model));
  const labels = METRIC_KEYS.map((m) => m.label);

  const datasets = models.map((row) => ({
    label: shortName(row.model),
    data: METRIC_KEYS.map((m) => row[m.key]),
    backgroundColor: modelColour(shortName(row.model)),
    borderColor: theme.surface,
    // a 2px surface gap between neighbouring bars
    borderWidth: { top: 0, right: 1, bottom: 0, left: 1 },
    borderRadius: 4,
    borderSkipped: "bottom",
    maxBarThickness: 26,
  }));

  const canvas = $("#chart-metrics");
  if (state.charts.metrics) state.charts.metrics.destroy();
  state.charts.metrics = new Chart(canvas, {
    type: "bar",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: REDUCED.matches ? false : { duration: 700, easing: "easeOutQuart" },
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false }, ticks: { color: theme.muted, font: chartFonts() } },
        y: {
          beginAtZero: true, max: 1,
          grid: { color: theme.line, drawTicks: false },
          border: { display: false },
          ticks: { color: theme.muted, font: chartFonts(), stepSize: 0.2 },
        },
      },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: theme.ink, font: chartFonts(),
            usePointStyle: true, pointStyle: "rectRounded",
            boxWidth: 10, boxHeight: 10, padding: 14,
          },
        },
        tooltip: {
          backgroundColor: theme.ink,
          titleColor: cssVar("--page"),
          bodyColor: cssVar("--page"),
          padding: 10, cornerRadius: 8, displayColors: true,
          callbacks: { label: (c) => c.dataset.label + ": " + fmt(c.parsed.y) },
        },
      },
    },
  });
}

function drawPrChart(rows) {
  const theme = chartTheme();
  const models = rows.filter((r) => !isBaseline(r.model));

  const datasets = models.map((row) => ({
    label: shortName(row.model),
    data: [{ x: row.recall_yes, y: row.precision_yes }],
    backgroundColor: modelColour(shortName(row.model)),
    borderColor: theme.surface,
    borderWidth: 2,                     // 2px surface ring on overlapping marks
    pointRadius: 9,
    pointHoverRadius: 11,
  }));

  const canvas = $("#chart-pr");
  if (state.charts.pr) state.charts.pr.destroy();
  state.charts.pr = new Chart(canvas, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: REDUCED.matches ? false : { duration: 700, easing: "easeOutQuart" },
      scales: {
        x: {
          title: { display: true, text: "Recall (yes)", color: theme.muted, font: chartFonts() },
          min: 0, max: 1,
          grid: { color: theme.line, drawTicks: false },
          border: { display: false },
          ticks: { color: theme.muted, font: chartFonts(), stepSize: 0.25 },
        },
        y: {
          title: { display: true, text: "Precision (yes)", color: theme.muted, font: chartFonts() },
          min: 0, max: 1,
          grid: { color: theme.line, drawTicks: false },
          border: { display: false },
          ticks: { color: theme.muted, font: chartFonts(), stepSize: 0.25 },
        },
      },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: theme.ink, font: chartFonts(),
            usePointStyle: true, pointStyle: "circle",
            boxWidth: 9, boxHeight: 9, padding: 14,
          },
        },
        tooltip: {
          backgroundColor: theme.ink,
          titleColor: cssVar("--page"),
          bodyColor: cssVar("--page"),
          padding: 10, cornerRadius: 8,
          callbacks: {
            label: (c) => c.dataset.label + " — recall " + fmt(c.parsed.x, 3) +
                          ", precision " + fmt(c.parsed.y, 3),
          },
        },
      },
    },
  });
}

function drawShares(shares) {
  const grid = $("#share-grid");
  grid.innerHTML = "";
  const order = ["train", "validation", "test"];
  const hues = { train: "--teal", validation: "--navy", test: "--orange" };

  order.forEach((split) => {
    const value = shares[split];
    if (value === undefined) return;
    const row = document.createElement("div");
    row.className = "share";
    row.style.setProperty("--hue", cssVar(hues[split]));
    row.innerHTML =
      '<span class="lab"></span>' +
      '<span class="bar"><i></i></span>' +
      '<span class="val"></span>';
    $(".lab", row).textContent = titleCase(split);
    $(".val", row).textContent = value.toFixed(1) + "%";
    grid.appendChild(row);
    const bar = $(".bar i", row);
    requestAnimationFrame(() => {
      // scaled against 50%, so 40.7% reads as the outlier it is
      bar.style.transform = "scaleX(" + Math.min(1, value / 50).toFixed(4) + ")";
    });
  });
}

function drawTable(rows) {
  const body = $("#results-rows");
  body.innerHTML = "";

  const trained = rows.filter((r) => !isBaseline(r.model));
  const bestF1 = trained.reduce(
    (max, r) => Math.max(max, r.F1_yes ?? 0), 0);

  // trained models first, then the two constant baselines
  const ordered = [
    ...MODEL_ORDER.map((k) => trained.find((r) => shortName(r.model) === k)).filter(Boolean),
    ...trained.filter((r) => !MODEL_ORDER.includes(shortName(r.model))),
    ...rows.filter((r) => isBaseline(r.model)),
  ];

  ordered.forEach((row) => {
    const tr = document.createElement("tr");
    if (isBaseline(row.model)) tr.className = "is-baseline";
    else if (row.F1_yes === bestF1) tr.className = "is-best";

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = shortName(row.model);
    tr.appendChild(th);

    [["threshold", 4], ["F1_yes", 4], ["precision_yes", 4], ["recall_yes", 4],
     ["ROC_AUC", 4], ["average_precision", 4], ["accuracy", 4]].forEach(([key, dp]) => {
      const td = document.createElement("td");
      td.textContent = row[key] === null || row[key] === undefined
        ? "—" : fmt(row[key], dp);
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
}

const SCENARIO_NOTE = {
  A: "Shuffled at random and stratified, so every partition carries the same " +
     "11.7% subscriber share. This is the usual way to split, and the kinder one.",
  B: "Cut in calendar order, so the models are tested on calls that came after " +
     "everything they learned from. This is the harder, more honest question.",
};

function renderScenario(which) {
  state.scenario = which;
  const data = state.results;
  const scenario = data.scenarios[which];
  const rows = (scenario && scenario.rows) || [];

  $("#scenario-note").textContent = SCENARIO_NOTE[which];
  $("#table-title").textContent =
    (scenario && scenario.label ? scenario.label : "Scenario " + which) +
    " — full test results";

  const trained = rows.filter((r) => !isBaseline(r.model));
  const always = rows.find((r) => r.model === "Always yes");
  $("#metrics-caveat").textContent = always
    ? "For reference, answering yes to everybody scores F1 " +
      fmt(always.F1_yes) + " in this scenario."
    : "";

  drawShares(data.shares[which] || {});
  drawTable(rows);

  if (trained.length) {
    drawMetricsChart(rows);
    drawPrChart(rows);
  } else {
    // Scenario B rows may be baselines only in the fallback data.
    [["metrics", "#chart-metrics"], ["pr", "#chart-pr"]].forEach(([key]) => {
      if (state.charts[key]) { state.charts[key].destroy(); state.charts[key] = null; }
    });
  }

  $$(".segmented button").forEach((button) => {
    button.setAttribute("aria-selected",
      button.dataset.scenario === which ? "true" : "false");
  });
  moveSegThumb();
}

function moveSegThumb() {
  const active = $('.segmented button[aria-selected="true"]');
  const thumb = $("#seg-thumb");
  if (!active || !thumb) return;
  thumb.style.width = active.offsetWidth + "px";
  thumb.style.transform = "translateX(" + (active.offsetLeft - 3) + "px)";
}

function initSegmented() {
  $$(".segmented button").forEach((button) => {
    button.addEventListener("click", () => renderScenario(button.dataset.scenario));
  });
  window.addEventListener("resize", moveSegThumb);
}

/* -------------------------------------------------------------- 12. boot */
async function boot() {
  initTheme();
  initNav();
  initReveals();
  initRipples();
  initSliders();
  initWizard();
  initExamples();
  initSegmented();

  $("#form").addEventListener("submit", (event) => {
    event.preventDefault();
    predict();
  });

  // the form's own re-validation whenever a dropdown moves
  $$("#form select").forEach((select) => {
    select.addEventListener("change", () => setBanner(null));
  });

  const retry = $("#api-retry");
  retry.addEventListener("click", async () => {
    retry.disabled = true;
    try { await startup(); } finally { retry.disabled = false; }
  });

  // Charts bake colours in, so redraw them when the theme flips.
  document.addEventListener("themechange", () => {
    if (state.results) renderScenario(state.scenario);
  });

  await startup();
}

/** Load everything the page needs from the API; survivable if it fails. */
async function startup() {
  setBanner(null);

  try {
    state.options = await loadOptions();
    buildForm(state.options);
    validateHistory();
  } catch (error) {
    console.error("Could not load the models:", error);
    setBanner("Could not load the models (about 520 KB). "
              + "Check your connection, then retry.");
  }

  state.results = await loadResults();
  renderScenario(state.scenario);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
