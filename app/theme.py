"""Visual design for the app: theme, palette and stylesheet.

Kept separate from app.py so the interface code stays readable.

Design intent
-------------
A reporting tool a bank analyst could plausibly be handed. The chrome is
deliberately neutral — paper-white surfaces, near-black ink, hairline rules —
so that the only saturated colour on the page is carrying meaning. One violet
accent marks interactive things; the status palette (green / amber / red) is
reserved for verdicts and never reused for decoration.

Colour decisions follow the project's data-visualisation guidance:

* Text always wears a text token, never a status colour, so a big number is ink
  and the coloured badge beside it carries the verdict.
* Status colour never travels alone — every badge pairs a dot with a word, and
  every callout pairs its coloured rule with a heading.
* Both colour modes are specified rather than flipped. Each ink was checked for
  contrast against the surface it actually sits on: on white, ink 17.6:1,
  secondary 6.4:1, muted 4.3:1, accent 5.6:1; on the dark surface, 15.4:1,
  7.9:1, 5.2:1 and 6.0:1.
* One sans for everything, including the figures. Tabular numerals are reserved
  for table columns that have to line up vertically; standalone numbers use
  proportional figures, which read better large.

Gradio ships its own look. Rather than fight it selector by selector, section 2
re-points Gradio's own design tokens at this palette, so native dropdowns,
sliders, tabs and tables inherit the design instead of sitting underneath it.
"""
from __future__ import annotations

import gradio as gr

# A deliberately plain base. Every visual decision is made in CSS below, which
# keeps the design in one readable place — and avoids passing font objects to
# launch(), which Gradio 6.33 cannot compare against its built-in themes.
THEME = gr.themes.Base()

CSS = """
/* ========================================================================
   1. Design tokens
   ======================================================================== */
:root, .light {
  --font:      "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, Consolas, monospace;

  --page:        #f7f7f8;
  --surface:     #ffffff;
  --surface-2:   #f2f3f5;
  --surface-3:   #ebecef;

  --ink:         #191919;
  --ink-soft:    #5c5f66;
  --ink-faint:   #767a82;
  --line:        #e4e5e8;
  --line-strong: #d3d5d9;

  --accent:      #6a4ce2;
  --accent-deep: #543bbd;
  --accent-soft: #f2effd;
  --accent-line: #ded6fa;

  --good:        #0aac23;
  --good-ink:    #006c10;
  --good-soft:   #e9f7ea;
  --good-line:   #c3e9c8;

  --warn:        #fbb315;
  --warn-ink:    #8a5a00;
  --warn-soft:   #fdf6e3;
  --warn-line:   #f2e2b4;

  --bad:         #dc3c3d;
  --bad-ink:     #b3272a;
  --bad-soft:    #fdeeee;

  --shadow-sm: 0 1px 2px rgba(25,25,25,.05);
  --shadow-md: 0 1px 2px rgba(25,25,25,.04), 0 10px 26px -16px rgba(25,25,25,.22);
}

.dark {
  --page:        #121316;
  --surface:     #17181c;
  --surface-2:   #1d1f24;
  --surface-3:   #24262c;

  --ink:         #efefef;
  --ink-soft:    #a9adb6;
  --ink-faint:   #868b95;
  --line:        #2a2c33;
  --line-strong: #3a3d45;

  --accent:      #9887ef;
  --accent-deep: #b1a4f4;
  --accent-soft: #211e38;
  --accent-line: #343057;

  --good:        #53c556;
  --good-ink:    #53c556;
  --good-soft:   #152a17;
  --good-line:   #28492a;

  --warn:        #fbb315;
  --warn-ink:    #f0c061;
  --warn-soft:   #2a2209;
  --warn-line:   #4a3c10;

  --bad:         #eb6263;
  --bad-ink:     #eb6263;
  --bad-soft:    #2d1719;

  --shadow-sm: 0 1px 2px rgba(0,0,0,.45);
  --shadow-md: 0 1px 2px rgba(0,0,0,.4), 0 12px 30px -18px rgba(0,0,0,.85);
}

/* ========================================================================
   2. Re-point Gradio's own tokens at the palette above.
   Declared on the container so they beat Gradio's :root values by
   inheritance, in either colour mode.
   ======================================================================== */
.gradio-container, .gradio-container.dark, .dark .gradio-container {
  --body-background-fill:        var(--page);
  --body-text-color:             var(--ink-soft);
  --body-text-color-subdued:     var(--ink-faint);
  --background-fill-primary:     var(--surface);
  --background-fill-secondary:   var(--surface-2);
  --panel-background-fill:       var(--surface);
  --panel-border-color:          var(--line);
  --border-color-primary:        var(--line);
  --border-color-accent:         var(--accent);
  --color-accent:                var(--accent);
  --color-accent-soft:           var(--accent-soft);

  --block-background-fill:       transparent;
  --block-border-color:          transparent;
  --block-border-width:          0px;
  --block-shadow:                none;
  --block-radius:                10px;

  /* The label pills, flattened to plain small-caps text. */
  --block-label-background-fill: transparent;
  --block-label-border-color:    transparent;
  --block-label-border-width:    0px;
  --block-label-text-color:      var(--ink-faint);
  --block-label-text-size:       11px;
  --block-label-text-weight:     600;
  --block-label-padding:         0;
  --block-label-radius:          0;
  --block-title-background-fill: transparent;
  --block-title-border-color:    transparent;
  --block-title-border-width:    0px;
  --block-title-text-color:      var(--ink-faint);
  --block-title-text-size:       11px;
  --block-title-text-weight:     600;
  --block-title-padding:         0;
  --block-title-radius:          0;
  --block-info-text-color:       var(--ink-faint);
  --block-info-text-size:        12px;

  --input-background-fill:       var(--surface);
  --input-background-fill-focus: var(--surface);
  --input-border-color:          var(--line-strong);
  --input-border-color-hover:    var(--ink-faint);
  --input-border-color-focus:    var(--accent);
  --input-border-width:          1px;
  --input-radius:                8px;
  --input-shadow:                none;
  --input-text-size:             14px;
  --input-placeholder-color:     var(--ink-faint);

  --button-large-radius:         8px;
  --button-small-radius:         8px;
  --button-large-text-size:      14px;
  --button-primary-background-fill:         var(--ink);
  --button-primary-background-fill-hover:   var(--ink-soft);
  --button-primary-border-color:            var(--ink);
  --button-primary-border-color-hover:      var(--ink-soft);
  --button-primary-text-color:              var(--surface);
  --button-primary-text-color-hover:        var(--surface);
  --button-secondary-background-fill:       var(--surface);
  --button-secondary-background-fill-hover: var(--surface-2);
  --button-secondary-border-color:          var(--line-strong);
  --button-secondary-text-color:            var(--ink);

  --slider-color:                       var(--accent);
  --checkbox-background-color-selected:  var(--accent);
  --checkbox-border-color-selected:      var(--accent);
  --checkbox-border-color-focus:         var(--accent);

  --link-text-color:          var(--accent);
  --link-text-color-hover:    var(--accent-deep);
  --link-text-color-active:   var(--accent-deep);
  --link-text-color-visited:  var(--accent);

  --table-border-color:         var(--line);
  --table-odd-background-fill:  var(--surface);
  --table-even-background-fill: var(--surface-2);
  --table-row-focus:            var(--accent-soft);

  --shadow-drop:    var(--shadow-sm);
  --shadow-drop-lg: var(--shadow-md);
  --layout-gap:     16px;
}

/* ========================================================================
   3. Page frame
   ======================================================================== */
body, .gradio-container { background: var(--page) !important; }

.gradio-container {
  max-width: 1080px !important;
  margin: 0 auto !important;
  padding: 28px 24px 8px !important;
  font-family: var(--font);
  color: var(--ink-soft);
  -webkit-font-smoothing: antialiased;
}
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li {
  color: var(--ink-soft); font-size: 14.5px; line-height: 1.68;
}
.gradio-container .prose strong { color: var(--ink); font-weight: 600; }
.gradio-container .prose a {
  color: var(--accent); text-decoration: underline;
  text-underline-offset: 2px; text-decoration-thickness: 1px;
}
.gradio-container code, .gradio-container .prose code {
  font-family: var(--font-mono); font-size: .86em; background: var(--surface-2);
  border: 1px solid var(--line); border-radius: 5px; padding: 1px 5px;
  color: var(--ink);
}
.gradio-container .prose h1, .gradio-container .prose h2,
.gradio-container .prose h3, .gradio-container .prose h4 { color: var(--ink); }
footer, .gradio-container > footer { display: none !important; }

/* ------------------------------------------------------------------------
   Gradio renders one gr.Group as two nested divs, both carrying elem_classes,
   so .card would draw its border twice. Keep the outer, mute the inner.
   ------------------------------------------------------------------------ */
.card .card {
  border: 0 !important; padding: 0 !important; margin: 0 !important;
  background: transparent !important; box-shadow: none !important;
}

/* .form and .styler paint themselves in the border colour and show 1px gaps
   through as separators. The inputs here carry their own borders, so drop the
   panel and space them normally. */
.gradio-container .form, .gradio-container .styler {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  overflow: visible !important;
}
.gradio-container .form { gap: 14px !important; }
.gradio-container .block { padding: 0 !important; background: transparent !important; }
.gradio-container .html-container { padding: 0 !important; }

/* A visible, on-palette focus ring. */
.gradio-container input:focus, .gradio-container textarea:focus,
.gradio-container select:focus, .gradio-container .wrap-inner:focus-within,
.gradio-container button:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 1px;
  border-color: var(--accent) !important;
  box-shadow: none !important;
}

/* ========================================================================
   4. Hero
   ======================================================================== */
#hero {
  position: relative;
  overflow: hidden;
  text-align: center;
  padding: 58px 40px 38px;
  margin-bottom: 30px;
  border: 1px solid var(--line);
  border-radius: 16px;
  background:
    radial-gradient(760px 300px at 50% -70%, var(--accent-soft), transparent 72%),
    var(--surface);
  box-shadow: var(--shadow-sm);
}
#hero::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--accent) 0%, var(--accent) 45%,
                              var(--good) 100%);
}
#hero .eyebrow {
  margin: 0 0 14px; font-size: 11px; font-weight: 600; letter-spacing: .16em;
  text-transform: uppercase; color: var(--accent);
}
#hero h1 {
  margin: 0 auto 16px; max-width: 16ch;
  font-size: clamp(32px, 4.4vw, 46px); line-height: 1.1;
  font-weight: 700; letter-spacing: -.025em; color: var(--ink);
}
#hero .lede {
  margin: 0 auto; max-width: 66ch;
  font-size: 15px; line-height: 1.7; color: var(--ink-soft);
}
#hero .lede b { color: var(--ink); font-weight: 600; }
#hero .lede a {
  color: var(--accent); text-decoration: underline; text-underline-offset: 2px;
}

/* Stat strip: columns divided by hairlines, not four boxes. */
.stats {
  display: grid; grid-template-columns: repeat(4, 1fr);
  margin: 38px auto 0; padding-top: 28px; max-width: 820px;
  border-top: 1px solid var(--line);
}
.stat { padding: 0 12px; }
.stat + .stat { border-left: 1px solid var(--line); }
.stat .v {
  font-size: 30px; font-weight: 650; letter-spacing: -.02em;
  color: var(--ink); line-height: 1.1;
}
.stat .k {
  margin-top: 7px; font-size: 10.5px; font-weight: 600; letter-spacing: .09em;
  text-transform: uppercase; color: var(--ink-faint);
}

/* ========================================================================
   5. Tabs
   ======================================================================== */
.tab-wrapper {
  border: 0 !important;
  background: transparent !important;
  border-bottom: 1px solid var(--line) !important;
  margin-bottom: 26px !important;
}
.tab-container:not(.visually-hidden) {
  justify-content: center !important;
  gap: 2px !important;
  border: 0 !important;
  background: transparent !important;
  padding: 0 !important;
  flex-wrap: wrap;
}
.tab-button {
  background: transparent !important;
  border: 0 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 11px 18px !important;
  margin: 0 !important;
  font-family: var(--font) !important;
  font-size: 13.5px !important;
  font-weight: 550 !important;
  color: var(--ink-faint) !important;
  white-space: nowrap;
  transition: color .15s ease, border-color .15s ease;
}
.tab-button:hover { color: var(--ink) !important; }
.tab-button.active, .tab-button.selected {
  color: var(--ink) !important;
  font-weight: 650 !important;
  border-bottom-color: var(--accent) !important;
  background: transparent !important;
}
.tab-content, .tabitem {
  border: 0 !important; background: transparent !important; padding: 0 !important;
}

/* ========================================================================
   6. Cards and section headings
   ======================================================================== */
.card {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  padding: 20px 20px 18px !important;
  margin-bottom: 16px !important;
  box-shadow: var(--shadow-sm);
  overflow: visible !important;
}
.card-title {
  margin: 0 0 2px !important;
  font-size: 12px !important; font-weight: 650 !important;
  letter-spacing: .07em; text-transform: uppercase; color: var(--ink) !important;
}
.card-note {
  margin: 0 0 14px !important;
  font-size: 12.8px !important; color: var(--ink-faint) !important; line-height: 1.5;
}

h3.section {
  margin: 34px 0 6px !important;
  text-align: center;
  font-size: 21px !important; font-weight: 650 !important;
  letter-spacing: -.015em; color: var(--ink) !important;
}
p.section-note {
  margin: 0 auto 18px !important; max-width: 74ch; text-align: center;
  font-size: 13.8px !important; line-height: 1.65; color: var(--ink-faint) !important;
}
p.section-note b { color: var(--ink-soft); font-weight: 600; }
p.section-note code { font-size: 12.4px; }

/* ========================================================================
   7. Result card: badge, score, meter
   ======================================================================== */
#result .card { padding: 24px 22px 20px !important; }

.badge {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 5px 11px 5px 9px; border-radius: 999px;
  font-size: 11.5px; font-weight: 650; letter-spacing: .05em;
  text-transform: uppercase; border: 1px solid transparent;
}
.badge .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.badge.call {
  color: var(--good-ink); background: var(--good-soft); border-color: var(--good-line);
}
.badge.skip {
  color: var(--ink-soft); background: var(--surface-2); border-color: var(--line-strong);
}

.score {
  margin: 14px 0 2px;
  font-size: 52px; font-weight: 700; letter-spacing: -.035em;
  line-height: 1; color: var(--ink);
}
p.score-label {
  margin: 0 0 20px !important;
  font-size: 12.6px !important; color: var(--ink-faint) !important;
}

.meter { margin: 0 0 16px; }
.meter .track {
  position: relative; height: 9px; border-radius: 999px;
  background: var(--surface-3);
}
.meter .fill {
  height: 100%; border-radius: 999px; background: var(--accent);
  transition: width .35s ease;
}
.meter .fill.good { background: var(--good); }
.meter .mark {
  position: absolute; top: -4px; width: 2px; height: 17px;
  background: var(--ink); border-radius: 1px; transform: translateX(-1px);
}
.meter .mark::after {
  content: attr(data-label);
  position: absolute; top: 21px; left: 50%; transform: translateX(-50%);
  white-space: nowrap; font-size: 10px; font-weight: 600; letter-spacing: .04em;
  color: var(--ink-faint);
}
.meter .ends {
  display: flex; justify-content: space-between; margin-top: 26px;
  font-size: 10.5px; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; color: var(--ink-faint);
}

.readout {
  padding-top: 14px; border-top: 1px solid var(--line);
  font-size: 13.2px; line-height: 1.62; color: var(--ink-soft);
}
.readout + .readout { margin-top: 10px; }
.readout b { color: var(--ink); font-weight: 650; }
.readout .mono { font-family: var(--font-mono); font-size: 12.4px; color: var(--ink); }

/* ========================================================================
   7b. The guided flow: progress bar, model chooser, step navigation
   ======================================================================== */
.stepper {
  display: flex; align-items: center; justify-content: center;
  flex-wrap: wrap; gap: 0; list-style: none;
  margin: 2px 0 24px; padding: 0;
}
.stepper li { display: flex; align-items: center; gap: 9px; }
.stepper li .n {
  width: 25px; height: 25px; border-radius: 50%;
  display: grid; place-items: center;
  font-size: 11.5px; font-weight: 650;
  background: var(--surface); border: 1px solid var(--line-strong);
  color: var(--ink-faint);
}
.stepper li .t {
  font-size: 12.5px; font-weight: 600; letter-spacing: .01em;
  color: var(--ink-faint); white-space: nowrap;
}
.stepper li.active .n {
  background: var(--accent); border-color: var(--accent); color: #ffffff;
}
.stepper li.active .t { color: var(--ink); }
.stepper li.done .n {
  background: var(--good-soft); border-color: var(--good-line);
  color: var(--good-ink);
}
.stepper li.done .t { color: var(--ink-soft); }
.stepper li::after {
  content: ""; width: 34px; height: 1px;
  background: var(--line-strong); margin: 0 12px;
}
.stepper li:last-child::after { display: none; }

/* Step navigation: Back on the left, the forward action on the right. */
.nav { margin: 4px 0 8px !important; justify-content: space-between !important; }
.nav.nav-end { justify-content: flex-end !important; }
.nav button { flex: 0 0 auto !important; min-width: 150px; }

/* The model chooser, as pickable cards rather than a dropdown. */
#model-pick .wrap {
  display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(158px, 1fr)) !important;
  gap: 10px !important;
}
#model-pick label {
  display: flex !important; align-items: center; gap: 9px;
  margin: 0 !important; padding: 13px 14px !important;
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  font-size: 13.5px !important; font-weight: 550 !important;
  color: var(--ink) !important;
  cursor: pointer; transition: border-color .15s ease, background .15s ease;
}
#model-pick label:hover { border-color: var(--line-strong) !important; }
#model-pick label.selected,
#model-pick label:has(input:checked) {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
  box-shadow: inset 0 0 0 1px var(--accent);
}

.model-detail { margin-top: 14px; }
.model-detail .mini {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
  gap: 12px; margin-top: 14px; padding-top: 14px;
  border-top: 1px solid var(--line);
}
.model-detail .mini > div { display: flex; flex-direction: column; gap: 4px; }
.model-detail .mini .k {
  font-size: 10.5px; font-weight: 650; letter-spacing: .07em;
  text-transform: uppercase; color: var(--ink-faint);
}
.model-detail .mini .v {
  font-size: 15px; font-weight: 600; color: var(--ink);
  font-variant-numeric: tabular-nums;
}

/* The measure switcher above the chart: a compact segmented control. */
#metric-pick .wrap {
  display: flex !important; flex-wrap: wrap; gap: 0 !important;
  border: 1px solid var(--line-strong); border-radius: 9px;
  padding: 3px !important; background: var(--surface-2);
  width: fit-content; margin-bottom: 18px;
}
#metric-pick label {
  margin: 0 !important; padding: 7px 14px !important;
  border: 0 !important; border-radius: 6px !important;
  background: transparent !important;
  font-size: 12.5px !important; font-weight: 600 !important;
  color: var(--ink-faint) !important; cursor: pointer;
  transition: background .15s ease, color .15s ease;
}
#metric-pick label input { display: none !important; }
#metric-pick label:hover { color: var(--ink) !important; }
#metric-pick label.selected,
#metric-pick label:has(input:checked) {
  background: var(--surface) !important; color: var(--ink) !important;
  box-shadow: var(--shadow-sm);
}

/* ------------------------------------------------------------------------
   The comparison chart. One measure at a time, so one hue and no legend;
   the title says what is plotted. Bars are capped well under 24px, rounded
   at the data end and square at the baseline, with the value at the tip.
   ------------------------------------------------------------------------ */
.chart { margin: 0; }
.chart-title {
  margin: 0 0 4px; font-size: 14.5px; font-weight: 650; color: var(--ink);
}
.chart-sub {
  margin: 0 0 18px; font-size: 12.6px; line-height: 1.55;
  color: var(--ink-faint); max-width: 76ch;
}
.bars { display: flex; flex-direction: column; gap: 9px; }
.bar-row { display: grid; grid-template-columns: 148px minmax(0, 1fr);
           align-items: center; gap: 14px; }
.bar-label {
  font-size: 12.8px; font-weight: 600; color: var(--ink);
  text-align: right; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;
}
.bar-track {
  position: relative; height: 18px;
  border-left: 1px solid var(--line-strong);   /* the baseline, hairline */
}
.bar-fill {
  height: 100%; background: var(--accent);
  border-radius: 0 4px 4px 0;                  /* square at the baseline */
  transition: width .4s ease;
}
.bar-value {
  position: absolute; top: 50%; transform: translateY(-50%);
  margin-left: 9px; white-space: nowrap;
  font-size: 12.5px; font-weight: 650; color: var(--ink);
  font-variant-numeric: tabular-nums;
  transition: left .4s ease;
}
.bar-value.inside {
  transform: translate(-100%, -50%); margin-left: -9px; color: #ffffff;
}
.bar-row.base .bar-fill { background: var(--line-strong); }
.bar-row.base .bar-label { color: var(--ink-faint); }
.bar-row.base .bar-value { color: var(--ink-faint); }
.bar-row.base .bar-value.inside { color: var(--ink); }
.chance {
  position: absolute; left: 50%; top: -3px; bottom: -3px;
  width: 1px; background: var(--ink-faint);    /* solid hairline, not dashed */
}
.chart-note {
  margin: 16px 0 0; padding-top: 12px; border-top: 1px solid var(--line);
  font-size: 12.2px; line-height: 1.55; color: var(--ink-faint);
}

/* The three one-click example profiles on step 1. */
button.example-btn {
  text-align: left !important;
  padding: 12px 15px !important;
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  font-size: 13.2px !important; font-weight: 650 !important;
  color: var(--ink) !important;
  line-height: 1.45 !important;
  transition: border-color .15s ease, background .15s ease;
}
button.example-btn:hover {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
}
p.example-note {
  margin: 7px 2px 0 !important;
  font-size: 12.2px !important; line-height: 1.45;
  color: var(--ink-faint) !important;
}

/* The headline finding in the hero. */
#hero .finding {
  margin: 20px auto 0; max-width: 72ch; padding: 13px 18px;
  background: var(--accent-soft); border: 1px solid var(--accent-line);
  border-radius: 10px;
  font-size: 13.6px; line-height: 1.6; color: var(--ink-soft);
}
#hero .finding b { color: var(--ink); font-weight: 650; }
#hero .finding i { color: var(--ink); font-style: italic; }

/* ========================================================================
   8. Stat tiles and callouts
   ======================================================================== */
.tiles {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(176px, 1fr));
  gap: 12px; margin: 0 0 20px;
}
.tile {
  background: var(--surface); border: 1px solid var(--line);
  border-left: 3px solid var(--line-strong);
  border-radius: 10px; padding: 14px 16px 13px;
}
.tile.good { border-left-color: var(--good); }
.tile.warn { border-left-color: var(--warn); }
.tile .k {
  font-size: 10.5px; font-weight: 650; letter-spacing: .08em;
  text-transform: uppercase; color: var(--ink-faint);
}
.tile .v {
  margin-top: 7px; font-size: 25px; font-weight: 650;
  letter-spacing: -.02em; line-height: 1.1; color: var(--ink);
}
.tile .s { margin-top: 5px; font-size: 12px; color: var(--ink-faint); line-height: 1.45; }

.callout {
  margin: 18px 0; padding: 16px 18px;
  background: var(--accent-soft); border: 1px solid var(--accent-line);
  border-left: 3px solid var(--accent); border-radius: 10px;
}
.callout.good {
  background: var(--good-soft); border-color: var(--good-line);
  border-left-color: var(--good);
}
.callout.warn {
  background: var(--warn-soft); border-color: var(--warn-line);
  border-left-color: var(--warn);
}
.callout h4 {
  margin: 0 0 7px; font-size: 12.5px; font-weight: 650;
  letter-spacing: .05em; text-transform: uppercase; color: var(--ink);
}
.callout p { margin: 0 0 8px; font-size: 13.4px; line-height: 1.62; color: var(--ink-soft); }
.callout p:last-child { margin-bottom: 0; }
.callout b { color: var(--ink); font-weight: 650; }
.callout code { font-size: 12.2px; }

/* ========================================================================
   9. Tables — tabular numerals, because these columns are read down
   ======================================================================== */
.gradio-container table { font-variant-numeric: tabular-nums; }
.gradio-container .table-wrap {
  border: 1px solid var(--line) !important; border-radius: 10px !important;
  box-shadow: var(--shadow-sm); overflow: auto;
}
/* Gradio sets table cells in the mono face; these are words as often as
   numbers, so use the UI sans and let tabular-nums do the aligning. */
.gradio-container table, .gradio-container thead, .gradio-container tbody,
.gradio-container tr, .gradio-container td, .gradio-container th,
.gradio-container .cell-wrap {
  font-family: var(--font) !important;
}
.gradio-container thead th, .gradio-container .table-header {
  background: var(--surface-2) !important;
  font-size: 11px !important; font-weight: 650 !important;
  letter-spacing: .06em; text-transform: uppercase; color: var(--ink-faint) !important;
}
.gradio-container tbody td { font-size: 13px !important; color: var(--ink-soft) !important; }
.prose table {
  font-variant-numeric: tabular-nums; width: 100%;
  border-collapse: collapse; font-size: 13px;
}
.prose thead th {
  text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line-strong);
  font-size: 10.5px; font-weight: 650; letter-spacing: .07em;
  text-transform: uppercase; color: var(--ink-faint);
}
.prose tbody td { padding: 7px 10px; border-bottom: 1px solid var(--line); }
.prose tbody tr:last-child td { border-bottom: 0; }

/* ========================================================================
   10. Figures, examples, footer
   ======================================================================== */
.gradio-container img {
  border-radius: 10px; border: 1px solid var(--line); background: #ffffff;
}
p.figure-cap {
  margin: 8px auto 26px !important; max-width: 74ch; text-align: center;
  font-size: 12.4px !important; line-height: 1.55; color: var(--ink-faint) !important;
}

#page-footer {
  margin: 44px 0 20px; padding-top: 22px;
  border-top: 1px solid var(--line); text-align: center;
  font-size: 12.3px; line-height: 1.7; color: var(--ink-faint);
}
#page-footer a {
  color: var(--accent); text-decoration: underline; text-underline-offset: 2px;
}
#page-footer b { color: var(--ink-soft); }

/* ========================================================================
   11. Small screens
   ======================================================================== */
@media (max-width: 760px) {
  .gradio-container { padding: 16px 14px 8px !important; }
  #hero { padding: 40px 20px 28px; }
  .stats { grid-template-columns: repeat(2, 1fr); gap: 20px 0; max-width: none; }
  .stat:nth-child(3) { border-left: 0; }
  .score { font-size: 42px; }
  .bar-row { grid-template-columns: 92px minmax(0, 1fr); gap: 9px; }
  .bar-label { font-size: 11.6px; }
  .stepper li::after { width: 14px; margin: 0 6px; }
}
"""

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2\
?family=Inter:wght@400;500;600;700\
&family=JetBrains+Mono:wght@400;500&display=swap">
<meta name="description" content="Five machine learning models predicting bank
term-deposit subscription, compared on identical held-out customers.">
<script>
/* The palette is designed light-first. Open in light mode unless the visitor
   has explicitly chosen otherwise, in which case respect their choice.
   replaceState runs before Gradio's deferred bundle reads the URL, so there is
   no reload. */
(function () {
  try {
    var url = new URL(window.location.href);
    if (!url.searchParams.has("__theme")) {
      url.searchParams.set("__theme", "light");
      window.history.replaceState({}, "", url);
    }
  } catch (e) { /* nothing to do: the dark palette is fully specified */ }
})();
</script>
"""
