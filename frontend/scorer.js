/* ==========================================================================
   In-browser scoring for all five models.

   A line-by-line port of model_utils.predict_one and app/features_runtime.py.
   Hugging Face hosts only Static Spaces for free, so there is no Python on the
   deployed site; everything below runs on the visitor's machine from the files
   written by export_browser_bundle.py.

   verify_browser_bundle.py checks this port against the Python path on all
   9,039 held-out test customers before anything is deployed.

   Exports a single global: window.Scorer
   ========================================================================== */
"use strict";

(function (global) {

  /* ------------------------------------------------------------- helpers */

  /** Python's round(): half away from zero is NOT what it does — it rounds
   *  half to even. Matching it keeps displayed percentiles and weights
   *  identical to the server's. */
  function pyRound(value, digits) {
    if (!Number.isFinite(value)) return value;
    // Not Math.round(value * 10**digits): that multiply rounds to the nearest
    // double first, which can push a value across a .5 boundary that Python
    // -- working on the exact decimal expansion -- never crosses.
    // toFixed is specified on the exact value of the double, so it agrees.
    //
    // The one remaining difference is an exact tie, which toFixed breaks
    // upward and Python breaks to even. No coefficient, threshold or
    // percentile in this model is such a value, and verify_browser_bundle.py
    // checks every one of them.
    return Number(value.toFixed(digits));
  }

  /** numpy.digitize(x, edges, right=True) == how many edges are < x. */
  function digitizeRight(value, edges) {
    let count = 0;
    for (let i = 0; i < edges.length; i += 1) {
      if (edges[i] < value) count += 1;
    }
    return count;
  }

  /** pandas.cut with right=True: the first bin whose upper edge is >= value.
   *  `edges` excludes the -Infinity lower bound; labels[i] covers
   *  (edges[i-1], edges[i]]. */
  function cut(value, edges, labels) {
    for (let i = 0; i < edges.length; i += 1) {
      if (value <= edges[i]) return labels[i];
    }
    return labels[labels.length - 1];
  }

  /* ------------------------------------------------- feature preparation */

  const RAW_CATEGORIES = ["job", "marital", "education", "default", "housing",
                          "loan", "contact", "month", "poutcome"];

  /**
   * The 15 prepared features, exactly as app/features_runtime.build_features
   * produces them.
   * @param {object} record raw customer
   * @param {object} params the exported parameter bundle
   * @returns {object} feature name -> category string
   */
  function buildFeatures(record, params) {
    const out = {};

    RAW_CATEGORIES.forEach((name) => {
      const value = record[name];
      out[name] = (value === null || value === undefined)
        ? "missing" : String(value).trim().toLowerCase();
    });

    out.day = String(parseInt(record.day, 10));

    ["age", "balance"].forEach((name) => {
      let value = Number(record[name]);
      if (!Number.isFinite(value)) value = params.medians[name];
      out[name + "_bin"] = "bin_" + digitizeRight(value, params.bin_edges[name]);
    });

    out.campaign_group = cut(Number(record.campaign),
      [1, 3, 7, Infinity], ["1", "2-3", "4-7", "8+"]);

    out.previous_group = cut(Number(record.previous),
      [0, 1, 3, 7, Infinity], ["0", "1", "2-3", "4-7", "8+"]);

    out.contact_recency = cut(Number(record.pdays),
      [-1, 30, 90, 180, 365, Infinity],
      ["never", "0-30", "31-90", "91-180", "181-365", "366+"]);

    return out;
  }

  /* ---------------------------------------------------------- encodings */

  /** Ordinal codes + 1, matching `ordinal_encoder.transform(f) + 1`.
   *  An unseen category encodes to -1, so it becomes 0 here. */
  function ordinalCodes(features, params) {
    const maps = params.encoders.ordinal;
    return params.feature_names.map((name, i) => {
      const index = maps[i][features[name]];
      return (index === undefined ? -1 : index) + 1;
    });
  }

  /** The active one-hot column indices, ascending.
   *  handle_unknown='ignore' means an unseen category contributes no column. */
  function onehotIndices(features, params) {
    const maps = params.encoders.onehot;
    const offsets = params.encoders.offsets;
    const active = [];
    params.feature_names.forEach((name, i) => {
      const index = maps[i][features[name]];
      if (index !== undefined) active.push(offsets[i] + index);
    });
    return active;                       // already ascending by construction
  }

  /* ------------------------------------------------------- the models */

  /** ID3: the same walk as app/id3_runtime.predict_one. */
  function scoreId3(root, features) {
    let node = root;
    while (node.feature !== null && node.feature !== undefined) {
      const value = String(features[node.feature]);
      const children = node.children;
      if (!Object.prototype.hasOwnProperty.call(children, value)) break;
      node = children[value];
    }
    return node.p_yes;
  }

  /** CategoricalNB.predict_proba()[0, 1]. */
  function scoreNb(nb, codes) {
    const jll = nb.class_log_prior.slice();
    for (let f = 0; f < codes.length; f += 1) {
      const table = nb.feature_log_prob[f];
      const code = codes[f];
      for (let c = 0; c < jll.length; c += 1) {
        // A code past the table's width cannot happen for a fitted category,
        // but guard anyway rather than produce NaN.
        jll[c] += (code < table[c].length) ? table[c][code] : 0;
      }
    }
    const peak = Math.max(...jll);
    let total = 0;
    for (let c = 0; c < jll.length; c += 1) total += Math.exp(jll[c] - peak);
    return Math.exp(jll[1] - peak) / total;
  }

  /** DecisionTreeClassifier.predict_proba()[0, 1], walking the node arrays. */
  function scoreTree(tree, activeSet) {
    let node = 0;
    while (tree.feature[node] >= 0) {
      const column = tree.feature[node];
      const value = activeSet.has(column) ? 1 : 0;
      node = (value <= tree.threshold[node]) ? tree.left[node] : tree.right[node];
    }
    return tree.p_yes[node];
  }

  /** Linear SVC decision_function: the one-hot rows make this a plain sum. */
  function scoreLinear(linear, indices) {
    let total = linear.intercept;
    for (let i = 0; i < indices.length; i += 1) total += linear.coef[indices[i]];
    return total;
  }

  /**
   * RBF SVC decision_function.
   *
   * Both the input and every support vector are one-hot rows with exactly
   * `width` active columns, so
   *     ||x - sv||^2 = width + width - 2 * overlap
   * and the kernel can only take `width + 1` distinct values. Those are
   * precomputed once, which turns the whole sum into one table lookup and one
   * multiply-add per support vector.
   */
  function scoreRbf(rbf, mask, support, dual) {
    const width = rbf.width;
    let total = rbf.intercept;
    for (let i = 0, base = 0; i < rbf.n_support; i += 1, base += width) {
      let overlap = 0;
      for (let j = 0; j < width; j += 1) {
        if (mask[support[base + j]]) overlap += 1;
      }
      total += dual[i] * rbf.kernelByOverlap[overlap];
    }
    return total;
  }

  /* ------------------------------------------------------ the Scorer API */

  class Scorer {
    constructor(params, support, dual) {
      this.params = params;
      this.support = support;          // Uint8Array, n_support * width
      this.dual = dual;                // Float64Array, n_support

      // exp(-gamma * (2*width - 2*overlap)) for overlap = 0..width
      const { gamma, width } = params.rbf;
      params.rbf.kernelByOverlap = [];
      for (let k = 0; k <= width; k += 1) {
        params.rbf.kernelByOverlap.push(Math.exp(-gamma * (2 * width - 2 * k)));
      }
    }

    /** Load the three exported files. */
    static async load(base = "model/") {
      const [params, svBuffer, dualBuffer] = await Promise.all([
        fetch(base + "params.json").then((r) => {
          if (!r.ok) throw new Error("params.json " + r.status);
          return r.json();
        }),
        fetch(base + "rbf_sv.bin").then((r) => {
          if (!r.ok) throw new Error("rbf_sv.bin " + r.status);
          return r.arrayBuffer();
        }),
        fetch(base + "rbf_dual.bin").then((r) => {
          if (!r.ok) throw new Error("rbf_dual.bin " + r.status);
          return r.arrayBuffer();
        }),
      ]);
      return new Scorer(params, new Uint8Array(svBuffer),
                        new Float64Array(dualBuffer));
    }

    /** model_utils.validate_record, word for word. */
    validate(record) {
      const previous = parseInt(record.previous, 10);
      const pdays = parseInt(record.pdays, 10);
      if (!Number.isInteger(previous) || !Number.isInteger(pdays)) {
        return "pdays and previous must be whole numbers.";
      }
      if (previous === 0 && pdays !== -1) {
        return "This customer has never been contacted before (previous = 0), "
             + "so 'days since last contact' must be −1. You gave "
             + pdays + ".";
      }
      if (previous > 0 && pdays < 0) {
        return "This customer was contacted " + previous + " time"
             + (previous === 1 ? "" : "s") + " before, so 'days since last "
             + "contact' must be 0 or more, not −1.";
      }
      return null;
    }

    /** model_utils._percentile. */
    percentile(name, value) {
      const quantiles = this.params.score_quantiles[name];
      if (!quantiles || !quantiles.length) return NaN;
      const steps = quantiles.length - 1;
      // searchsorted(..., side="right") == how many entries are <= value
      let low = 0;
      let high = quantiles.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (quantiles[mid] <= value) low = mid + 1; else high = mid;
      }
      return pyRound(100 * Math.min(low, steps) / steps, 1);
    }

    /** All five models for one raw customer. Mirrors predict_one(). */
    predict(record) {
      const p = this.params;
      const features = buildFeatures(record, p);

      const codes = ordinalCodes(features, p);
      const indices = onehotIndices(features, p);
      const activeSet = new Set(indices);
      const mask = new Uint8Array(p.encoders.n_columns);
      indices.forEach((i) => { mask[i] = 1; });

      const raw = {};
      p.model_order.forEach((name) => {
        switch (p.kinds[name]) {
          case "id3":
            raw[name] = scoreId3(p.id3, features); break;
          case "categorical_nb":
            raw[name] = scoreNb(p.nb, codes); break;
          case "sklearn_proba":
            raw[name] = scoreTree(p.tree, activeSet); break;
          case "svm_decision":
            raw[name] = (name === "Linear SVM")
              ? scoreLinear(p.linear, indices)
              : scoreRbf(p.rbf, mask, this.support, this.dual);
            break;
          default:
            throw new Error("unknown model kind: " + p.kinds[name]);
        }
      });

      const PROBABILITY = new Set(["id3", "categorical_nb", "sklearn_proba"]);
      const models = p.model_order.map((name) => {
        const score = raw[name];
        const threshold = p.thresholds[name];
        return {
          model: name,
          score: score,
          threshold: threshold,
          kind: PROBABILITY.has(p.kinds[name]) ? "probability" : "decision_value",
          yes: score >= threshold,
          percentile: this.percentile(name, score),
          threshold_percentile: this.percentile(name, threshold),
        };
      });

      return {
        votes: models.filter((m) => m.yes).length,
        model_count: models.length,
        features: features,
        models: models,
        contributions: this.contributions(indices),
        base_rate: p.base_rate,
      };
    }

    /** model_utils.linear_contributions. */
    contributions(indices) {
      const p = this.params;
      const names = p.encoders.column_names;
      const coef = p.linear.coef;

      // Built in ascending column order, then stable-sorted, so ties keep the
      // same order Python's list.sort gives them.
      const rows = indices.map((i) => [String(names[i]), pyRound(coef[i], 4)]);
      rows.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

      let sum = 0;
      indices.forEach((i) => { sum += coef[i]; });
      return {
        rows: rows,
        bias: pyRound(p.linear.intercept, 4),
        total: pyRound(sum + p.linear.intercept, 4),
      };
    }
  }

  global.Scorer = Scorer;
  // exported for the verification harness, which runs this file under Node
  global.__scorerInternals = { buildFeatures, digitizeRight, cut, pyRound };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { Scorer, buildFeatures, digitizeRight, cut, pyRound };
  }

})(typeof window !== "undefined" ? window : globalThis);
