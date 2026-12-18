"use strict";

// Each trace is the original parity.py result, including its separate replay if present.
async function readEvidence() {
  const bytes = Uint8Array.from(atob(window.parityData), character => character.charCodeAt(0));
  delete window.parityData;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const evidence = await new Response(stream).json();
  for (const trace of Object.values(evidence.runs)) {
    for (const scores of [trace, trace.replay].filter(Boolean)) {
      for (const key of ["prompt_ids", "generated_ids", "logprobs", "top5", "full_kl"]) {
        if (scores[key]) scores[key] = scores[key].flatMap(index => evidence.chunks[index]);
      }
    }
  }
  delete evidence.chunks;
  return evidence;
}

const labels = {transformers: "Transformers", nanosgl: "nanosgl", sglang: "SGLang"};
const modeTitles = {greedy: "Greedy", sampling: "Temperature 1"};
const pairs = {
  transformers: ["transformers", "nanosgl"],
  sglang: ["nanosgl", "sglang"],
  independent: ["transformers", "sglang"]
};
const titles = {france: "France", "kv-cache": "KV cache", "financial-report": "Financial report",
  mallard: "Mallard", PIA26811: "Phobos transit", candy: "Candy"};
const credits = {mallard: "Jon Sullivan · PD Photo.org", PIA26811: "PIA26811 · NASA/JPL-Caltech/ASU/MSSS/SSI",
  candy: "Hugging Face · Documentation images"};
const icons = {
  france: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM2 12h20M12 2q-9 10 0 20 9-10 0-20Z",
  "kv-cache": "m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5",
  "financial-report": "M5 2h10l4 4v16H5ZM9 17v-3m3 3V9m3 8v-5",
  arrow: "m9 5 7 7-7 7", next: "M4 12h16m-7-7 7 7-7 7", close: "M6 6l12 12m0-12L6 18",
  check: "m5 12 5 5 9-10", split: "M3 6h5c6 0 4 12 10 12h3m-3-3 3 3-3 3M3 18h5c6 0 4-12 10-12h3m-3-3 3 3-3 3",
  copy: "M8 8h13v13H8zM3 16V3h13"
};
const icon = name => `<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[name]}"/></svg>`;
const escapeHTML = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const count = value => value.toLocaleString("en-US");
const ratio = (numerator, denominator) => `<span>${count(numerator)}<span class="denominator"> / ${count(denominator)}</span></span>`;
const sum = values => values.reduce((total, value) => total + value, 0);
const formatScore = value => value === 0 ? "0" : Math.abs(value) < .0001 ? value.toExponential(3) : value.toFixed(6);
const $ = selector => document.querySelector(selector);
const joinHTML = (values, render) => values.map(render).join("");
const engineLabel = library => `<span class="engine ${library}">${labels[library]}</span>`;
function reasoningCount(trace) {
  if (!trace) return -1;
  return inkling ? trace.reasoning_tokens ?? -1 : trace.generated_ids.indexOf(248069); // </think>
}
const renderJSON = value => `<pre>${escapeHTML(JSON.stringify(value, null, 2))}</pre>`;

let evidence, modelName, inkling, modes, libraries, inputs, seeds, view;
function readView() {
  const [page, query] = location.hash.slice(1).split("?");
  const params = new URLSearchParams(query);
  const choose = (name, options) => options.find(option => String(option) === params.get(name)) ?? options[0];
  const mode = choose("mode", modes);
  // SGLang may cover only some inputs. Never substitute another engine's result.
  const available = evidence.comparisons[`sglang-${mode}-comparison`]?.length;
  const pair = choose("pair", available ? Object.keys(pairs) : ["transformers"]);
  const rows = getComparisons(pair, mode);
  inputs = [...new Set(rows.map(row => row.example_name))];
  const input = choose("input", inputs);
  seeds = rows.filter(row => row.example_name === input).map(row => row.seed);
  const seed = choose("seed", seeds);
  const comparison = rows.find(row => row.example_name === input && row.seed === seed);
  libraries = Object.keys(labels).filter(library => getRun(library, input, seed));
  return {
    page: ["overview", "inputs", "tokens", "method"].includes(page) ? page : "overview",
    input, pair, mode, seed,
    source: choose("source", ["compare", ...(comparison.free_prefix ? ["prefix"] : []), ...libraries]),
    score: Math.max(0, parseInt(params.get("score"), 10) || 0)
  };
}

function linkTo(changes) {
  const {page, ...params} = {...view, ...changes};
  if (params.mode === "greedy") delete params.seed;
  if (page !== "tokens") { delete params.source; delete params.score; }
  return `#${page}?${new URLSearchParams(params)}`;
}

function select(name, options, label, current = view[name]) {
  return `<select data-field="${name}" aria-label="${label}">${joinHTML(Object.entries(options),
    ([key, title]) => `<option value="${key}" ${key === String(current) ? "selected" : ""}>${escapeHTML(title)}</option>`
  )}</select>`;
}

function pairSelector() {
  if (!getComparisons("sglang").length) return '<span class="muted">Transformers vs nanosgl</span>';
  return select("pair", Object.fromEntries(Object.entries(pairs).map(([key, [left, right]]) =>
    [key, `${labels[left]} vs ${labels[right]}`])), "Comparison");
}

function getRun(library, input = view.input, seed = view.seed) {
  return evidence.runs[`${input}/${library}-${seed === null ? "greedy" : "sample-" + seed}`];
}

function getComparisons(pair = view.pair, mode = view.mode) {
  if (pair === "transformers") return evidence.comparisons[mode];
  return (evidence.comparisons[`sglang-${mode}-comparison`] ?? []).filter(row => row.reference === pairs[pair][0]);
}

function getComparison(input = view.input, seed = view.seed, pair = view.pair) {
  return getComparisons(pair).find(row => row.example_name === input && row.seed === seed);
}

// Inspect the history used for the selected comparison. Each library still
// exposes its own independently generated sequence in the single-library view.
function comparedScores(row, input = view.input) {
  const [left, right] = pairs[view.pair].map(library => getRun(library, input));
  return [row.reference_replayed ? left.replay : left, row.replayed ? right.replay : right];
}

function mediaPath(input) {
  const item = getRun("transformers", input).request.messages.at(-1).content[0];
  if (item.type === "text") return null;
  const file = item[item.type].split("/").at(-1);
  return window.parityMedia?.[file] ?? "inputs/media/" + encodeURIComponent(file);
}

function thumbnail(input) {
  const path = mediaPath(input);
  if (!path) return `<span class="thumb">${icon(input)}</span>`;
  return input === "PIA26811" ? `<video class="thumb" muted playsinline preload="auto" src="${path}#t=0.25"></video>`
    : `<img class="thumb ${input}" src="${path}" alt="">`;
}

function heading(title, description) {
  const modeLink = (mode, text) => `<a aria-current="${view.mode === mode}" href="${linkTo({mode, seed: null, score: 0, source: "compare"})}">${text}</a>`;
  return `<div class="heading"><div><h1>${title}</h1><p>${description}</p></div>
    <div class="modes" aria-label="Generation mode">${joinHTML(modes, mode => modeLink(mode, modeTitles[mode]))}</div></div>`;
}

function renderSummary(pair) {
  const rows = getComparisons(pair);
  const hits = rows.filter(row => row.same_ids).length;
  const scored = rows.filter(row => row.positions);
  const exact = sum(scored.map(row => row.exact_logprobs));
  const total = sum(scored.map(row => row.positions));
  const caption = scored.length ? `${count(exact)} of ${count(total)} exact ${view.seed !== null ? "reply " : ""}log-probabilities`
    : view.seed === null ? "No comparable scores" : "Independent samples only · no score replay";
  return `<div class="summary ${pair}">
    <div><strong>nanosgl vs ${labels[pair]}</strong><b>${ratio(hits, rows.length)}</b></div>
    <div class="segments">${joinHTML(rows, row => {
      const label = [titles[row.example_name], row.seed, row.same_ids ? "Identical reply" : "Different reply"].filter(v => v !== null).join(" · ");
      return `<a href="${linkTo({page: "inputs", pair, input: row.example_name, seed: row.seed})}"
        aria-label="${label}" title="${label}" class="${row.same_ids ? "match" : "different"}"></a>`;
    })}</div><p>${caption}${scored.length && scored.length < rows.length ? ` · ${scored.length}/${rows.length} replies scored` : ""}</p></div>`;
}

// Averages can hide a single surprising prediction. Plot the maximum error in each bin.
function renderErrorChart() {
  const scored = getComparisons().filter(row => row.positions);
  const [left, right] = pairs[view.pair];
  if (!scored.length) {
    return '<div class="chart"><h2>Score coverage</h2><p>No comparable history and target. Inspect the independent replies below.</p></div>';
  }
  const row = scored.reduce((largest, current) => current.max > largest.max ? current : largest);
  const input = row.example_name;
  if (row.max === 0) {
    const longest = Math.max(...scored.map(row => row.positions));
    return `<div class="chart">
      <div class="section-title"><h2>Exact log-probabilities</h2><span>${labels[left]} vs ${labels[right]}</span></div>
      <div class="legend"><span class="engine transformers">Prefill</span><span class="engine nanosgl">Cached decode</span></div>
      <div class="coverage">${joinHTML(scored, result => `<a href="${linkTo({page:"tokens", input:result.example_name, source:"compare", score:0})}">
        ${titles[result.example_name]}<span><i style="width:${100*result.prefill/longest}%"></i><b style="width:${100*result.decode/longest}%"></b></span>
        <strong>${count(result.positions)}</strong></a>`)}</div></div>`;
  }
  const [reference, candidate] = comparedScores(row, input);
  const errors = reference.logprobs.slice(0, row.positions)
    .map((score, index) => Math.abs(score - candidate.logprobs[index]));
  const peak = errors.indexOf(row.max);
  const chartLink = linkTo({page: "tokens", input, source:"compare", score:peak});
  const width = Math.min(680, Math.max(205, Math.round(window.innerWidth * .92) - 130)), height = 146;
  const tickCount = Math.min(errors.length, width < 470 ? 3 : 6);
  const ticks = Array.from({length:tickCount}, (_, i) => Math.round(i * (errors.length-1) / Math.max(1, tickCount-1)));
  const x = index => 60 + index / Math.max(1, errors.length - 1) * width;
  const y = value => 14 + height * (1 - value / row.max);
  const bins = Array.from({length: width}, (_, bin) => {
    const first = Math.floor(bin * errors.length / width);
    const end = Math.floor((bin + 1) * errors.length / width);
    let largest = first;
    for (let i = first + 1; i < end; ++i) if (errors[i] > errors[largest]) largest = i;
    return largest;
  });
  const path = bins.map((index, bin) => `M${bin+60} 160V${y(errors[index]).toFixed(2)}`).join("");
  const peakLabel = formatScore(row.max) + " nats";
  const alignLeft = peak < errors.length / 2;
  return `<div class="chart">
    <div class="section-title"><h2>Absolute log-probability error</h2><span>${titles[input]} · nats</span></div>
    <div class="legend">${engineLabel(left)} vs ${engineLabel(right)}</div>
    <div class="plot-area" data-input="${input}">
    <svg class="chart-svg" viewBox="0 0 ${width+90} 195" role="img" aria-label="${titles[input]}. Largest error ${peakLabel} at score ${peak}.">
      ${joinHTML([0, 1, 2, 3, 4], tick => {
        const value = tick * row.max / 4;
        return `<path d="M60 ${y(value)}h${width}" class="gridline"/><text x="50" y="${y(value)+4}" text-anchor="end">${Number(value.toPrecision(3))}</text>`;
      })}
      ${joinHTML(ticks, index => `<text text-anchor="middle" x="${x(index)}" y="184">${count(index)}</text>`)}
      <path d="${path}" class="plot ${right}"/>
      <circle cx="${x(peak)}" cy="14" r="4.5" fill="var(--orange)"/>
      <text x="${x(peak)+(alignLeft ? 10 : -10)}" y="10" text-anchor="${alignLeft ? "start" : "end"}" class="peak-label">${peakLabel}</text>
      ${joinHTML(bins, (index, bin) => `<rect x="${bin+60}" y="10" width="1" height="151" data-index="${index}" data-error="${errors[index]}" fill="transparent"/>`)}
    </svg><output id="tooltip" hidden></output></div>
    <div class="chart-footer"><span>Score index · peak per bin</span>
    <a href="${chartLink}" id="peak">Inspect peak at ${count(peak)} ${icon("next")}</a></div></div>`;
}

function renderReasoningChart() {
  const means = inputs.map(input => libraries.map(library => {
    const lengths = seeds.map(seed => reasoningCount(getRun(library, input, seed))).filter(length => length >= 0);
    return lengths.length ? sum(lengths) / lengths.length : null;
  }));
  const maximum = Math.max(1, ...means.flat());
  return `<div class="chart"><div class="section-title"><h2>Mean reasoning tokens</h2><span>${seeds.length} seeds per input</span></div>
    <div class="legend">${joinHTML(libraries, engineLabel)}</div>
    <div class="bars">${joinHTML(inputs, (input, index) =>
      `<a href="${linkTo({input, page: "inputs"})}"><span>${titles[input]}</span>
      ${joinHTML(libraries, (library, column) => {
        const mean = means[index][column];
        if (mean === null) return '<span class="muted">Incomplete</span>';
        return `<span class="bar ${library}" title="${labels[library]}"><i style="width:${100*mean/maximum}%"></i>${mean.toFixed(1)}</span>`;
      })}</a>`)}</div></div>`;
}

// Pool per-position KL across seeds. Each target has equal weight, even when replies vary in length.
function renderScoreCells(rows) {
  const scored = rows.filter(row => row.positions);
  const positions = sum(scored.map(row => row.positions));
  if (!positions) {
    const reason = rows[0].seed !== null && view.pair !== "transformers" ? "No replay" : "Unverified";
    return `<td class="muted" data-label="Score comparison">${reason}</td><td>—</td><td>—</td><td>—</td>`;
  }
  const first = scored[0];
  const link = linkTo({page:"tokens", input:first.example_name, seed:first.seed, source:"compare", score:0});
  const klField = getComparisons().some(row => row.full_kl_mean != null) ? "full_kl_mean" : "kl_mean";
  const mean = scored.every(row => row[klField] != null)
    ? formatScore(sum(scored.map(row => row[klField] * row.positions)) / positions) : "—";
  return `<td data-label="Exact log-probs"><a href="${link}">${ratio(sum(scored.map(row => row.exact_logprobs)), positions)}</a></td>
    <td data-label="Exact top 5">${ratio(sum(scored.map(row => row.top5_exact)), positions)}</td>
    <td data-label="Max |Δ| (nats)">${formatScore(Math.max(...scored.map(row => row.max)))}</td>
    <td data-label="${klField === "full_kl_mean" ? "Mean full KL" : "Mean KL bound"}">${mean}</td>`;
}

function renderOverview() {
  const sampled = view.seed !== null;
  const rows = getComparisons();
  const [left, right] = pairs[view.pair];
  const fixed = rows.filter(row => row.expected !== null);
  const allCorrect = fixed.length > 0 && fixed.every(row => [left, right].every(library =>
    getRun(library, row.example_name, row.seed).answer === row.expected));
  const accuracy = !fixed.length ? "Open-ended question." : allCorrect
    ? `Both libraries answered ${fixed.length}/${fixed.length} fixed questions correctly.`
    : [left, right].map(library => {
      const correct = fixed.filter(row => getRun(library, row.example_name, row.seed).answer === row.expected);
      return `${labels[library]} answered ${correct.length}/${fixed.length} correctly.`;
    }).join(" ");
  const identical = rows.filter(row => row.same_ids).length;
  const scored = rows.filter(row => row.positions).length;
  const coverage = sampled ? (view.pair === "transformers"
    ? "Scores use Transformers reply tokens. nanosgl replays them separately when its independent reply differs."
    : "SGLang generated independent samples. Scores use identical histories.")
    : "Scores cover identical histories and targets. The first reply token is a prefill prediction.";
  const setup = evidence.local ? "Local run" : "RTX PRO 6000 Blackwell";
  const effort = getRun("transformers").request.thinking_config.reasoning_effort;
  const fullKL = rows.some(row => row.full_kl_mean != null);
  const sglangRows = getComparisons("sglang");
  const precision = inkling && sglangRows.length ? "BF16 and native mixed precision" : "BF16";
  return heading(escapeHTML(modelName) + " parity", `${precision} &nbsp; · &nbsp; ${setup} <span class="metadata">${escapeHTML(effort)} reasoning &nbsp; · &nbsp; Single request</span>`) +
    `<section class="panel hero"><div class="summaries"><h2>Identical replies</h2>
     <p>Every generated token, including reasoning</p>
     ${renderSummary("transformers")}${sglangRows.length ? renderSummary("sglang") :
       '<div class="summary"><strong>nanosgl vs SGLang</strong><p>No SGLang results in this run.</p></div>'}</div>
     ${sampled ? renderReasoningChart() : renderErrorChart()}</section>
     <div class="section-title"><h2>Results by input</h2>${pairSelector()}</div>
     <p class="finding">${icon(allCorrect ? "check" : "split")} <span><strong>${accuracy}</strong> ${sampled ?
       "Each library sampled independently." : rows.length > fixed.length ? "The KV cache explanation is open ended." : ""}</span></p>
     <div class="panel scroll"><table class="overview"><thead><tr>
       <th>Input</th><th>Expected answer</th><th>Identical replies</th><th>Exact log-probs</th>
       <th>Exact top 5</th><th>Max |Δ| (nats)</th><th>${fullKL ? "Mean full KL" : "Mean KL bound"}</th><th aria-label="Inspect"></th>
     </tr></thead><tbody>${joinHTML(inputs, input => {
       const group = rows.filter(row => row.example_name === input);
       const matches = group.filter(row => row.same_ids).length;
       const expected = group[0].expected;
       const matchesLabel = sampled ? ratio(matches, group.length) : matches ? "Yes" : "No";
       const link = linkTo({page: "inputs", input});
       return `<tr data-link="${link}"><th><a href="${link}">${thumbnail(input)}${titles[input]}</a></th>
         <td data-label="Expected answer">${expected === null ? '<span class="muted">Open ended</span>' : escapeHTML(expected)}</td>
         <td data-label="Identical replies"><span class="status ${matches === group.length ? "yes" : "no"}">${icon(matches === group.length ? "check" : "split")}${matchesLabel}</span></td>
         ${renderScoreCells(group)}<td>${icon("arrow")}</td></tr>`;
     })}</tbody><tfoot><tr><th>All inputs</th><td></td><td data-label="Identical replies">${ratio(identical, rows.length)}</td>
     ${renderScoreCells(rows)}<td></td></tr></tfoot></table></div>
     <p class="caption">${scored} of ${rows.length} replies have comparable scores. ${coverage}
       ${right === "sglang" && rows.some(row => row.replayed) ? "SGLang replays score the supplied sequence as a prefill request." : ""}
       ${scored ? `KL(${labels[left]} ‖ ${labels[right]}) is ${fullKL ? "computed over the full vocabulary" : "a lower bound based on the top five"} in nats.` : ""}
       ${inkling && inputs.includes("PIA26811") ? "Phobos uses eight frames sampled from the clip." : ""}</p>
     <details class="panel"><summary>All metrics · ${labels[left]} vs ${labels[right]}</summary>
       ${renderMetrics(rows)}</details>`;
}

function renderMetrics(rows) {
  const fields = {
    same_ids: "Same generated IDs", same_answer: "Same answer", same_length: "Same length", same_stop: "Same stop",
    prompt_layout_match: "Same prompt layout", clipped_prompt_tokens: "Hidden prompt IDs",
    complete: "Complete replies", reference_replayed: "Left replayed", replayed: "Right replayed", prompt_ids_match: "Same reported prompt IDs", prompt_tokens: "Prompt tokens", positions: "Targets", prefill: "Prefill", decode: "Decode",
    exact_logprobs: "Exact log-probs", mean: "Mean |Δ|", median: "Median |Δ|", max: "Max |Δ|",
    prefill_max: "Max prefill |Δ|", decode_max: "Max decode |Δ|", first_logprob_mismatch: "First score difference",
    top1: "Same top 1", same_top: "Top 1 fraction", top5_exact: "Exact top 5", top5_shared: "Shared top 5 IDs",
    top5_mean: "Mean top 5 |Δ|", top5_max: "Max top 5 |Δ|", flip_max: "Max flip margin",
    full_kl_mean: "Mean full KL", full_kl_max: "Max full KL",
    raw_logits: "Logits", exact_logits: "Exact logits", logit_max: "Max logit |Δ|",
    kl_mean: "Mean KL lower bound", kl_max: "Max KL lower bound", shared_generated_prefix: "Shared reply prefix"
  };
  const metrics = Object.keys(fields).filter(key => rows.some(row => key in row));
  const format = value => {
    if (value == null) return "—";
    if (typeof value === "boolean") return value ? "Yes" : "No";
    return Number.isInteger(value) ? count(value) : formatScore(value);
  };
  return `<p>Log-probability errors and KL are in nats. A dash means unavailable. Export JSON for full precision.</p>
    <div class="scroll metric-grid"><table class="metrics"><thead><tr><th>Metric</th>
    ${joinHTML(rows, row => `<th scope="col"><a href="${linkTo({page:"inputs", input:row.example_name, seed:row.seed})}">${titles[row.example_name]}${row.seed === null ? "" : "<br>Seed " + row.seed}</a></th>`)}</tr></thead>
    <tbody>${joinHTML(metrics, field => `<tr><th scope="row">${fields[field]}</th>
      ${joinHTML(rows, row => `<td>${format(row[field])}</td>`)}</tr>`)}</tbody></table></div>`;
}

function renderControls() {
  return `<div class="controls">${select("input", Object.fromEntries(inputs.map(name => [name, titles[name]])), "Input")}
    ${view.seed !== null ? select("seed", Object.fromEntries(seeds.map(seed => [seed, "Seed " + seed])), "Seed") : ""}
    ${pairSelector()}</div>`;
}

function renderPrompt(request) {
  const {input} = view;
  const path = mediaPath(input);
  const user = request.messages.at(-1).content.at(-1).text;
  const system = request.messages.find(message => message.role === "system");
  const template = getRun("transformers").prompt_ids.map(id => evidence.tokens[id]).join("");
  const prompt = input === "financial-report" ?
    `<p>${escapeHTML(user.split("\n\n").at(-1))}</p><details><summary>Read complete financial report and question</summary><pre>${escapeHTML(user)}</pre></details>`
    : `<p>${escapeHTML(user)}</p>`;
  return `<section class="panel prompt">${path ? `<figure>${input === "PIA26811"
      ? `<video src="${path}" controls playsinline preload="auto" aria-label="Phobos transit"></video>`
      : `<button class="preview" aria-label="Enlarge photo"><img src="${path}" alt="${titles[input]}"></button>`}
      <figcaption>${credits[input]}</figcaption></figure>` : ""}
    <div>${system ? `<h3>System</h3><p>${escapeHTML(system.content)}</p>` : ""}
    <h3>User</h3>${prompt}
    ${request.video_frame_indices ? `<p><strong>${request.video_frame_indices.length} still images</strong> · Frames ${request.video_frame_indices.join(", ")} in chronological order. The player shows the original clip.</p>` : ""}<p class="muted">Expected answer &nbsp; <strong>${escapeHTML(getComparison().expected ?? "Open ended")}</strong></p>
    <details><summary>Full Transformers prompt after preprocessing</summary><pre>${escapeHTML(template)}</pre></details>
    ${request.video_frame_indices ? `<div class="frames">${joinHTML(request.video_frame_indices, index =>
      `<button class="preview" aria-label="Enlarge frame ${index}"><img src="${evidence.frames[index]}" alt="Frame ${index}">${index}</button>`)}</div>` : ""}
    <details><summary>Original request JSON</summary>${renderJSON(request)}</details></div></section>`;
}

function renderReply(library) {
  const trace = getRun(library);
  const generated = trace.generated_ids.map(id => evidence.tokens[id]).join("");
  const reasoning = reasoningCount(trace);
  return `<article><h2>${engineLabel(library)}</h2><p class="answer">${escapeHTML(trace.answer || "No final answer")}</p>
    <dl>${joinHTML(Object.entries({"Prompt tokens": count(trace.prompt_ids.length), "Generated tokens": count(trace.generated_ids.length),
      "Reasoning tokens": reasoning < 0 ? "Incomplete" : count(reasoning), "Stop reason": trace.stop_reason.toUpperCase()}),
      ([key, value]) => `<div><dt>${key}</dt><dd>${escapeHTML(value)}</dd></div>`)}</dl>
    <details><summary>Full generated text</summary><pre>${escapeHTML(generated)}</pre></details>
    <div class="row"><a href="${linkTo({page:"tokens", source:library, score:trace.logprobs.length-trace.generated_ids.length})}">Token scores ${icon("next")}</a>
    <button class="text" data-trace="${library}">Save JSON</button></div></article>`;
}

function renderReplyLengths(traces, prefix) {
  const longest = Math.max(...traces.map(trace => trace.generated_ids.length));
  return `<div class="lengths">${joinHTML(traces, (trace, column) => {
    const library = pairs[view.pair][column];
    const length = trace.generated_ids.length;
    const score = trace.logprobs.length - length + Math.min(length - 1, prefix);
    return `<a class="${library}" href="${linkTo({page:"tokens", source:library, score})}">
      ${engineLabel(library)}
      <span class="length-track"><i style="width:${100*prefix/longest}%"></i><b style="width:${100*(length-prefix)/longest}%"></b></span>
      <span>${count(length)}</span></a>`;
  })}<p>Generated tokens · ${count(prefix)} shared at the start. Color shows each remaining continuation.</p></div>`;
}

function renderInputs() {
  const [left, right] = pairs[view.pair];
  const traces = [getRun(left), getRun(right)];
  const row = getComparison();
  const shortest = Math.min(...traces.map(trace => trace.generated_ids.length));
  let prefix = 0;
  while (prefix < shortest && traces[0].generated_ids[prefix] === traces[1].generated_ids[prefix]) prefix++;
  const difference = row.same_ids ? `All ${count(prefix)} generated tokens match.` :
    `The first difference is at generated index ${count(prefix)} (zero-based).`;
  const explanation = row.positions ? `${count(row.exact_logprobs)} of ${count(row.positions)} target log-probabilities are identical.`
    : scoreCoverage(row);
  return heading("Inputs & replies", "Inspect the original chat and each library’s independent generation.") +
    renderControls() + renderPrompt(traces[0].request) +
    `<div class="section-title"><h2>Independent replies</h2><button class="text" id="expand">Show all generated text</button></div>
    <section class="panel replies">${joinHTML(libraries, renderReply)}</section>
    <div class="section-title"><h2>${labels[left]} vs ${labels[right]}</h2><a href="${linkTo({page:"tokens", source:"compare", score:0})}">Explore tokens ${icon("next")}</a></div>
    <section class="panel detail"><strong>${difference}</strong> ${explanation}
    ${row.positions && (row.replayed || row.reference_replayed) ? `<p>${scoreCoverage(row)}</p>` : ""}
    ${row.free_prefix ? `<p><a href="${linkTo({page:"tokens", source:"prefix", score:0})}">Inspect the shared prefix ${icon("next")}</a> ${count(row.free_prefix.exact_logprobs)} of ${count(row.free_prefix.positions)} target log-probabilities match before any replay.</p>` : ""}
    ${row.same_ids ? "" : renderReplyLengths(traces, prefix) + joinHTML(traces, (trace, index) => `<p>${engineLabel(pairs[view.pair][index])}</p>
      <div class="context">${renderContext(trace.generated_ids, prefix)}</div>`)}
    <details><summary>Comparison JSON</summary>${renderJSON(row)}</details></section>
    ${view.seed === null ? "" : renderSeedTable()}`;
}

function renderSeedTable() {
  return `<div class="section-title"><h2>Reasoning tokens by seed</h2></div>
    <div class="panel scroll"><table><thead><tr><th>Library</th>${joinHTML(seeds, seed => `<th><a href="${linkTo({seed})}">${seed}</a></th>`)}
      <th>Mean</th><th>Range</th></tr></thead><tbody>
      ${joinHTML(libraries, library => {
        const lengths = seeds.map(seed => reasoningCount(getRun(library, view.input, seed)));
        const complete = lengths.filter(length => length >= 0);
        return `<tr><th>${engineLabel(library)}</th>${joinHTML(lengths, (length, index) =>
          `<td class="${view.seed === seeds[index] ? "selected" : ""}">${length < 0 ? "—" : count(length)}</td>`)}
          <td>${complete.length ? (sum(complete)/complete.length).toFixed(1) : "—"}</td>
          <td>${complete.length ? Math.min(...complete) + "–" + Math.max(...complete) : "—"}</td></tr>`;
      })}</tbody></table></div><p class="caption">Generated reasoning excludes the control tokens. Incomplete blocks are omitted from the mean. Select a seed to read its replies.</p>`;
}

function scoreCoverage(row) {
  if (row.error || row.unavailable) return escapeHTML(row.error || row.unavailable) + ". Inspect each library separately.";
  if (row.seed !== null && !row.positions)
    return "No SGLang replay. Different sampled histories cannot be scored against one another. Choose a single library to inspect its scores.";
  if (!row.positions && !mediaPath(row.example_name)) return "Prompt IDs differ. Inspect each library separately.";
  if (!row.positions)
    return "Visual scores are unverified. SGLang hides visual placeholders and does not expose processed pixels. Inspect each library separately.";
  if (row.replayed && view.pair !== "transformers")
    return "SGLang scored the Transformers history as a prefill request. Cached decoding is measured separately in the independent replies.";
  if (row.replayed)
    return "nanosgl scored the generated Transformers tokens on a separate replay. Choose a single library to inspect its independent reply.";
  if (row.reference_replayed)
    return "nanosgl replayed the Transformers reply to match the history scored by SGLang.";
  if (row.shared_generated_prefix !== undefined && !row.same_ids)
    return `Comparison stops after ${row.shared_generated_prefix} matching generated tokens. Select a single library to continue.`;
  return "The first generated token is a prefill target. Cached decode starts at the second generated token.";
}

function renderContext(ids, position, clipped = new Set()) {
  const first = Math.max(0, position - 16);
  const last = Math.min(ids.length, position + 10);
  const words = joinHTML(ids.slice(first, last), (id, offset) => {
    const index = first + offset;
    const token = clipped.has(index) ? "[visual]" : escapeHTML(evidence.tokens[id]);
    return index === position ? `<mark>${token}</mark>` : token;
  });
  return (first ? "…" : "") + words + (position === ids.length ? "<mark>End</mark>" : "") + (last < ids.length ? "…" : "");
}

function tokenText(id) {
  return escapeHTML(evidence.tokens[id].replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥"));
}

function renderTokens() {
  const comparison = getComparison();
  const replay = comparison.replayed || comparison.reference_replayed;
  const sources = {compare: replay ? "Compare replay scores" : "Compare scores"};
  if (comparison.free_prefix) sources.prefix = "Compare shared prefix";
  for (const library of libraries) sources[library] = labels[library] + " only";
  const single = libraries.includes(view.source);
  const notice = single ? "Independent generation. All available scores are shown for this library alone."
    : view.source === "prefix" ? "Independent generations. Scores stop before the first different token." : scoreCoverage(comparison);
  const scores = view.source === "prefix" ? comparison.free_prefix : comparison;
  return heading("Token explorer", "Target log-probabilities and ordered top-five predictions, in nats.") +
    `<div class="section-title token-controls">${renderControls()}${select("source", sources, "Score source")}</div>
    <p class="notice">${notice} <a href="${linkTo({page:"inputs"})}">Inspect replies ${icon("next")}</a></p>
    ${!single && !scores.positions ? `<div class="panel detail"><h2>Single-library scores</h2><div class="row">${joinHTML(libraries,
      library => `<a href="${linkTo({source:library})}">${engineLabel(library)} ${icon("next")}</a>`)}</div></div>` :
      `<div class="panel explorer">
        <div class="toolbar">
          <input type="search" id="search" placeholder="Find token text or ID" aria-label="Find token text or ID">
          <select aria-label="Filter scores" id="filter">
            <option value="all">All targets</option>
            <option value="prompt">Prompt only</option><option value="reply">Reply only</option>
            <option value="prefill">Prefill</option><option value="decode">${view.source === "compare" && view.pair !== "transformers" && comparison.replayed ? "Reference decode" : "Cached decode"}</option>
            ${single ? "" : '<option value="error">Log-prob differs</option><option value="flip">Top 1 differs</option><option value="top5">Top 5 differs</option>'}
            ${!single && scores.full_kl_max > 0 ? '<option value="kl">Full KL differs</option>' : ""}
          </select>
          <form id="jump"><input id="index" type="number" min="0" placeholder="Index" aria-label="Score index" required><button>Go</button></form>
          ${!single && scores.max > 0 ? '<button data-peak="error">Largest |Δ| in view</button>' : ""}
          ${!single && scores.full_kl_max > 0 ? '<button data-peak="kl">Largest KL in view</button>' : ""}
          <button id="generation">First reply token</button>
          <button id="answer">Final answer</button>
        </div>
        <div id="score-groups"></div>
        <div id="token-map"></div>
        <div class="explorer-body"><div id="targets"></div><div id="prediction"></div></div>
      </div><p class="caption">Indices start at zero. A middle dot marks a space and ↵ marks a newline. Library columns and top-five values show log p in nats. Select a target to see the saved precision.</p>`}`;
}

// Group by who supplied the token. Prefill also predicts the first reply token.
function renderScoreGroup(label, rows) {
  if (!rows.length) return "";
  const peak = rows.reduce((largest, row) => row.error > largest.error ? row : largest);
  const exact = rows.filter(row => row.error === 0).length;
  return `<div><strong>${label}</strong><span>${count(exact)} of ${count(rows.length)} exact log-probs</span>
    ${peak.error ? `<button class="text" data-score="${peak.index}">Max |Δ| ${formatScore(peak.error)} at ${count(peak.index)} ${icon("next")}</button>` : ""}
    </div>`;
}

// The score at index zero predicts prompt[1] for full traces, generated[0] for reply-only traces.
function bindExplorer() {
  const single = libraries.includes(view.source);
  const comparison = view.source === "prefix" ? getComparison().free_prefix : getComparison();
  const engines = single ? [view.source] : pairs[view.pair];
  const trace = getRun(engines[0]);
  const results = single ? [trace] : comparedScores(comparison);
  const [reference, candidate] = results;
  const length = single ? trace.logprobs.length : comparison.positions;
  const clipped = new Set(trace.coverage?.clipped_visual_prompt_positions);
  const firstReply = reference.logprobs.length - reference.generated_ids.length;
  const offset = trace.prompt_ids.length - firstReply;
  const ids = trace.prompt_ids.concat(reference.generated_ids);
  if (single && trace.coverage?.visual_target_id) {
    for (const index of clipped) ids[index] = trace.coverage.visual_target_id;
    clipped.clear();
  }
  const sglangPrefill = !single && comparison.replayed && view.pair !== "transformers";
  const rows = Array.from({length}, (_, index) => {
    const id = ids[index + offset];
    const hidden = clipped.has(index + offset);
    const scores = results.map(result => result.logprobs[index]);
    const predictions = results.map(result => result.top5[index]);
    const error = single || hidden ? null : Math.abs(scores[0] - scores[1]);
    const flip = !single && !hidden && predictions[0][0][0] !== predictions[1][0][0];
    const top5 = !single && !hidden && predictions[0].some((column, field) =>
      column.some((value, rank) => value !== predictions[1][field][rank]));
    return {index, id, hidden, scores, predictions, error, flip, top5, kl:candidate?.full_kl?.[index]};
  });
  // A fixed scale across the whole trace makes distant token windows comparable.
  const showError = !single && comparison.max > 0;
  const magnitude = row => showError ? row.error : -row.scores[0];
  const maximum = Math.max(0, ...rows.filter(row => !row.hidden).map(magnitude));
  function renderTokenMap(index) {
    const start = Math.max(0, Math.floor(index / 36) * 36);
    const targets = rows.slice(start, start + 36);
    const measure = showError ? "Absolute log-probability error" : "Target surprisal (−log p)";
    $("#token-map").innerHTML = `<div class="section-title"><strong>${measure}</strong>
      <span>0 <i class="scale"></i> ${maximum.toFixed(2)} nats</span></div>
      <div class="token-line">${joinHTML(targets, row => {
        const value = row.hidden ? 0 : magnitude(row);
        const title = "Score " + count(row.index) + " · " + (row.hidden ? "Visual placeholder" : formatScore(value) + " nats");
        const strength = maximum ? value / maximum : 0;
        return `<button data-score="${row.index}" title="${title}" aria-label="${title}"
           aria-pressed="${row.index === index}" style="--intensity:${strength}">${row.hidden ? "◫" : tokenText(row.id)}</button>`;
      })}</div><div class="map-caption"><span>Scores ${count(start)}–${count(start+targets.length-1)} · Select a token to inspect it</span>
      <output id="hover-score"></output></div>`;
  }
  const search = $("#search"), filter = $("#filter");
  filter.querySelector('[value="prompt"]').disabled = !firstReply;
  filter.querySelector('[value="reply"]').disabled = firstReply >= length;
  if (!single && firstReply) {
    $("#score-groups").innerHTML = renderScoreGroup("Prompt", rows.slice(0, firstReply)) +
      renderScoreGroup("Reply", rows.slice(firstReply));
  }
  const perPage = 12;
  let filtered = rows;
  let selected = Math.min(view.score, length-1);
  $("#index").max = length - 1;
  function show(position) {
    for (const button of document.querySelectorAll("[data-peak]")) button.disabled = !filtered.length;
    if (!filtered.length) {
      $("#targets").innerHTML = '<p class="detail">No matching targets. Change your filter or search.</p>';
      $("#prediction").replaceChildren();
      $("#token-map").replaceChildren();
      return;
    }
    selected = position;
    const row = filtered[position];
    const {index, id, hidden, scores, predictions, error} = row;
    view.score = index;
    renderTokenMap(index);
    history.replaceState(null, "", linkTo({score:index}));
    const start = Math.floor(position / perPage) * perPage;
    const end = Math.min(start + perPage, filtered.length);
    $("#targets").innerHTML = `<div class="scroll"><table><thead><tr>
      <th>Score</th><th>Target</th><th>Token ID</th>${joinHTML(engines, library => `<th>${engineLabel(library)}<br>log p</th>`)}
      ${single ? "" : "<th>|Δ|</th>"}</tr></thead><tbody>
      ${joinHTML(filtered.slice(start, end), (target, relative) => `<tr class="${target.index === index ? "selected" : ""}" data-position="${start+relative}">
        <td><button class="text" aria-label="Inspect score ${target.index}">${count(target.index)}</button></td>
        <td><code>${target.hidden ? "[visual]" : tokenText(target.id)}</code></td>
        <td>${target.hidden ? "—" : target.id}</td>
        ${joinHTML(target.scores, value => `<td>${target.hidden || value == null ? "—" : formatScore(value)}</td>`)}
        ${single ? "" : `<td class="${target.error ? "emphasis" : ""}">${target.hidden ? "—" : formatScore(target.error)}</td>`}</tr>`)}
      </tbody></table></div>
      <div class="pager"><span>${count(start+1)}–${count(end)} of ${count(filtered.length)}</span>
      <button data-position="${start-perPage}" ${start === 0 ? "disabled" : ""}>Previous</button>
      <button data-position="${end}" ${end >= filtered.length ? "disabled" : ""}>Next</button></div>`;
    const phase = index <= firstReply ? "Prefill" : sglangPrefill ? "Decode vs prefill" : "Cached decode";
    const activeToken = $(".token-line [aria-pressed=true]");
    const line = $(".token-line");
    if (activeToken.offsetTop + activeToken.offsetHeight > line.clientHeight) line.scrollTop = activeToken.offsetTop;
    const target = index < firstReply ? `prompt[${index+offset}]` : `reply[${index-firstReply}]`;
    $("#prediction").innerHTML = `<div class="section-title"><h3 aria-live="polite">Score ${count(index)}</h3><span>${phase} · ${target}</span></div>
      ${index < firstReply ? `<p class="target-note">The prompt supplied this token. Each score measures its likelihood given only the preceding tokens.</p>` : ""}
      <div class="context">${renderContext(ids, index+offset, clipped)}</div>
      ${hidden ? '<p>SGLang replaced the visual placeholder with ID 0. Its target score is unavailable.</p>' :
        scores[0] == null || !predictions[0] ? '<p>The engine did not report a complete prediction at this position.</p>' :
        `<div class="row"><code class="target">${tokenText(id)}</code><span>Token ID ${id}</span></div>
         <dl>${joinHTML(engines, (library, column) => `<div><dt>${engineLabel(library)} log p</dt><dd>${scores[column]}</dd></div>`)}
         ${single ? "" : `<div><dt>Absolute error</dt><dd>${error}</dd></div>`}
         ${candidate?.full_kl ? `<div><dt>Full KL · nats</dt><dd>${candidate.full_kl[index]}</dd></div>` : ""}</dl>
         <div class="section-title"><h3>Top five predictions</h3><span>Bar length shows probability</span></div>
         <div class="rankings">${joinHTML(engines, (library, column) => {
           const [candidates, values] = predictions[column];
           return `<div>${engineLabel(library)}${joinHTML(candidates, (token, rank) =>
             `<div class="candidate ${library} ${token === id ? "actual" : ""}" style="--probability:${100*Math.exp(values[rank])}%" title="ID ${token} · ${(100*Math.exp(values[rank])).toPrecision(4)}%"><code>${tokenText(token)}</code><span>${formatScore(values[rank])}</span></div>`)}</div>`;
         })}</div>
         <details><summary>Full precision and top-five IDs</summary>${renderJSON(Object.fromEntries(engines.map((library, column) =>
           [library, {target_id:id, logprob:scores[column], top_ids:predictions[column][0], logprobs:predictions[column][1]}])))}</details>`}
      <div class="pager"><button data-position="${position-1}" ${position === 0 ? "disabled" : ""}>← Previous token</button>
      <button data-position="${position+1}" ${position+1 >= filtered.length ? "disabled" : ""}>Next token →</button></div>`;
  }
  function applyFilter() {
    const term = search.value.toLowerCase();
    filtered = rows.filter(row => {
      const text = row.hidden ? "[visual]" : evidence.tokens[row.id].toLowerCase();
      if (!text.includes(term) && (row.hidden || String(row.id) !== term)) return false;
      if (filter.value === "prompt") return row.index < firstReply;
      if (filter.value === "reply") return row.index >= firstReply;
      if (filter.value === "prefill") return row.index <= firstReply;
      if (filter.value === "decode") return row.index > firstReply;
      return filter.value === "all" || row[filter.value];
    });
    show(0);
  }
  function jump(index) {
    search.value = "";
    filter.value = "all";
    filtered = rows;
    show(index);
  }
  search.oninput = filter.onchange = applyFilter;
  $("#jump").onsubmit = event => { event.preventDefault(); jump(Number($("#index").value)); };
  for (const button of document.querySelectorAll("[data-peak]")) button.onclick = () => {
    const metric = button.dataset.peak;
    const peak = filtered.reduce((largest, row) => row[metric] > largest[metric] ? row : largest);
    show(filtered.indexOf(peak));
  };
  $("#generation").disabled = firstReply >= length;
  $("#generation").onclick = () => jump(firstReply);
  const closingTag = inkling ? reference.generated_ids.indexOf(200004) : reasoningCount(reference); // <|content_text|> or </think>
  let answer = firstReply + closingTag + 1;
  while (answer < length && !evidence.tokens[ids[answer+offset]].trim()) answer++;
  $("#answer").disabled = closingTag < 0 || answer >= length;
  $("#answer").onclick = () => jump(answer);
  $("#token-map").onpointerover = event => {
    if ($("#hover-score")) $("#hover-score").textContent = event.target.title || "";
  };
  $("#token-map").onpointerleave = () => {
    if ($("#hover-score")) $("#hover-score").textContent = "";
  };
  $(".explorer").onclick = event => {
    if (event.target.hasAttribute("data-score")) jump(Number(event.target.dataset.score));
    const control = event.target.closest("[data-position]");
    if (control) show(Number(control.dataset.position));
  };
  document.onkeydown = event => {
    if (event.target.matches("input,select") || $("dialog[open]") || event.altKey || event.metaKey) return;
    if (event.key === "ArrowLeft" && selected > 0) show(selected-1);
    if (event.key === "ArrowRight" && selected+1 < filtered.length) show(selected+1);
  };
  show(selected);
}

function renderMethod() {
  const request = getRun("transformers").request;
  const traces = Object.values(evidence.runs);
  const sampled = traces.find(trace => trace.request.seed !== null)?.request;
  const sampleSeeds = [...new Set((evidence.comparisons.sampling ?? []).map(row => row.seed))];
  const sglang = Object.entries(evidence.runs).find(([name]) => name.includes("/sglang-"))?.[1];
  const modelFlag = inkling ? " --model inkling-2-mini" : "";
  const commands = {};
  for (const mode of modes) {
    const rows = evidence.comparisons[mode];
    const inputFlag = new Set(rows.map(row => row.example_name)).size === 1 ? " example " + rows[0].example_name : "";
    const sampleFlags = mode === "greedy" ? "" : " --temperature 1 --seeds " + sampleSeeds.join(" ");
    const budget = getRun("transformers", rows[0].example_name, rows[0].seed).request.max_new_tokens;
    const command = "python tests/parity.py" + inputFlag + modelFlag + " --max-new-tokens " + budget + sampleFlags;
    commands[modeTitles[mode] + " · Transformers and nanosgl"] = (inkling ? "PYTORCH_ALLOC_CONF=expandable_segments:True " : "") + command;
    if (getComparisons("sglang", mode).length)
      commands[modeTitles[mode] + " · SGLang with saved references"] = (inkling ? 'PYTHONPATH="$PWD/.parity/inkling-sglang/site:$PWD/python:$PWD" ' : "") + command + " --libraries sglang --reuse transformers nanosgl";
  }
  const examples = new Set(traces.map(trace => trace.request.example_name));
  const outputDirectory = inkling ? ".parity/inkling" : ".parity/qwen38";
  const outputFlag = examples.size === 1 ? ` --output-dir ${outputDirectory}/${request.example_name}` : "";
  commands["Rebuild the standalone HTML from saved comparisons"] = "python tests/build_parity_report.py" + modelFlag + outputFlag;
  return `<div class="heading"><div><h1>Method & data</h1>
    <p>${count(traces.length)} independent generations · ${traces.filter(trace => trace.replay).length} additional replays · Single GPU</p></div></div>
    <section class="method panel"><aside>
    <h2>Run configuration</h2><dl>${joinHTML(Object.entries({
      Checkpoint: request.model, Revision: request.revision, Weights: inkling ? "NVFP4 and MXFP8 experts" : "BF16",
      ...evidence.local ? {} : {GPU: "RTX PRO 6000 Blackwell", PyTorch: "2.14.1 · CUDA 13.2"},
      Transformers: getRun("transformers").version, SGLang: sglang?.version ?? "No data",
      "Reasoning effort": request.thinking_config.reasoning_effort, "Max new tokens": count(request.max_new_tokens),
      "EOS termination": "Enabled", ...sampled ? {Seeds:sampleSeeds.join(", ")} : {}
    }), ([key, value]) => `<div><dt>${key}</dt><dd>${escapeHTML(value)}</dd></div>`)}</dl>
    ${sampled ? `<h3>Sampling parameters</h3>${renderJSON(sampled.sampling)}` : ""}
    <button id="raw">Export all traces</button></aside>
    <article>
    <h2>What the numbers mean</h2>
    <p>Each engine receives the same messages. Transformers uses AutoProcessor and AutoModelForMultimodalLM with automatic device placement. ${sglang ? "SGLang uses its stock Engine." : ""} These runs test one request at a time.</p>
    ${inkling ? `<p>Transformers and nanosgl both expand the compressed expert weights to BF16. ${sglang ? "SGLang runs the original NVFP4 and MXFP8 expert computations with quantized activations. The same checkpoint can give different scores across these paths." : ""}</p>` : ""}
    ${inkling ? "<p>Inkling accepts still images. All libraries receive the same eight frames in chronological order for Phobos. The video player shows the source clip. The request JSON lists the exact frame indices.</p>" : ""}
    <h3>Identical replies and correct answers</h3>
    <p>Identical replies require every generated ID to match, including reasoning and EOS. Accuracy compares the final answer with the expected text after trimming whitespace. Capitalization counts. The KV cache explanation has no unique wording. ${inkling ? "Reasoning counts only the tokens within Inkling’s thinking messages." : "Reasoning counts tokens before the closing &lt;/think&gt; marker."}</p>
    <h3>Which scores can be compared?</h3>
    <p>Every comparison needs the same history and target. A prompt of P tokens produces P prefill predictions, ending at the first reply token. A reply of R tokens adds R − 1 predictions. The runner computes log-softmax in FP32 before sampling filters for Transformers and nanosgl. ${sglang ? "SGLang supplies its native scores." : ""} All logarithms are natural, measured in nats.</p>
    ${sampled ? "<p>At temperature 1, each library draws independently. The same seed can yield different samples. A replay scores the supplied Transformers reply on its original history. It never replaces the independent answer. A small sample cannot establish distributional equivalence.</p>" : ""}
    ${inkling && sglang ? "<p>SGLang can report image placeholders as ID zero. The runner asks for the image token’s log-probability at those positions and verifies the prompt layout. This cannot certify identical image features. A SGLang replay scores the whole supplied sequence as a prefill request. Decode columns label the corresponding reference positions. Use “Compare shared prefix” to check original cached predictions before the first different reply token.</p>" : ""}
    <h3>Exact equality and uncertainty</h3>
    <p>Exact counts compare the saved values with no tolerance. Top one compares the first-ranked ID. Exact top five requires all five ordered IDs and scores. The flip margin measures how strongly two rankings favor different top choices.</p>
    <p>KL(P ‖ Q) measures how much the next-token distribution changes from the left library P to the right library Q. Full KL sums p × (log p − log q) over the vocabulary. With only top-five scores, we bound the mass of missing predictions. A zero lower bound cannot prove equality. The overview weights each target equally across seeds.</p>
    ${!inkling && !evidence.local ? `<h3>Findings from the published runs</h3>
    <p>In <a href="${linkTo({page:"tokens", mode:"greedy", input:"france", pair:"independent", source:"compare", score:18})}">France at score 18</a>, Qwen’s reasoning template supplied the word <code> validate</code>. Both engines preferred <code> but</code>. Changing the rest of the prompt left the prediction unchanged. The 0.624664-nat score difference is already visible in the logits. Separate experiments found that layer 0 normalization and projection rounding each change this score. All 33 generated tokens matched.</p>
    <p>In the published financial run all three engines answer 108000. The largest gap occurs inside the prompt. A direct Transformers forward pass reproduced all 9,951 prompt scores. SGLang reproduced its own prompt scores across five seeds. The operation that first diverges remains unknown.</p>
    <p>SGLang reports placeholder IDs as zero and does not return processed visual tensors. Its video prompt contains 35 temporal pairs. The other two libraries form 36. Cross-library visual scores involving SGLang remain unverified.</p>` : ""}
    <h2>Reproduce the report</h2><p>Run from the repository root in the project environment. Preserve input order when reproducing sampled runs.</p>
    ${inkling ? '<p>Follow the <a href="https://github.com/akjindal53244/nano-sglang/blob/feat/inkling-2-mini/tests/README.md#inkling-checkpoint-comparison">installation and checkpoint instructions</a> for each library first. Inkling requires a newer SGLang build than the Qwen suite.</p>' : ""}
    ${joinHTML(Object.entries(commands), ([name, command]) =>
      `<h3>${escapeHTML(name)}</h3><div class="command"><button aria-label="Copy command">${icon("copy")}</button><pre>${escapeHTML(command)}</pre></div>`)}
    <h3>Input sources</h3>
    <p>Federal Reserve · February 2025 Monetary Policy Report. Mallard photo · Jon Sullivan, public domain. Phobos transit · NASA/JPL-Caltech/ASU/MSSS/SSI, PIA26811. Candy · Hugging Face documentation images.</p>
    </article></section>`;
}

function download(name, data) {
  const link = document.createElement("a");
  const csv = name.endsWith(".csv");
  link.href = URL.createObjectURL(new Blob([csv ? data : JSON.stringify(data)], {type: csv ? "text/csv" : "application/json"}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

function showExport() {
  const dialog = $("#downloads");
  const rows = getComparisons();
  const title = pairs[view.pair].map(library => labels[library]).join(" vs ");
  dialog.innerHTML = `<div class="section-title"><h2>Export results</h2>
    <button aria-label="Close">${icon("close")}</button></div>
    <p>${title} · ${view.seed === null ? "Greedy" : "Temperature 1"} · ${rows.length} comparisons</p>
    <div class="row"><button id="json">Comparison JSON</button><button id="csv">Comparison CSV</button></div>
    <h3>Complete dataset</h3><p>All available comparisons, raw traces and token labels.</p>
    <div class="row"><button id="all">All data (JSON)</button><button id="print">Print this view</button></div>`;
  const basename = modelName.toLowerCase() + "-" + view.mode + "-" + pairs[view.pair].join("-vs-");
  $("#json").onclick = () => download(basename + ".json", rows);
  $("#csv").onclick = () => {
    const fields = [...new Set(rows.flatMap(Object.keys))];
    const lines = rows.map(row => fields.map(field => '"' + String(row[field] ?? "").replaceAll('"','""') + '"').join(","));
    download(basename + ".csv", [fields.join(","), ...lines].join("\r\n"));
  };
  $("#all").onclick = () => download(modelName.toLowerCase() + ".json", evidence);
  $("#print").onclick = () => { dialog.close(); window.print(); };
  dialog.querySelector("button").onclick = () => dialog.close();
  dialog.showModal();
}

function bindPage() {
  for (const control of document.querySelectorAll("[data-field]")) {
    control.onchange = () => {
      const changes = {[control.dataset.field]: control.value, score: 0};
      if (control.dataset.field === "pair") {
        changes.source = "compare";
        // Keep the same target when switching references within a shared greedy history.
        if (view.seed === null && view.source === "compare" && view.score < getComparison(view.input, null, control.value)?.positions) {
          changes.score = view.score;
        }
      }
      location.hash = linkTo(changes);
    };
  }
  for (const button of document.querySelectorAll("[data-trace]")) {
    button.onclick = () => download(`${view.input}-${button.dataset.trace}-${view.seed ?? "greedy"}.json`, getRun(button.dataset.trace));
  }
  for (const row of document.querySelectorAll("[data-link]")) {
    row.onclick = event => { if (!event.target.closest("a")) location.hash = row.dataset.link; };
  }
  if ($("#expand")) $("#expand").onclick = () => {
    const open = Boolean($(".replies details:not([open])"));
    document.querySelectorAll(".replies details").forEach(details => details.open = open);
    $("#expand").textContent = open ? "Collapse generated text" : "Show all generated text";
  };
  for (const button of document.querySelectorAll(".preview")) button.onclick = () => {
    const photo = $("#photo");
    photo.innerHTML = `<button aria-label="Close photo">${icon("close")}</button>`;
    photo.append(button.querySelector("img").cloneNode());
    photo.onclick = () => photo.close();
    photo.showModal();
  };
  if ($("#targets")) bindExplorer();
  if ($("#raw")) $("#raw").onclick = () => download(modelName.toLowerCase() + ".json", evidence);
  for (const button of document.querySelectorAll(".command button")) button.onclick = async () => {
    const command = button.nextElementSibling;
    try {
      await navigator.clipboard.writeText(command.textContent);
      button.innerHTML = icon("check");
      setTimeout(() => button.innerHTML = icon("copy"), 1400);
    } catch {
      window.getSelection().selectAllChildren(command);
    }
  };
  if ($(".plot-area")) {
    const tooltip = $("#tooltip");
    $(".plot-area").onpointermove = event => {
      const {index, error} = event.target.dataset;
      tooltip.hidden = !index;
      if (!index) return;
      tooltip.textContent = `Score ${count(Number(index))} · ${formatScore(Number(error))} nats`;
      const bounds = $(".plot-area").getBoundingClientRect();
      tooltip.style.left = Math.max(0, Math.min(event.clientX - bounds.left, bounds.width - tooltip.offsetWidth)) + "px";
    };
    $(".plot-area").onpointerleave = () => tooltip.hidden = true;
    $(".plot-area").onclick = event => {
      const index = event.target.dataset.index;
      if (index) location.hash = linkTo({page:"tokens", input:$(".plot-area").dataset.input, source:"compare", score:index});
    };
  }
}

function render() {
  const previousPage = view?.page;
  view = readView();
  document.onkeydown = null;
  const pages = {overview: renderOverview, inputs: renderInputs, tokens: renderTokens, method: renderMethod};
  const navigation = document.querySelectorAll("nav a");
  Object.keys(pages).forEach((page, index) => {
    navigation[index].href = linkTo({page});
    navigation[index].setAttribute("aria-current", page === view.page ? "page" : "false");
  });
  $("#main").innerHTML = pages[view.page]();
  bindPage();
  if (previousPage !== view.page) window.scrollTo(0, 0);
}

readEvidence().then(data => {
  evidence = data;
  modelName = Object.values(data.runs)[0].request.model.split("/").at(-1);
  inkling = modelName === "Inkling-2-Mini";
  modes = Object.keys(modeTitles).filter(mode => data.comparisons[mode]?.length);
  $("#main").insertAdjacentHTML("beforebegin", `<header>
    <div class="wrap">
      <a class="brand" href="#overview" aria-label="nanosgl overview">
        <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 27V10l6-4v17zm10 0V6l6 4v13zm10-4V6l6 4v17z" fill="currentColor"/></svg>
        nanosgl
      </a>
      <nav aria-label="Report">
        <a href="#overview">Overview</a>
        <a href="#inputs">Inputs &amp; replies</a>
        <a href="#tokens">Token explorer</a>
        <a href="#method">Method &amp; data</a>
      </nav>
      <button id="export">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>
        Export
      </button>
    </div>
  </header>`);
  $("#main").insertAdjacentHTML("afterend", `<footer class="wrap"><span>nanosgl &nbsp; / &nbsp; ${escapeHTML(modelName)}</span><a href="#method">How to reproduce these results ↗</a></footer>
  <dialog id="downloads" aria-label="Export report data"></dialog>
  <dialog id="photo" aria-label="Original image"></dialog>`);
  $("#export").onclick = showExport;
  window.onhashchange = render;
  window.matchMedia("(max-width: 760px)").onchange = () => {
    if (view.page === "overview") render();
  };
  render();
}).catch(error => {
  console.error(error);
  $("#main").textContent = "Could not open the parity data. Use a current browser and keep the report files together, or open the standalone HTML.";
});
