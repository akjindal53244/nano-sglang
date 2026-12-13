"use strict";

// Each trace is the original parity.py result, including its separate replay if present.
async function readEvidence() {
  const bytes = Uint8Array.from(atob(window.parityData), character => character.charCodeAt(0));
  delete window.parityData;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const evidence = await new Response(stream).json();
  for (const trace of Object.values(evidence.runs)) {
    for (const scores of [trace, trace.replay].filter(Boolean)) {
      for (const key of ["prompt_ids", "generated_ids", "logprobs", "top5"]) {
        if (scores[key]) scores[key] = scores[key].flatMap(index => evidence.chunks[index]);
      }
    }
  }
  delete evidence.chunks;
  return evidence;
}

const labels = {transformers: "Transformers", nanosgl: "nanosgl", sglang: "SGLang"};
const libraries = Object.keys(labels);
const pairs = {
  transformers: ["transformers", "nanosgl"],
  sglang: ["nanosgl", "sglang"],
  "transformers-sglang": ["transformers", "sglang"]
};
const titles = {france: "France", "kv-cache": "KV cache", alice: "Alice in Wonderland",
  mallard: "Mallard", "border-collie": "Border collie", candy: "Candy"};
const credits = {mallard: "Jon Sullivan · PD Photo.org", "border-collie": "linoyts · Hugging Face",
  candy: "Hugging Face · Documentation images"};
const icons = {
  france: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM2 12h20M12 2q-9 10 0 20 9-10 0-20Z",
  "kv-cache": "m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5",
  alice: "M5 2h10l4 4v16H5ZM9 17v-3m3 3V9m3 8v-5",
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
const END_THINKING_ID = 248069; // </think>
const reasoningCount = trace => trace.generated_ids.indexOf(END_THINKING_ID);
const renderJSON = value => `<pre>${escapeHTML(JSON.stringify(value, null, 2))}</pre>`;

let evidence, inputs, seeds, view;
function readView() {
  const [page, query] = location.hash.slice(1).split("?");
  const params = new URLSearchParams(query);
  const choose = (name, options) => options.find(option => String(option) === params.get(name)) ?? options[0];
  const mode = choose("mode", ["greedy", "sampling"]);
  return {
    page: ["overview", "inputs", "tokens", "method"].includes(page) ? page : "overview",
    input: choose("input", inputs), pair: choose("pair", Object.keys(pairs)),
    mode, seed: mode === "sampling" ? choose("seed", seeds) : null,
    source: choose("source", ["compare", ...libraries]),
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
  return select("pair", Object.fromEntries(Object.entries(pairs).map(([key, [left, right]]) =>
    [key, `${labels[left]} vs ${labels[right]}`])), "Comparison");
}

function getRun(library, input = view.input, seed = view.seed) {
  return evidence.runs[`${input}/${library}-${seed === null ? "greedy" : "sample-" + seed}`];
}

function getComparisons(pair = view.pair) {
  if (pair === "transformers") return evidence.comparisons[view.mode];
  return evidence.comparisons[`sglang-${view.mode}-comparison`].filter(row => row.reference === pairs[pair][0]);
}

function getComparison(input = view.input, seed = view.seed, pair = view.pair) {
  return getComparisons(pair).find(row => row.example_name === input && row.seed === seed);
}

function mediaPath(input) {
  const request = getRun("transformers", input).request;
  const item = request.messages.at(-1).content[0];
  if (item.type === "text") return null;
  const file = item[item.type].split("/").at(-1);
  return window.parityMedia?.[file] ?? "inputs/media/" + encodeURIComponent(file);
}

function thumbnail(input) {
  const path = mediaPath(input);
  if (!path) return `<span class="thumb">${icon(input)}</span>`;
  return input === "border-collie" ? `<video class="thumb" muted playsinline preload="auto" src="${path}#t=0.25"></video>`
    : `<img class="thumb ${input}" src="${path}" alt="">`;
}

function heading(title, description) {
  const modeLink = (mode, text) => `<a aria-current="${view.mode === mode}" href="${linkTo({mode, seed: seeds[0], score: 0, source: "compare"})}">${text}</a>`;
  return `<div class="heading"><div><h1>${title}</h1><p>${description}</p></div>
    <div class="modes" aria-label="Generation mode">${modeLink("greedy", "Greedy")}${modeLink("sampling", "Temperature 1")}</div></div>`;
}

function renderSummary(pair) {
  const rows = getComparisons(pair);
  const hits = rows.filter(row => row.same_ids).length;
  const scored = rows.filter(row => row.positions);
  const exact = sum(scored.map(row => row.exact_logprobs));
  const total = sum(scored.map(row => row.positions));
  const caption = scored.length ? `${count(exact)} of ${count(total)} exact log-probabilities`
    : view.seed === null ? "No comparable scores" : "Independent samples only · no score replay";
  return `<div class="summary ${pair}">
    <div><strong>nanosgl vs ${labels[pair]}</strong><b>${ratio(hits, rows.length)}</b></div>
    <div class="segments">${joinHTML(rows, row => {
      const label = [titles[row.example_name], row.seed, row.same_ids ? "Identical reply" : "Different reply"].filter(v => v !== null).join(" · ");
      return `<a href="${linkTo({page: "inputs", pair, input: row.example_name, seed: row.seed})}"
        aria-label="${label}" title="${label}" class="${row.same_ids ? "match" : "different"}"></a>`;
    })}</div><p>${caption}${scored.length && pair === "sglang" ? " · text only" : ""}</p></div>`;
}

// Use the largest difference in each horizontal bin. Averaging would hide narrow peaks.
function renderErrorChart() {
  const input = "alice";
  const reference = getRun("nanosgl", input);
  const comparisons = ["sglang", "transformers"].map(pair => getComparison(input, null, pair));
  if (comparisons.some(row => !row.positions)) {
    return `<div class="chart"><h2>${titles[input]}</h2><p>The three runs lack comparable scores. Inspect the individual traces below.</p></div>`;
  }
  const series = ["sglang", "transformers"].map((library, column) => {
    const other = getRun(library, input);
    const scored = comparisons[column].replayed ? reference.replay : reference;
    return scored.logprobs.slice(0, comparisons[column].positions)
      .map((score, index) => Math.abs(score - other.logprobs[index]));
  });
  // Each series can stop at a different token when generations diverge.
  const chartLength = Math.max(...series.map(values => values.length));
  const maximum = Math.max(...series[0]);
  const peak = series[0].indexOf(maximum);
  const axisMax = Math.max(1, Math.ceil(Math.max(maximum, ...series[1]) / 4) * 4);
  const chartLink = score => linkTo({page: "tokens", pair: "sglang", input, source:"compare", score});
  const width = Math.min(680, Math.max(225, Math.round(window.innerWidth * .92) - 105)), height = 146;
  const divisions = width < 470 ? 2 : 5;
  const ticks = Array.from({length: divisions + 1}, (_, i) => Math.round(i * (chartLength - 1) / divisions));
  const x = index => 38 + index / (chartLength - 1) * width;
  const y = value => 14 + height * (1 - value / axisMax);
  function plot(values, library) {
    const bins = Array.from({length: Math.ceil(width * values.length / chartLength)}, (_, index) => {
      const first = Math.floor(index * chartLength / width);
      const end = Math.floor((index + 1) * chartLength / width);
      let largest = first;
      for (let i = first + 1; i < Math.min(end, values.length); ++i) if (values[i] > values[largest]) largest = i;
      return largest;
    });
    const path = bins.map((index, bin) => `M${bin+38} 160V${y(values[index]).toFixed(2)}`).join("");
    const baseline = values.every(value => value === 0);
    return `<path d="${baseline ? `M38 160H${bins.length+38}` : path}" class="${library} plot"/>` +
      (library === "sglang" ? joinHTML(bins, (index, bin) =>
        `<rect x="${bin+38}" y="12" width="1" height="149" data-index="${index}" data-error="${values[index]}" fill="transparent"/>`) : "");
  }
  const peakLabel = `${maximum.toFixed(3)} nats`;
  return `<div class="chart">
    <div class="section-title"><h2>Absolute log-probability error</h2><span>${titles[input]} · nats</span></div>
    <div class="legend"><span>${engineLabel("sglang")} vs nanosgl</span><span>${engineLabel("transformers")} vs nanosgl</span></div>
    <div class="plot-area" data-input="${input}">
    <svg class="chart-svg" viewBox="0 0 ${width+72} 195" role="img" aria-label="${titles[input]}. Largest SGLang error ${peakLabel} at score ${peak}. Largest Transformers error ${Math.max(...series[1])} nats.">
      ${joinHTML([0, 1, 2, 3, 4], tick => {
        const value = tick * axisMax / 4;
        return `<path d="M38 ${y(value)}h${width}" class="gridline"/><text class="y-tick" x="25" y="${y(value)+4}" text-anchor="end">${value}</text>`;
      })}
      ${joinHTML(ticks.filter(index => index < chartLength),
        index => `<text class="x-tick" text-anchor="middle" x="${x(index)}" y="184">${count(index)}</text>`)}
      ${plot(series[1], "transformers")}
      <circle cx="${x(peak)}" cy="${y(maximum)}" r="4.5" fill="var(--orange)"/>
      <text x="${x(peak)+12}" y="${y(maximum)+4}" class="peak-label">${peakLabel}</text>
      ${plot(series[0], "sglang")}
      <circle cx="${x(peak)}" cy="${y(maximum)}" r="13" fill="transparent" data-index="${peak}" data-error="${maximum}"/>
    </svg><output id="tooltip" hidden></output></div>
    <div class="chart-footer"><span>Score index · peak per bin</span>
    <a href="${chartLink(peak)}" id="peak">Inspect peak at ${count(peak)} ${icon("next")}</a></div></div>`;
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

function renderOverview() {
  const sampled = view.seed !== null;
  const rows = getComparisons();
  const [left, right] = pairs[view.pair];
  const correct = libraries.map(library => rows.filter(row => row.expected !== null &&
    getRun(library, row.example_name, row.seed).answer === row.expected).length);
  const fixed = rows.filter(row => row.expected !== null).length;
  const accuracy = correct.every(value => value === fixed)
    ? `All three libraries answered ${fixed}/${fixed} fixed questions correctly.`
    : libraries.map((library, index) => `${labels[library]} answered ${correct[index]}/${fixed} correctly.`).join(" ");
  const selected = rows.filter(row => row.positions);
  const total = sum(selected.map(row => row.positions));
  const distributions = rows => sum(rows.map(row => row.distribution_positions ?? row.positions));
  const tally = field => sum(selected.map(row => row[field]));
  const maxError = Math.max(...selected.map(row => row.max));
  const identical = rows.filter(row => row.same_ids).length;
  const coverage = view.pair === "transformers"
    ? (sampled ? "Scored generated tokens only." : "Scored prompt targets and generated tokens.") +
      (rows.some(row => row.replayed) ? " When replies differ, nanosgl replays the Transformers tokens for scoring." : " All scores came from independent generations. No replay was needed.")
    : sampled ? "SGLang generated independent samples. There is no SGLang replay for comparing scores."
      : "Log-probabilities cover shared text targets. Rankings also include the prediction where replies first differ. SGLang does not expose the visual tensors.";
  const setup = escapeHTML(getRun("nanosgl").environment?.gpu ?? "Unknown GPU");
  const fullRows = selected.filter(row => row.exact_vocab_rows !== undefined);
  const fullCoverage = fullRows.length ? `<p class="caption"><strong>Full vocabulary</strong> ·
    ${ratio(sum(fullRows.map(row => row.exact_vocab_rows)), sum(fullRows.map(row => row.positions)))} rows identical across
    ${count(fullRows[0].vocab_size)} entries each · Maximum KL ${formatScore(Math.max(...fullRows.map(row => row.full_kl_max)))} nats.</p>` : "";
  const execution = evidence.execution_mode === "serving" ? "Experimental paged" : "Default eager";
  return heading("Qwen3.8-27B parity", `BF16 &nbsp; · &nbsp; ${execution} mode &nbsp; · &nbsp; ${setup} <span class="metadata">xhigh reasoning &nbsp; · &nbsp; Single request</span>`) +
    `<section class="panel hero"><div class="summaries"><h2>Identical replies</h2>
     <p>Every generated token, including reasoning</p>
     ${renderSummary("transformers")}${renderSummary("sglang")}</div>
     ${sampled ? renderReasoningChart() : renderErrorChart()}</section>
     <p class="finding">${icon("check")} <span><strong>${accuracy}</strong> ${sampled ?
       "Each library sampled independently. See the table for token agreement." :
       "The KV cache explanation is open ended."}</span></p>
     <div class="section-title"><h2>Results by input</h2>${pairSelector()}</div>
     <div class="panel scroll"><table class="overview"><thead><tr>
       <th>Input</th><th>Expected answer</th><th>Identical replies</th><th>Exact log-probs</th>
       <th>Exact top 5</th><th>Max |Δ| (nats)</th><th aria-label="Inspect"></th>
     </tr></thead><tbody>${joinHTML(inputs, input => {
       const group = rows.filter(row => row.example_name === input);
       const positions = sum(group.map(row => row.positions));
       const matches = group.filter(row => row.same_ids).length;
       const expected = group[0].expected;
       const matchesLabel = sampled ? ratio(matches, group.length) : matches ? "Yes" : "No";
       const scoresLink = linkTo({page: "tokens", input, seed: group[0].seed, score: 0, source: "compare"});
       const link = linkTo({page: "inputs", input});
       return `<tr data-link="${link}"><th><a href="${link}">${thumbnail(input)}${titles[input]}</a></th>
         <td data-label="Expected answer">${expected === null ? '<span class="muted">Open ended</span>' : escapeHTML(expected)}</td>
         <td data-label="Identical replies"><span class="status ${matches === group.length ? "yes" : "no"}">${icon(matches === group.length ? "check" : "split")}${matchesLabel}</span></td>
         ${positions ? `<td data-label="Exact log-probs"><a href="${scoresLink}">${ratio(sum(group.map(row => row.exact_logprobs)), positions)}</a></td>
          <td data-label="Exact top 5">${ratio(sum(group.map(row => row.top5_exact)), distributions(group))}</td>
          <td data-label="Max |Δ| (nats)">${formatScore(Math.max(...group.map(row => row.max)))}</td>` :
          `<td class="muted" data-label="Score comparison">${sampled ? "No replay" : "Unverified"}</td><td>—</td><td>—</td>`}
         <td>${icon("arrow")}</td></tr>`;
     })}</tbody><tfoot><tr><th>Measured inputs</th><td></td><td data-label="Identical replies">${ratio(identical, rows.length)}</td>
     ${total ? `<td data-label="Exact log-probs">${ratio(tally("exact_logprobs"), total)}</td><td data-label="Exact top 5">${ratio(tally("top5_exact"), distributions(selected))}</td>
     <td data-label="Max |Δ| (nats)">${formatScore(maxError)}</td>` : "<td>—</td><td>—</td><td>—</td>"}<td></td></tr></tfoot></table></div>
     ${fullCoverage}
     <p class="caption">${coverage} Select an input to inspect the original messages and replies.</p>
     <details class="panel"><summary>All metrics · ${labels[left]} vs ${labels[right]}</summary>
       ${renderMetrics(rows)}</details>`;
}

function renderMetrics(rows) {
  const fields = {
    same_ids: "Same generated IDs", same_answer: "Same answer", same_length: "Same length", same_stop: "Same stop",
    prompt_ids_match: "Same reported prompt IDs", positions: "Targets", prefill: "Prefill", decode: "Decode",
    exact_logprobs: "Exact log-probs", mean: "Mean |Δ|", median: "Median |Δ|", max: "Max |Δ|",
    prefill_max: "Max prefill |Δ|", decode_max: "Max decode |Δ|", first_logprob_mismatch: "First score difference",
    distribution_positions: "Ranked predictions", top1: "Same top 1", top5_exact: "Exact top 5", top5_shared: "Shared top 5 IDs",
    top5_mean: "Mean top 5 |Δ|", top5_max: "Max top 5 |Δ|", flip_max: "Max flip margin",
    vocab_size: "Vocabulary width", exact_vocab_rows: "Exact vocabulary rows",
    full_kl_mean: "Mean full KL", full_kl_max: "Max full KL",
    kl_mean: "Mean KL lower bound", kl_max: "Max KL lower bound"
  };
  const format = value => {
    if (value == null) return "—";
    if (typeof value === "boolean") return value ? "Yes" : "No";
    return Number.isInteger(value) ? count(value) : formatScore(value);
  };
  return `<p>Errors are in nats. Missing or unverified comparisons appear as a dash. Export JSON for full precision.</p>
    <div class="scroll"><table class="metrics"><thead><tr><th>Input</th>
    ${joinHTML(Object.values(fields), field => `<th>${field}</th>`)}</tr></thead>
    <tbody>${joinHTML(rows, row => `<tr><th><a href="${linkTo({page:"inputs", input:row.example_name, seed:row.seed})}">${titles[row.example_name]} ${row.seed ?? ""}</a></th>
      ${joinHTML(Object.keys(fields), field => `<td>${format(field === "distribution_positions" ? row[field] ?? row.positions : row[field])}</td>`)}</tr>`)}</tbody></table></div>`;
}

function renderControls() {
  return `<div class="controls">${select("input", Object.fromEntries(inputs.map(name => [name, titles[name]])), "Input")}
    ${view.seed !== null ? select("seed", Object.fromEntries(seeds.map(seed => [seed, "Seed " + seed])), "Seed") : ""}
    ${pairSelector()}</div>`;
}

function renderPrompt(request, input = view.input, expected = getComparison().expected) {
  const path = mediaPath(input);
  const user = request.messages.at(-1).content.at(-1).text;
  const system = request.messages.find(message => message.role === "system");
  const template = path ? "" : getRun("transformers", input).prompt_ids.map(id => evidence.tokens[id]).join("");
  const prompt = input === "alice" ?
    `<p>${escapeHTML(user.split("\n\n").at(-1))}</p><details><summary>Read chapters I–V and the question</summary><pre>${escapeHTML(user)}</pre></details>`
    : `<p>${escapeHTML(user)}</p>`;
  return `<section class="panel prompt">${path ? `<figure>${input === "border-collie"
      ? `<video src="${path}" controls playsinline preload="auto" aria-label="Border collie in a field"></video>`
      : `<button id="enlarge" aria-label="Enlarge photo"><img src="${path}" alt="${titles[input]}"></button>`}
      <figcaption>${credits[input]}</figcaption></figure>` : ""}
    <div>${system ? `<h3>System</h3><p>${escapeHTML(system.content)}</p>` : ""}
    <h3>User</h3>${prompt}<p class="muted">Expected answer &nbsp; <strong>${escapeHTML(expected ?? "Open ended")}</strong></p>
    ${template ? `<details><summary>Full prompt after applying the Qwen chat template</summary><pre>${escapeHTML(template)}</pre></details>` : ""}
    <details><summary>Original request JSON</summary>${renderJSON(request)}</details></div></section>`;
}

function renderReply(library) {
  const trace = getRun(library);
  const generated = trace.generated_ids.map(id => evidence.tokens[id]).join("");
  const reasoning = reasoningCount(trace);
  return `<article><h2>${engineLabel(library)}</h2><p class="answer">${escapeHTML(trace.answer)}</p>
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
  const explanation = view.seed === null && row.positions ? `${count(row.exact_logprobs)} of ${count(row.positions)} target log-probabilities are identical.`
    : scoreCoverage(row);
  return heading("Inputs & replies", "Inspect the original chat and each library’s independent generation.") +
    renderControls() + renderPrompt(traces[0].request) +
    `<div class="section-title"><h2>Independent replies</h2><button class="text" id="expand">Show all generated text</button></div>
    <section class="panel replies">${joinHTML(libraries, renderReply)}</section>
    <div class="section-title"><h2>${labels[left]} vs ${labels[right]}</h2><a href="${linkTo({page:"tokens", source:"compare", score:0})}">Explore tokens ${icon("next")}</a></div>
    <section class="panel detail"><strong>${difference}</strong> ${explanation}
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
      })}</tbody></table></div><p class="caption">Tokens before the closing &lt;/think&gt; marker. Select a seed to read its replies.</p>`;
}

function scoreCoverage(row) {
  if (row.error || row.unavailable) return escapeHTML(row.error || row.unavailable) + ". Inspect each library separately.";
  if (row.seed !== null && !row.positions)
    return "No SGLang replay. Different sampled histories cannot be scored against one another. Choose a single library to inspect its scores.";
  if (!row.positions && !mediaPath(row.example_name)) return "Prompt IDs differ. Inspect each library separately.";
  if (!row.positions)
    return "Visual scores are unverified. SGLang hides visual placeholders and does not expose processed pixels. Inspect each library separately.";
  if (row.replayed)
    return "nanosgl scored the generated Transformers tokens on a separate replay. Independent nanosgl samples are available under single-library scores.";
  if (row.shared_generated_prefix !== undefined && !row.same_ids)
    return `Targets end after ${row.shared_generated_prefix} matching generated tokens. ` +
      (row.distribution_positions > row.positions
        ? `Rank and KL metrics include the next prediction (score ${row.positions}). ` : "") +
      "Select a single library to inspect the remaining tokens.";
  return "The first generated token is a prefill target. Cached decode starts at the second generated token.";
}

function renderContext(ids, position, hashedMediaPositions = new Set()) {
  const first = Math.max(0, position - 16);
  const last = Math.min(ids.length, position + 10);
  const words = joinHTML(ids.slice(first, last), (id, offset) => {
    const index = first + offset;
    const token = hashedMediaPositions.has(index) ? "[visual]" : escapeHTML(evidence.tokens[id]);
    return index === position ? `<mark>${token}</mark>` : token;
  });
  return (first ? "…" : "") + words + (position === ids.length ? "<mark>End</mark>" : "") + (last < ids.length ? "…" : "");
}

function tokenText(id) {
  return escapeHTML(evidence.tokens[id].replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥"));
}

function renderRanking(library, [candidates, values], id) {
  return `<div>${engineLabel(library)}${joinHTML(candidates, (token, rank) =>
    `<div class="candidate ${library} ${token === id ? "actual" : ""}" style="--probability:${100*Math.exp(values[rank])}%" title="ID ${token} · ${(100*Math.exp(values[rank])).toPrecision(4)}%"><code>${tokenText(token)}</code><span>${formatScore(values[rank])}</span></div>`)}</div>`;
}

function renderTokens() {
  const comparison = getComparison();
  const sources = {compare: comparison.replayed ? "Compare replay scores" : "Compare scores"};
  for (const library of libraries) sources[library] = labels[library] + " only";
  const single = view.source !== "compare";
  const notice = single ? "Independent generation. All available scores are shown for this library alone." : scoreCoverage(comparison);
  return heading("Token explorer", "Target log-probabilities and ordered top-five predictions, in nats.") +
    `<div class="section-title token-controls">${renderControls()}${select("source", sources, "Score source")}</div>
    <p class="notice">${notice} <a href="${linkTo({page:"inputs"})}">Inspect replies ${icon("next")}</a></p>
    ${!single && comparison.distribution_positions > comparison.positions ?
      `<details class="panel">
        <summary>Score ${comparison.positions} · First different reply token</summary>
        <p>Both engines saw the same tokens up to this point. Each column highlights the token its engine chose. Because the targets differ, only the rankings and KL bound use this row.</p>
        <div class="rankings">${joinHTML(pairs[view.pair], library => {
          const trace = getRun(library);
          return renderRanking(library, trace.top5[comparison.positions], trace.generated_ids[comparison.shared_generated_prefix]);
        })}</div>
      </details>` : ""}
    ${!single && !comparison.positions ? `<div class="panel detail"><h2>Single-library scores</h2><div class="row">${joinHTML(libraries,
      library => `<a href="${linkTo({source:library})}">${engineLabel(library)} ${icon("next")}</a>`)}</div></div>` :
      `<div class="panel explorer">
        <div class="toolbar">
          <input type="search" id="search" placeholder="Find token text or ID" aria-label="Find token text or ID">
          <select aria-label="Filter scores" id="filter">
            <option value="all">All targets</option>
            <option value="prompt">Prompt only</option><option value="reply">Reply only</option>
            <option value="prefill">Prefill</option><option value="decode">Cached decode</option>
            ${single ? "" : '<option value="error">Log-prob differs</option><option value="flip">Top 1 differs</option><option value="top5">Top 5 differs</option>'}
          </select>
          <form id="jump"><input id="index" type="number" min="0" placeholder="Index" aria-label="Score index" required><button>Go</button></form>
          ${!single && comparison.max > 0 ? '<button id="largest">Largest |Δ| in view</button>' : ""}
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
  const single = view.source !== "compare";
  const comparison = getComparison();
  const engines = single ? [view.source] : pairs[view.pair];
  const trace = getRun(engines[0]);
  const results = engines.map(library => {
    const run = getRun(library);
    return !single && library === "nanosgl" && comparison.replayed ? run.replay : run;
  });
  const length = single ? trace.logprobs.length : comparison.positions;
  const firstReply = trace.logprobs.length - trace.generated_ids.length;
  const offset = trace.prompt_ids.length - firstReply;
  const ids = trace.prompt_ids.concat(trace.generated_ids);
  const hashedMediaPositions = new Set(trace.coverage?.clipped_visual_prompt_positions);
  const rows = Array.from({length}, (_, index) => {
    const id = ids[index + offset];
    const hidden = hashedMediaPositions.has(index + offset);
    const scores = results.map(result => result.logprobs[index]);
    const predictions = results.map(result => result.top5[index]);
    const error = single ? null : Math.abs(scores[0] - scores[1]);
    const flip = !single && predictions[0][0][0] !== predictions[1][0][0];
    const top5 = !single && predictions[0].some((column, field) =>
      column.some((value, rank) => value !== predictions[1][field][rank]));
    return {index, id, hidden, scores, predictions, error, flip, top5};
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
    if ($("#largest")) $("#largest").disabled = !filtered.length;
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
        ${single ? "" : `<td class="${target.error ? "emphasis" : ""}">${formatScore(target.error)}</td>`}</tr>`)}
      </tbody></table></div>
      <div class="pager"><span>${count(start+1)}–${count(end)} of ${count(filtered.length)}</span>
      <button data-position="${start-perPage}" ${start === 0 ? "disabled" : ""}>Previous</button>
      <button data-position="${end}" ${end >= filtered.length ? "disabled" : ""}>Next</button></div>`;
    const phase = index <= firstReply ? "Prefill" : "Cached decode";
    const activeToken = $(".token-line [aria-pressed=true]");
    const line = $(".token-line");
    if (activeToken.offsetTop + activeToken.offsetHeight > line.clientHeight) line.scrollTop = activeToken.offsetTop;
    const target = index < firstReply ? `prompt[${index+offset}]` : `reply[${index-firstReply}]`;
    $("#prediction").innerHTML = `<div class="section-title"><h3 aria-live="polite">Score ${count(index)}</h3><span>${phase} · ${target}</span></div>
      ${index < firstReply ? `<p class="target-note">The prompt supplied this token. Each score measures its likelihood given only the preceding tokens.</p>` : ""}
      <div class="context">${renderContext(ids, index+offset, hashedMediaPositions)}</div>
      ${hidden ? '<p>SGLang replaced the visual placeholder with ID 0. Its target score is unavailable.</p>' :
        scores[0] == null || !predictions[0] ? '<p>The engine did not report a complete prediction at this position.</p>' :
        `<div class="row"><code class="target">${tokenText(id)}</code><span>Token ID ${id}</span></div>
         <dl>${joinHTML(engines, (library, column) => `<div><dt>${engineLabel(library)} log p</dt><dd>${scores[column]}</dd></div>`)}
         ${single ? "" : `<div><dt>Absolute error</dt><dd>${error}</dd></div>`}</dl>
         <div class="section-title"><h3>Top five predictions</h3><span>Bar length shows probability</span></div>
         <div class="rankings">${joinHTML(engines, (library, column) =>
           renderRanking(library, predictions[column], id))}</div>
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
  if ($("#largest")) $("#largest").onclick = () => {
    const peak = filtered.reduce((largest, row) => row.error > largest.error ? row : largest);
    show(filtered.indexOf(peak));
  };
  $("#generation").disabled = firstReply >= length;
  $("#generation").onclick = () => jump(firstReply);
  const closingTag = reasoningCount(trace);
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
  const sampled = getRun("transformers", "france", seeds[0]).request;
  const serving = evidence.execution_mode === "serving";
  const environment = getRun("nanosgl").environment;
  const suffix = serving ? " --serving" : "";
  const fullScores = ["greedy", "sampling"].every(mode =>
    evidence.comparisons[mode].every(row => row.full_kl_max !== undefined));
  const budget = request.max_new_tokens === 8192 ? "" : " --max-new-tokens " + request.max_new_tokens;
  const command = "python tests/parity.py --libraries transformers nanosgl sglang" + suffix + budget + (fullScores ? " --full-kl" : "");
  const commands = {
    "Run both modes and build a timestamped report": "python tests/run_parity.py --models Qwen/Qwen3.8-27B" + suffix + budget + (fullScores ? "" : " --no-full-kl") + " --seeds " + seeds.join(" "),
    "Collect greedy generations": command,
    "Collect independent samples": command + " --temperature 1 --seeds " + seeds.join(" "),
    "Rebuild both comparisons and the standalone HTML from saved runs":
      `python tests/parity.py --reuse transformers nanosgl sglang${suffix}${budget}\npython tests/parity.py --temperature 1 --seeds ${seeds.join(" ")} --reuse transformers nanosgl sglang${suffix}${budget}\npython tests/build_parity_report.py${serving ? " --output-dir .parity/qwen38-serving" : ""}`
  };
  return `<div class="heading"><div><h1>Method & data</h1>
    <p>${count(Object.keys(evidence.runs).length)} independent generations · ${Object.values(evidence.runs).filter(run => run.replay).length} additional replays · Single GPU</p></div></div>
    <section class="method panel"><aside>
    <h2>Run configuration</h2><dl>${joinHTML(Object.entries({
      "nanosgl mode": serving ? "Serving" : "BF16 reference",
      Checkpoint: request.model, Revision: request.revision, Weights: "BF16",
      ...environment ? {GPU: environment.gpu, CUDA: environment.cuda, PyTorch: environment.packages.torch, Commit: environment.commit?.replace(/^([a-f0-9]{10})[a-f0-9]+/, "$1")} : {},
      Transformers: getRun("transformers").version, SGLang: getRun("sglang").version,
      "Reasoning effort": request.thinking_config.reasoning_effort, "Max new tokens": count(request.max_new_tokens),
      "EOS termination": "Enabled", Seeds: seeds.join(", ")
    }), ([key, value]) => `<div><dt>${key}</dt><dd>${escapeHTML(value)}</dd></div>`)}</dl>
    <details><summary>Trace environments</summary>${renderJSON(Object.fromEntries(
      Object.entries(evidence.runs).map(([, run]) => [run.environment?.commit ?? "unknown", run.environment])))}</details>
    <h3>Sampling parameters</h3>${renderJSON(sampled.sampling)}
    <details><summary>SGLang engine settings</summary>${renderJSON(getRun("sglang").server_args)}</details>
    <button id="raw">Export all traces</button></aside>
    <article>
    <h2>What the numbers mean</h2>
    <p>Each engine generates its own replies. Transformers uses AutoProcessor and AutoModelForMultimodalLM. SGLang uses its stock Engine. nanosgl uses ${serving ? "batched projections and paged FlashInfer decode" : "per-request projections, eager SDPA and PyTorch multinomial sampling"} with a 2,048-token prefill budget.</p>
    <p>nanosgl and Transformers share the template, processor, position builder, vision tower, FLA kernels, prompt scorer and SDPA prefill. Matching scores check how the decoder puts these components together. They cannot rule out a shared defect.</p>
    <h3>Identical replies and correct answers</h3>
    <p>Identical replies require every generated ID to match, including reasoning and EOS. Accuracy checks only the answer after <code>&lt;/think&gt;</code>, trimming outer whitespace. Every input except the KV cache explanation has a fixed answer. The reasoning count excludes the closing marker.</p>
    <h3>Which scores can be compared?</h3>
    <p>Greedy runs compare targets on identical histories. A prompt of P tokens produces P prefill predictions, ending at the first reply token. A reply of R tokens adds R − 1 cached predictions. Each score uses the raw target log-probability in nats. The runner computes log-softmax in FP32 before sampling filters for Transformers and nanosgl. SGLang supplies its native scores. At the first different greedy text token the history is still the same. That row counts toward the rankings and KL bound only.</p>
    <p>At temperature 1, each library draws independently. The same seed can yield different samples. At either temperature, when outputs differ, nanosgl separately scores the Transformers continuation. That replay measures score agreement and never replaces an answer. SGLang does not replay. A small sample cannot establish distributional equivalence.</p>
    <h3>Exact equality and uncertainty</h3>
    <p>Exact counts compare the saved values with no tolerance. Top one compares the first-ranked ID. Exact top five requires all five ordered IDs and scores. The exported KL lower bound uses shared predictions and bounds the missing probability mass. The flip margin measures how strongly two rankings favor different top choices. Full vocabulary logits were not saved.</p>
    <p>Full KL compares Transformers against nanosgl over every vocabulary entry in temporary FP32 tiles. Each identical distribution contributes exactly zero. The report retains the resulting count and mean and maximum divergence. Missing full KL values appear as dashes.</p>
    <p>Visual placeholders probe the decoder’s internal values. They are separate from the generated reply. SGLang obscures visual placeholder IDs and does not return the processed pixels, so the report leaves its visual scores unverified.</p>
    <h2>Reproduce the report</h2><p>Run from the repository root in the project environment with SGLang installed. Keep input order unchanged because SGLang seeds the engine once per seed.</p>
    ${joinHTML(Object.entries(commands), ([name, command]) =>
      `<h3>${name}</h3><div class="command"><button aria-label="Copy command">${icon("copy")}</button><pre>${command}</pre></div>`)}
    <h3>Input sources</h3>
    <p>Lewis Carroll · <a href="https://huggingface.co/datasets/rwcitek/gutenberg">Alice’s Adventures in Wonderland</a>. Border collie · <a href="https://huggingface.co/datasets/linoyts/repo-to-space-example-videos">linoyts</a>. Mallard · Jon Sullivan. Candy · <a href="https://huggingface.co/datasets/huggingface/documentation-images/blob/e1ea84a888f97c3a54652fc13f81f8802bf63077/p-blog/candy.JPG">Hugging Face documentation images</a> · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</p>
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
    <h3>Complete dataset</h3><p>Both modes, all three libraries, raw traces and token labels.</p>
    <div class="row"><button id="all">All data (JSON)</button><button id="print">Print this view</button></div>`;
  const basename = view.mode + "-" + pairs[view.pair].join("-vs-");
  $("#json").onclick = () => download(basename + ".json", rows);
  $("#csv").onclick = () => {
    const fields = [...new Set(rows.flatMap(Object.keys))];
    const lines = rows.map(row => fields.map(field => '"' + String(row[field] ?? "").replaceAll('"','""') + '"').join(","));
    download(basename + ".csv", [fields.join(","), ...lines].join("\r\n"));
  };
  $("#all").onclick = () => download("qwen3.8-27b.json", evidence);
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
        if (view.seed === null && view.source === "compare" && view.score < getComparison(view.input, null, control.value).positions) {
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
  if ($("#enlarge")) $("#enlarge").onclick = () => {
    const photo = $("#photo");
    photo.innerHTML = `<button aria-label="Close photo">${icon("close")}</button><img src="${mediaPath(view.input)}" alt="${titles[view.input]}">`;
    photo.onclick = () => photo.close();
    photo.showModal();
  };
  if ($("#targets")) bindExplorer();
  if ($("#raw")) $("#raw").onclick = () => download("qwen3.8-27b.json", evidence);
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
      if (index) location.hash = linkTo({page:"tokens", pair:"sglang", input:$(".plot-area").dataset.input, source:"compare", score:index});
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
  inputs = data.comparisons.greedy.map(row => row.example_name);
  seeds = [...new Set(data.comparisons.sampling.map(row => row.seed))];
  $("#export").disabled = false;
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
