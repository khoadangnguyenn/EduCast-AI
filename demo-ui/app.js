const COL = {LightGBM:"#2563eb", XGBoost:"#f59e0b", CatBoost:"#10b981", Blend:"#16202e"};
const $ = id => document.getElementById(id);
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
};
let students = [], sortKey = "p", sortDir = 1;

fetch("results.json").then(r => r.json()).then(init).catch(e => {
  document.body.insertAdjacentHTML("afterbegin", "<p style='padding:20px'>Cannot load results.json. Run export_results.py first.</p>");
  console.error(e);
});

function init(d) {
  students = d.students;
  const real = students.filter(s => !s.imputed);
  const a = d.auprc;
  $("cards").innerHTML = [
    [d.oof_blend_auprc.toFixed(3), "Out-of-fold AUPRC (blend)"],
    [mean(a.Blend).toFixed(3), "Mean fold AUPRC (blend)"],
    [real.length, "Test students with a prediction"],
    [(100 * real.filter(s => s.p >= 0.5).length / real.length).toFixed(0) + "%", "Predicted to pass (p ≥ 0.5)"],
  ].map(([n, t]) => `<div class="card"><b>${n}</b><span>${t}</span></div>`).join("");
  $("legend").innerHTML = Object.keys(a).map(k => `<span><i style="background:${COL[k]}"></i>${k} (mean ${mean(a[k]).toFixed(3)})</span>`).join("");
  foldChart(d);
  histChart(real.map(s => s.p));
  $("q").oninput = $("thr").oninput = $("risk").onchange = render;
  document.querySelectorAll("th[data-k]").forEach(th => th.onclick = () => {
    const k = th.dataset.k;
    sortDir = sortKey === k ? -sortDir : 1; sortKey = k; render();
  });
  render();
}

function foldChart(d) {
  const W = 1000, H = 340, L = 52, B = 36, T = 10, lo = 0.85, hi = 1.0;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "AUPRC per fold"});
  const y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  for (let v = lo; v <= hi + 1e-9; v += 0.05) {
    svg.append(el("line", {x1: L, x2: W, y1: y(v), y2: y(v), stroke: "#e4e8ee"}));
    svg.append(el("text", {x: L - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 13, fill: "#6b7686"}, v.toFixed(2)));
  }
  const keys = Object.keys(d.auprc), gw = (W - L) / d.folds.length, bw = gw * 0.8 / keys.length;
  d.folds.forEach((f, i) => {
    keys.forEach((k, j) => {
      const v = d.auprc[k][i], x = L + i * gw + gw * 0.1 + j * bw;
      const r = el("rect", {x, y: y(v), width: bw - 2, height: y(lo) - y(v), fill: COL[k], rx: 2});
      r.append(el("title", {}, `Fold ${f}, ${k}: ${v.toFixed(5)}`));
      svg.append(r);
    });
    svg.append(el("text", {x: L + i * gw + gw / 2, y: H - 12, "text-anchor": "middle", "font-size": 13, fill: "#6b7686"}, "Fold " + f));
  });
  $("folds").append(svg);
}

function histChart(ps) {
  const W = 1000, H = 280, L = 44, B = 36, T = 10, bins = 20;
  const lo = Math.floor(Math.min(...ps) * 20) / 20, hi = Math.ceil(Math.max(...ps) * 20) / 20;
  const bw = (hi - lo) / bins, cnt = Array(bins).fill(0);
  ps.forEach(p => cnt[Math.min(bins - 1, Math.floor((p - lo) / bw))]++);
  const mx = Math.max(...cnt), x = v => L + (W - 20 - L) * (v - lo) / (hi - lo), y = c => T + (H - T - B) * (1 - c / mx);
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Histogram of predicted pass probability"});
  cnt.forEach((c, i) => {
    const a = lo + i * bw, r = el("rect", {x: x(a) + 1, y: y(c), width: x(a + bw) - x(a) - 2, height: y(0) - y(c), fill: a + bw <= 0.5 ? "#c2410c" : "#2563eb", rx: 2});
    r.append(el("title", {}, `${a.toFixed(2)} to ${(a + bw).toFixed(2)}: ${c} students`));
    svg.append(r);
  });
  for (let v = Math.ceil(lo * 10) / 10; v <= hi + 1e-9; v += 0.1)
    svg.append(el("text", {x: x(v), y: H - 12, "text-anchor": "middle", "font-size": 13, fill: "#6b7686"}, v.toFixed(1)));
  [0, mx].forEach(c => svg.append(el("text", {x: L - 8, y: y(c) + 4, "text-anchor": "end", "font-size": 13, fill: "#6b7686"}, c)));
  $("hist").append(svg);
}

function render() {
  const q = $("q").value.trim().toLowerCase(), thr = +$("thr").value, only = $("risk").checked;
  $("thrv").textContent = thr.toFixed(2);
  let rows = students.filter(s => s.id.toLowerCase().includes(q) && (!only || (s.p < thr && !s.imputed)));
  rows.sort((a, b) => sortDir * (sortKey === "p" ? a.p - b.p : a.id.localeCompare(b.id)));
  const risk = students.filter(s => s.p < thr && !s.imputed).length;
  $("count").textContent = `${rows.length} shown. ${risk} students below ${thr.toFixed(2)} (at-risk).`;
  $("rows").innerHTML = rows.map(s => {
    const tag = s.imputed ? '<span class="tag imp">no lab reports, mean filled</span>'
      : s.p < thr ? '<span class="tag risk">at risk</span>' : '<span class="tag">on track</span>';
    return `<tr><td>${s.id}</td><td class="num">${s.p.toFixed(4)}</td><td>${tag}</td></tr>`;
  }).join("");
  document.querySelectorAll("th[data-k] i").forEach(i => i.textContent = "");
  document.querySelector(`th[data-k=${sortKey}] i`).textContent = sortDir > 0 ? "▲" : "▼";
}
