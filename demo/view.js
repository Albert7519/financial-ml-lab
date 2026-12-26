const mint = "#acf0c5",
  gold = "#f1bf8c";
const x = (i) => 85 + i * 155,
  y = (v) => 219 - 79 * v;
const text = (x, y, value, c = "#b4c5bb", size = 18) =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${c}" text-anchor="middle">${value}</text>`;
const poly = (key, color) =>
  `<polyline fill="none" stroke="${color}" stroke-width="3" points="${DATA.pools.map((p, i) => x(i) + "," + y(p[key])).join(" ")}"/>`;
function pool(size) {
  const active = DATA.pools.findIndex((p) => p.candidates === size);
  const item = DATA.pools[active];
  pressed("pools", size);
  let svg = `<rect x="${x(active) - 45}" y="7" width="90" height="233" rx="5" fill="#23332a"/>`;
  for (const v of [0, 1, 2])
    svg +=
      `<path d="M48 ${y(v)}H597" stroke="#45564b" stroke-dasharray="4 5"/>` +
      text(22, y(v) + 6, v);
  svg += poly("mean_training_sharpe", mint) + poly("mean_test_sharpe", gold);
  DATA.pools.forEach((p, i) => {
    const cx = x(i),
      a = y(p.mean_training_sharpe),
      b = y(p.mean_test_sharpe);
    for (const [cy, se, col] of [
      [a, p.training_mc_se, mint],
      [b, p.test_mc_se, gold],
    ]) {
      const h = se * 1.96 * 79;
      svg += `<path d="M${cx} ${cy - h}v${2 * h}m-8 0h16m0 ${-2 * h}h-16" fill="none" stroke="${col}" stroke-width="1.5"/>`;
    }
    svg += `<circle cx="${cx}" cy="${a}" r="4" fill="${mint}"/><path d="M${cx} ${b - 5}l5 5-5 5-5-5Z" fill="${gold}"/>`;
    svg +=
      text(cx, a - 13, fmt(p.mean_training_sharpe), mint) +
      text(cx, 264, p.candidates, i === active ? mint : undefined);
  });
  $("chart").innerHTML = svg;
  const a = item.mean_training_sharpe,
    b = item.mean_test_sharpe,
    delta = 1.96 * item.test_mc_se;
  write("train", fmt(a));
  write("test", fmt(b));
  write("gap", fmt(a - b, 3));
  write(
    "estimate",
    `With ${size} candidate${size === 1 ? "" : "s"}, the 95% interval for the test mean runs from ${fmt(b - delta, 3)} to ${fmt(b + delta, 3)}. It includes zero.`,
  );
}
function scenario() {
  const key = $("scenario").value;
  const p = DATA.scenarios[key];
  $("passes").innerHTML = ["psr", "dsr"]
    .map(
      (k) =>
        `<div class="barline"><span>${k.toUpperCase()}</span><span class="track"><i style="width:${(100 * p[k]) / p.n}%"></i></span><span>${p[k]} / ${p.n}</span></div>`,
    )
    .join("");
  write(
    "verdict",
    `In ${p.forward} of ${p.n} paths the selected winner ranked in the bottom half on the next sample.`,
  );
  write(
    "setup",
    {
      iid_null: "All 16 return streams are independent Gaussian noise.",
      one_edge: "The first candidate has a population Sharpe of 0.30 per period.",
      correlated_null: "All candidates share a common shock. Pairwise correlation is 0.6.",
      skewed_null: "Returns use centred, negatively skewed chi-square noise.",
    }[key],
  );
}
$("pools").onclick = (e) => {
  if (e.target.matches("button")) pool(+e.target.value);
};
$("scenario").onchange = scenario;
pool(64);
scenario();
