// Interface logic: which page is shown, and drawing it from data.js, which `python main.py serve` makes from the
// saved models' results (explain.json, dashboard.json). A new purchase is predicted by the server, with the same
// code as `python main.py client`. The animations live in effects.js.

const $ = (id) => document.getElementById(id);
const euro = (value) => "€" + Math.round(value).toLocaleString("en-GB");
const longDate = (date) => new Date(date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });

// Text from files and the server is shown as text, never read as HTML.
const safe = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---------- Readable factors ----------

const number = (v) => Math.round(v).toLocaleString("en-GB");
const days = (v) => `${number(v)} days`;
const ratio = (v) => `${v.toFixed(1)}×`;
const share = (v) => `${Math.round(100 * v)}%`;
const yesNo = (v) => (v ? "yes" : "no");
const text = (v) => String(v);

// Each model input: what to call it, and how to show its value.
const LABELS = {
  prior_purchase_count: ["Earlier purchases", number],
  prior_total_spend: ["Spent before, in total", euro],
  prior_max_purchase_value: ["Largest earlier purchase", euro],
  prior_min_purchase_value: ["Smallest earlier purchase", euro],
  prior_std_purchase_value: ["Spread of earlier purchase amounts", euro],
  prior_mean_gap_days: ["Usual gap between purchases", days],
  prior_std_gap_days: ["Spread of the gaps between purchases", days],
  days_since_previous_purchase: ["Days since the previous purchase", number],
  customer_tenure_days: ["Days as a customer", number],
  purchase_count_30d: ["Purchases in the last 30 days", number],
  purchase_count_90d: ["Purchases in the last 90 days", number],
  purchase_count_180d: ["Purchases in the last 180 days", number],
  purchase_count_365d: ["Purchases in the last 12 months", number],
  spend_30d: ["Spent in the last 30 days", euro],
  spend_90d: ["Spent in the last 90 days", euro],
  spend_180d: ["Spent in the last 180 days", euro],
  spend_365d: ["Spent in the last 12 months", euro],
  recency_ratio: ["Gap since the previous purchase, against their usual gap", ratio],
  gap_regularity: ["How irregular their gaps are (spread / usual gap)", ratio],
  spend_per_tenure_day: ["Spend per day as a customer", euro],
  spend_90d_momentum: ["Last 90 days' spend minus the 90 days before", euro],
  count_trend_90d: ["Last 90 days' purchases minus the 90 days before", number],
  order_vs_usual: ["This order against their average order", ratio],
  discount_share: ["Discount on this order", share],
  month: ["Month of the purchase", number],
  window_has_august: ["Next 90 days include August", yesNo],
  window_has_december: ["Next 90 days include December", yesNo],
  "Total Bruto": ["This order before discounts", euro],
  "Total Desc_ Linha": ["Item discounts on this order", euro],
  "Total Desc_ Global": ["Order discount", euro],
  "Total Imp_": ["Tax on this order", euro],
  "Total Portes": ["Shipping on this order", euro],
  Custo: ["Cost of this order to us", euro],
  "N_ Detalhes": ["Lines on this order", number],
  invoice_count_current_purchase: ["Invoices for this order", number],
  commercial_zone: ["Zone", text],
  payment_type: ["Payment type", text],
  salesperson: ["Salesperson", text],
  transport_method: ["Delivery method", text],
  warehouse: ["Warehouse", text],
  document_series: ["Document series", text],
};

const featureName = (feature) => (LABELS[feature] || [feature])[0];

function factorText(feature, value) {
  if (feature === "everything else") return "All other factors together";
  const [name, show] = LABELS[feature] || [feature, text];
  return `${name}: ${value === null ? "not recorded" : show(value)}`;
}

// ---------- One prediction, as the page uses it ----------

// Adds what the pages read often to a result from the server or dashboard.json.
const prepare = (r) => ({ ...r, key: String(r.customer_id), name: `Customer ${r.customer_id}`,
  chance: Math.round(100 * r.probability) });

const CUSTOMER_LIST = CUSTOMERS.map(prepare);
const willReturn = (c) => c.decision === 1;
const isNew = (c) => !c.earlier_purchases;
const spentLastYear = (c) => c.spend_365d || 0;
const status = (c) => willReturn(c)
  ? '<span class="status"><span class="dot dot-return"></span>Expected to return</span>'
  : '<span class="status"><span class="dot dot-risk"></span>At risk</span>';
const customerLink = (c) => `<a href="#customer/${c.key}">${c.name}</a>`;
const SEGMENT_NAMES = { welcome: "Welcome", retain: "Retain", grow: "Grow", win_back: "Win back", nudge: "Nudge" };
const spendRange = (c) => `${euro(c.spend_range[0])} and ${euro(c.spend_range[1])}`;
const COVERAGE = Math.round(100 * GLOBAL.spend_interval.coverage);

// ---------- Small building blocks ----------

// columns: [heading, function that returns the cell, true if it is a number]
function table(rows, columns) {
  const head = columns.map(([name, , num]) => `<th${num ? ' class="num"' : ""}>${name}</th>`).join("");
  const body = rows.map((row) =>
    "<tr>" + columns.map(([, cell, num]) => `<td${num ? ' class="num"' : ""}>${cell(row)}</td>`).join("") + "</tr>").join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

const points = (value) => `${Math.round(value)}%`;

// The factors of one prediction, as bars to the right (raises it) or left (lowers it): the model's average, then
// one SHAP value per factor, adding up to the prediction. kind is "chance" (first model) or "spend" (second).
function explanation(c, kind = "chance") {
  const spend = kind === "spend";
  const factors = spend ? c.spend_factors : c.return_factors;
  if (!factors) return '<p class="why">No spend is forecast for this customer, because they may not return.</p>';
  const scale = spend ? 1 : 100;
  const show = spend ? euro : points;
  const start = scale * (spend ? c.spend_base : c.return_base);
  const largest = Math.max(...factors.map(([, , shap]) => Math.abs(shap)));
  const rows = factors.map(([feature, value, shap]) => `
    <div class="why-row shown" data-points="${scale * shap}">
      <span>${safe(factorText(feature, value))}</span>
      <span class="why-track"><span class="why-bar ${shap > 0 ? "up" : "down"}" style="width:${50 * Math.abs(shap) / largest}%"></span></span>
      <span class="num">${shap > 0 ? "+" : "−"}${spend ? euro(Math.abs(shap)) : (100 * Math.abs(shap)).toFixed(1) + " pts"}</span>
    </div>`).join("");
  return `<div class="why" data-kind="${kind}" data-start="${start}">
    <div class="why-row"><span>${spend ? "Average forecast spend" : "Average chance"}</span><span class="why-dirs"><span>Lowers it</span><span>Raises it</span></span><span class="num">${show(start)}</span></div>
    ${rows}
    <div class="why-row total"><span>${spend ? "Forecast spend, next 90 days" : "Chance of returning"}</span><span class="why-dirs"></span><span class="num"><span class="visually-hidden">${spend ? euro(c.spend) : c.chance + "%"}</span><span class="why-total" aria-hidden="true"></span></span></div>
  </div><button type="button" class="text-btn" data-replay>Play again</button>
  <p class="hint">Each factor is a SHAP value: how much it moved this prediction away from the average. They show
    what the model relies on, not what causes a customer to return.</p>`;
}

// Plays every explanation inside a container.
function playAll(container) {
  container.querySelectorAll(".why[data-kind]").forEach((why) => playExplanation(why, why.dataset.kind === "spend" ? euro : points));
}

// One hundred dots, as many filled as the chance.
function hundred(chance) {
  const dots = Array.from({ length: 100 }, (_, i) => `<i${i < chance ? ` class="on" style="--n:${i}"` : ""}></i>`).join("");
  return `<div class="hundred" role="img" aria-label="${chance} of 100">${dots}</div>`;
}

const tone = (c) => (willReturn(c) ? "tone-return" : "tone-risk");

const cautionNewCustomer = '<p class="caution">We know little about this customer. This is their first purchase, so read the forecast with care.</p>';

// The two answers for one purchase. fillKpis() then rolls the numbers in.
function kpis(c) {
  return `<div class="kpis">
    <div><div class="kpi-value" data-kpi="chance"></div><p class="kpi-label">chance of buying again within 90 days (the cut is ${Math.round(100 * c.threshold)}%)</p></div>
    <div>${c.spend === null
      ? '<p class="kpi-none">No spend forecast</p><p class="kpi-label">because they may not return</p>'
      : `<div class="kpi-value" data-kpi="spend"></div><p class="kpi-label">forecast spend in the next 90 days,
         ${Math.round(100 * c.range_coverage)}% likely between ${spendRange(c)}, as for past forecasts this size</p>`}</div>
    ${hundred(c.chance)}
  </div>`;
}

function fillKpis(container, c) {
  odometer(container.querySelector('[data-kpi="chance"]'), c.chance + "%");
  if (c.spend !== null) odometer(container.querySelector('[data-kpi="spend"]'), euro(c.spend));
}

// The segment, its action and the extra advice, as a short plan.
function actionPlan(c) {
  const value = c.expected_value === null ? ""
    : `<p class="hint">Expected value of the next 90 days (chance × spend): <strong>${euro(c.expected_value)}</strong>.</p>`;
  return `<div class="plan"><h2>Suggested action: ${SEGMENT_NAMES[c.segment]}</h2><p>${safe(c.action)}</p>
    ${c.advice ? `<p>${safe(c.advice)}</p>` : ""}${value}</div>`;
}

// The customer's history as the purchase row records it.
function history(c) {
  if (isNew(c)) return "This is their first purchase, so there is no buying history yet.";
  const parts = [`${number(c.earlier_purchases)} earlier purchases`];
  if (c.usual_gap_days !== null) parts.push(`usually one every ${days(c.usual_gap_days)}`);
  if (c.days_since_previous !== null) parts.push(`the previous one ${days(c.days_since_previous)} before this purchase`);
  const year = c.spend_365d === null ? "" : ` They spent ${euro(c.spend_365d)} in the 12 months before it.`;
  return parts.join(", ") + "." + year;
}

// ---------- Page 1: overview ----------

function filteredCustomers() {
  const zone = $("filter-zone").value, sales = $("filter-sales").value;
  return CUSTOMER_LIST.filter((c) => (!zone || c.zone === zone) && (!sales || c.salesperson === sales));
}

function renderOverview() {
  const customers = filteredCustomers();
  const returning = customers.filter(willReturn).sort((a, b) => b.spend - a.spend);
  const atRisk = customers.filter((c) => !willReturn(c)).sort((a, b) => spentLastYear(b) - spentLastYear(a));
  const none = '<p class="hint">Nobody in this selection.</p>';

  $("statement").hidden = !customers.length;
  $("statement-empty").hidden = customers.length > 0;
  odometer($("n-return"), String(returning.length));
  odometer($("n-total"), String(customers.length));
  odometer($("n-spend"), euro(returning.reduce((sum, c) => sum + c.spend, 0)));
  $("clear-filters").hidden = !$("filter-zone").value && !$("filter-sales").value;

  filterMap(customers);
  // Name with a thin bar that compares this customer with the first of the list.
  const withBar = (list, value, kind) => (c) =>
    `${customerLink(c)}<span class="row-bar ${kind}" style="--w:${value(c) / (value(list[0]) || 1)};--n:${list.indexOf(c)}"></span>`;
  $("list-retain").innerHTML = returning.length ? table(returning.slice(0, 5), [
    ["Customer", withBar(returning, (c) => c.spend, "return")],
    ["Chance", (c) => c.chance + "%", true],
    ["Forecast spend", (c) => euro(c.spend), true]]) : none;
  $("list-winback").innerHTML = atRisk.length ? table(atRisk.slice(0, 5), [
    ["Customer", withBar(atRisk, spentLastYear, "risk")],
    ["Chance", (c) => c.chance + "%", true],
    ["Spent in 12 months", (c) => euro(spentLastYear(c)), true]]) : none;
}

// Every customer as a mark: chance of returning (across) by spend in the 12 months before the purchase (up).
// The spend axis uses a square root so that small customers do not pile up at the bottom.
// Drawn once, with every mark waiting on the dividing line; see openMap().
function drawMap() {
  const W = 1116, H = 380, left = 60, right = 12, top = 34, bottom = 46;
  const maxSpend = Math.max(...CUSTOMER_LIST.map(spentLastYear));
  const cut = 100 * GLOBAL.threshold;
  const x = (chance) => left + (W - left - right) * chance / 100;
  const y = (spend) => H - bottom - (H - top - bottom) * Math.sqrt(spend / maxSpend);

  const spendLines = [2000, 10000, 25000, 50000, 100000].filter((s) => s < maxSpend).map((s) =>
    `<line class="gridline" x1="${left}" x2="${W - right}" y1="${y(s)}" y2="${y(s)}"/>
     <text x="${left - 10}" y="${y(s) + 4}" text-anchor="end">${euro(s)}</text>`).join("");
  const chanceLabels = [0, 25, 50, 75, 100].map((p) =>
    `<text x="${x(p)}" y="${H - 24}" text-anchor="${p === 100 ? "end" : "middle"}">${p}%</text>`).join("");

  // Marks are drawn around 0,0 and moved into place by styles.css, using --x and --y.
  const marks = CUSTOMER_LIST.map((c, i) => {
    const shape = willReturn(c)
      ? '<circle class="mark return" r="9"/>'
      : '<rect class="mark risk" x="-7.5" y="-7.5" width="15" height="15" transform="rotate(45)"/>';
    return `<a href="#customer/${c.key}" data-tip="${c.key}" style="--x:${x(100 * c.probability)}px;--y:${y(spentLastYear(c))}px;--i:${i}"
      aria-label="${c.name}, ${c.chance}% chance of returning"><circle r="16" fill="transparent"/>${shape}</a>`;
  }).join("");

  $("map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Customers by chance of returning and spend" style="--cut:${x(cut)}px">
    ${spendLines}
    <line class="gridline" x1="${left}" x2="${W - right}" y1="${H - bottom}" y2="${H - bottom}"/>
    <line class="cut" x1="${x(cut)}" x2="${x(cut)}" y1="${top - 14}" y2="${H - bottom}"/>
    <text class="strong" x="${x(cut) - 12}" y="${top - 12}" text-anchor="end">At risk</text>
    <text class="strong" x="${x(cut) + 12}" y="${top - 12}">Expected to return</text>
    ${chanceLabels}
    <text x="${(left + W - right) / 2}" y="${H - 4}" text-anchor="middle">Chance of buying again in the next 90 days</text>
    <text x="0" y="${top - 12}">Spent in 12 months</text>
    ${marks}</svg>`;
}

// The first time the map is seen, customers leave the dividing line and sort themselves to each side.
function openMap() {
  setTimeout(() => $("map").classList.remove("waiting"), calm.matches ? 0 : 350);
}

// Filtering shrinks the customers that are left out; the others stay where they are.
function filterMap(customers) {
  const visible = new Set(customers.map((c) => c.key));
  document.querySelectorAll("#map a").forEach((mark) => mark.classList.toggle("out", !visible.has(mark.dataset.tip)));
}

function showTooltip(event) {
  const mark = event.target.closest("[data-tip]");
  $("tooltip").hidden = !mark;
  if (!mark) return;
  const c = CUSTOMER_LIST.find((one) => one.key === mark.dataset.tip);
  $("tooltip").innerHTML = `<strong>${c.name}</strong><br>${c.chance}% chance of returning<br>${euro(spentLastYear(c))} in the 12 months before`;
  const box = mark.getBoundingClientRect();
  $("tooltip").style.left = Math.min(box.right + 6, window.innerWidth - 250) + "px";
  $("tooltip").style.top = box.top - 10 + "px";
}

// The customers on screen, as a CSV file for a spreadsheet.
function exportList() {
  const columns = ["customer_id", "ID", "date", "zone", "salesperson", "probability", "decision", "spend",
    "spend_low", "spend_high", "expected_value", "segment"];
  const cell = (value) => (value === null || value === undefined ? "" : `"${String(value).replace(/"/g, '""')}"`);
  const money = (value) => (value === null || value === undefined ? null : value.toFixed(2));
  const lines = filteredCustomers().map((c) => [c.customer_id, c.id, c.date, c.zone, c.salesperson,
    c.probability.toFixed(3), c.decision, money(c.spend), money(c.spend_range && c.spend_range[0]),
    money(c.spend_range && c.spend_range[1]), money(c.expected_value), c.segment].map(cell).join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([[columns.join(","), ...lines].join("\n")], { type: "text/csv" }));
  link.download = "customers.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

// ---------- Page 2: customers ----------

function renderCustomers(show = "all") {
  const rows = CUSTOMER_LIST.filter((c) => show === "all" || willReturn(c) === (show === "return"))
    .sort((a, b) => b.probability - a.probability);
  $("customer-table").innerHTML = table(rows, [
    ["Customer", customerLink],
    ["Forecast", status],
    ["Chance", (c) => c.chance + "%", true],
    ["Forecast spend", (c) => c.spend === null ? "Not forecast" : euro(c.spend), true],
    ["Action", (c) => SEGMENT_NAMES[c.segment]],
    ["Purchase", (c) => longDate(c.date), true]]);
}

function renderCustomer(key) {
  const c = CUSTOMER_LIST.find((one) => one.key === key);
  if (!c) { location.hash = "#customers"; return; }
  $("page-customer").innerHTML = `
    <div class="hero">
      <div>
        <a class="back" href="#customers">All customers</a>
        <h1 class="customer-name" data-id="${c.key}">${c.name}</h1>
        <p class="hint">Purchase ${c.id} on ${longDate(c.date)} for ${c.amount === null ? "an unknown amount" : euro(c.amount)}. ${safe(c.zone)}, ${safe(c.salesperson)}</p>
      </div>
      ${kpis(c)}
      <p class="next-step">${willReturn(c) ? "Expected to return." : "At risk of not returning."} Suggested action: ${SEGMENT_NAMES[c.segment]}.</p>
    </div>
    <div class="content">
    ${isNew(c) ? cautionNewCustomer : ""}
    <div class="sheet">
      <h2>Buying history</h2>
      <p class="hint">${history(c)}</p>
      ${actionPlan(c)}
    </div>
    <div class="toolbar">
      <button type="button" class="btn-main" data-toggle="why" aria-expanded="false">Why this forecast?</button>
      <span></span>
      <button type="button" class="text-btn" id="print-sheet">Print customer sheet</button>
    </div>
    <div id="panel-why" class="sheet" hidden>
      <div class="tabs" role="group" aria-label="Explain">
        <button type="button" data-explain="chance" aria-pressed="true">Chance of returning</button>
        <button type="button" data-explain="spend" aria-pressed="false">Forecast spend</button>
      </div>
      <div id="why-body">${explanation(c)}</div>
    </div>
    </div>`;
}

// ---------- Page 3: new purchase ----------

let entryMode = "existing";

// Forecasts the person has made. They live only in this browser: deleting one never touches company data.
let savedForecasts = readSaved("forecasts", []).filter((f) => f.result);   // older mock-up entries had no result

function emptyResult() {
  delete $("new-result").dataset.id;
  $("new-result").className = "sheet";
  $("new-result").innerHTML = '<p class="hint">Will they buy again, and how much will they spend? Pick a customer and fill in the purchase, or upload a one-row CSV, and select Predict.</p>';
}

function setMode(mode) {
  entryMode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  document.querySelectorAll("[data-for]").forEach((part) => { part.hidden = !part.dataset.for.split(" ").includes(mode); });
  $("form-error").hidden = true;
  emptyResult();
}

function formProblem() {
  if (entryMode === "file") return $("f-file").files.length ? "" : "Choose a CSV file first.";
  if (!$("f-customer").value) return "Choose a customer, or upload a CSV for a new one.";
  if (!$("f-date").value) return "Enter the purchase date.";
  if (!$("f-gross").value) return "Enter the total before discounts.";
  return "";
}

// The form as one purchase row, with the column names of test.csv. Empty fields are left out: the server fills
// them from the customer's history, or the pipeline imputes them.
function formPurchase() {
  const fields = { "Total Bruto": "f-gross", "N_ Detalhes": "f-items", "Total Desc_ Linha": "f-discount",
    "Total Portes": "f-shipping", "Total Imp_": "f-tax", Custo: "f-cost" };
  const purchase = { customer_id: Number($("f-customer").value), purchase_date: $("f-date").value, "Total Desc_ Global": 0 };
  Object.entries(fields).forEach(([column, id]) => { if ($(id).value !== "") purchase[column] = Number($(id).value); });
  document.querySelectorAll("select[data-column]").forEach((s) => { if (s.value) purchase[s.dataset.column] = s.value; });
  return purchase;
}

// Sends the purchase to the server and returns its prediction, or throws the server's message.
async function predictPurchase() {
  const body = entryMode === "file" ? { csv: await $("f-file").files[0].text() } : { purchase: formPurchase() };
  const response = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

function showForecast(forecast) {
  const c = prepare(forecast.result);
  const result = $("new-result");
  const notes = c.notes.map((note) => `<p class="hint">${safe(note)}</p>`).join("");
  result.className = "sheet";
  result.innerHTML = `<div class="result-top ${tone(c)}"><h2>${safe(forecast.name)}</h2>${kpis(c)}</div>
    ${c.kind === "new" ? cautionNewCustomer : ""}${notes}
    ${actionPlan(c)}
    <div><h2>Why this chance?</h2>${explanation(c)}</div>
    ${c.spend === null ? "" : `<div><h2>Why this spend?</h2>${explanation(c, "spend")}</div>`}`;
  fillKpis(result, c);
  playAll(result);
}

function historyRow(forecast, isFresh) {
  const c = prepare(forecast.result);
  const when = new Date(forecast.savedAt).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  return `<li class="history-item${isFresh ? " saved" : ""}" data-id="${forecast.id}"><div class="history-clip"><div class="history-row">
    <button type="button" class="history-open" data-open="${forecast.id}">${safe(forecast.name)}</button>
    <span class="history-when">${when}</span>
    ${status(c)}<span class="num">${c.spend === null ? "No spend forecast" : euro(c.spend)}</span>
    <button type="button" class="hold" data-hold="${forecast.id}" aria-label="Hold to delete ${safe(forecast.name)}"><span>Hold to delete</span></button>
  </div></div></li>`;
}

function renderHistory(freshId) {
  $("history").innerHTML = savedForecasts.map((f) => historyRow(f, f.id === freshId)).join("");
  updateHistoryText();
}

function updateHistoryText() {
  $("clear-history").hidden = savedForecasts.length < 2;
  $("history-hint").textContent = savedForecasts.length
    ? "Deleting removes a forecast from this list only. Company data stays as it is."
    : "Every forecast you make is kept here, in this browser.";
}

// Rows fold away first, then leave the page.
function deleteForecasts(button) {
  const all = button.dataset.hold === "all";
  const rows = [...document.querySelectorAll(".history-item")].filter((row) => all || row.dataset.id === button.dataset.hold);
  const ids = rows.map((row) => row.dataset.id);
  const gone = savedForecasts.filter((f) => ids.includes(String(f.id)));
  if (!gone.length) return;
  savedForecasts = savedForecasts.filter((f) => !ids.includes(String(f.id)));
  writeSaved("forecasts", savedForecasts);

  const neighbour = rows[0].nextElementSibling || rows[0].previousElementSibling;
  const nextFocus = !all && neighbour ? neighbour.querySelector(".hold") : $("predict");
  nextFocus.focus({ preventScroll: true });   // keyboard users keep their place
  rows.forEach((row) => row.classList.add("removing"));
  setTimeout(() => rows.forEach((row) => row.remove()), 350);
  updateHistoryText();
  if (ids.includes($("new-result").dataset.id)) emptyResult();
  showToast(all ? `${gone.length} forecasts deleted` : `Deleted ${gone[0].name.slice(0, 24)}`);
}

// ---------- Page 4: what the models rely on overall ----------

const MODEL_TEXT = {
  classification: ["What moves the chance of returning", (v) => (100 * v).toFixed(1) + " pts",
    "Average size of each input's SHAP value over the training purchases, in points out of 100 of the chance."],
  regression: ["What moves the forecast spend", euro,
    "Average size of each input's SHAP value over the training purchases that returned, in euros of spend."],
};

// Higher values of a numeric input raise or lower the prediction (correlation of the value with its SHAP value).
function direction(d, task) {
  if (d === null) return "No single direction (a category, or no clear trend).";
  const what = task === "classification" ? "the chance" : "the spend";
  if (d > 0.3) return `Higher values raise ${what}.`;
  if (d < -0.3) return `Higher values lower ${what}.`;
  return "Mixed: its effect depends on the other inputs.";
}

function renderDrivers(task = "classification") {
  const [title, show, hint] = MODEL_TEXT[task];
  const top = GLOBAL.models[task].importance.slice(0, 10);
  const largest = top[0].mean_abs_shap;
  $("driver-title").textContent = title;
  $("driver-hint").textContent = hint;
  $("driver-list").innerHTML = top.map((d, i) => `
    <div class="driver">
      <div><strong>${safe(featureName(d.feature))}</strong><p class="hint">${direction(d.direction, task)}</p></div>
      <div><div class="driver-bar" style="width:${100 * d.mean_abs_shap / largest}%;--i:${i}"></div></div>
      <div class="num">${show(d.mean_abs_shap)}</div>
    </div>`).join("");
}

// Out-of-fold chance against how often those customers really returned: on the diagonal, "60%" means 6 in 10.
function drawCalibration() {
  const cal = GLOBAL.calibration, W = 360, H = 300, pad = 40;
  const x = (p) => pad + (W - pad - 10) * p, y = (p) => H - pad - (H - pad - 10) * p;
  const dots = cal.bins.map((b, i) => `<circle class="mark return" r="${3 + 6 * Math.sqrt(cal.rows_per_bin[i] / Math.max(...cal.rows_per_bin))}"
      cx="${x(b.predicted)}" cy="${y(b.returned)}"><title>Predicted ${points(100 * b.predicted)}, returned ${points(100 * b.returned)} (${cal.rows_per_bin[i]} purchases)</title></circle>`).join("");
  const ticks = [0, 0.5, 1].map((p) => `<text x="${x(p)}" y="${H - pad + 18}" text-anchor="${p === 1 ? "end" : "middle"}">${p * 100}%</text>
      <text x="${pad - 8}" y="${y(p) + 4}" text-anchor="end">${p * 100}%</text>`).join("");
  $("calibration").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted chance against how often customers returned">
    <line class="gridline" x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke-dasharray="4 4"/>
    <line class="gridline" x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(0)}"/>
    <line class="gridline" x1="${x(0)}" y1="${y(0)}" x2="${x(0)}" y2="${y(1)}"/>
    ${ticks}${dots}
    <text x="${(x(0) + x(1)) / 2}" y="${H - 4}" text-anchor="middle">Predicted chance</text>
    <text x="${x(0) + 6}" y="${y(1) + 4}">Share that returned</text></svg>`;
  $("calibration-text").innerHTML = `Brier score ${cal.brier.toFixed(3)} (0 is perfect), against
    ${(cal.by_year.reduce((s, b) => s + b.brier_base_rate, 0) / cal.by_year.length).toFixed(3)} for always predicting the
    return rate. Out-of-fold predictions from the time-ordered validation, so the model never saw these purchases.` +
    table(cal.by_year, [["Validation year", (b) => b.year], ["Brier", (b) => b.brier.toFixed(3), true],
      ["Always the return rate", (b) => b.brier_base_rate.toFixed(3), true]]);
}

function drawInterval() {
  const s = GLOBAL.spend_interval;
  $("interval").innerHTML = `<p>Every spend forecast comes with a range of ± ${euro(s.halfwidth)}, the size of
    ${COVERAGE}% of the model's past errors on purchases it had not seen (split-conformal interval). Each year
    below gets a range from the earlier years only; the share of real spends that fell inside should be close to
    ${COVERAGE}%.</p>` + table(s.by_year, [["Validation year", (b) => b.year], ["Range", (b) => "± " + euro(b.halfwidth), true],
      ["Inside the range", (b) => points(100 * b.coverage), true], ["Purchases", (b) => b.rows, true]]) +
    `<h3>By size of the forecast</h3><p class="hint">The same width for everyone: too wide for small forecasts, too
    narrow for the largest ones, whose real spend often goes beyond the range.</p>` +
    table(s.by_size, [["Forecast spend", (b) => `${euro(b.forecast_from)} to ${euro(b.forecast_to)}`],
      ["Inside the range", (b) => points(100 * b.coverage), true], ["Spent more", (b) => points(100 * b.above), true]]);
}

// ---------- Navigation and events ----------

// The address decides the page (#overview, #customer/438652, ...), so the browser's Back button works.
function showPage() {
  const [name, id] = (location.hash.slice(1) || "overview").split("/");
  const page = $("page-" + name) ? name : "overview";
  if (page === "customer") renderCustomer(id);
  const shown = page === "customer" && CUSTOMER_LIST.find((c) => c.key === id);
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + page));
  document.body.className = shown ? tone(shown) : "tone-company";
  document.querySelectorAll("[data-nav]").forEach((link) => {
    const current = link.dataset.nav === page || (page === "customer" && link.dataset.nav === "customers");
    if (current) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  });
  if (shown) fillKpis($("page-customer"), shown);   // after the page is visible, so the numbers roll
  if (page === "new") placeSlider();
  placeNavLine();
  $("tooltip").hidden = true;
  window.scrollTo(0, 0);
}

// The line under the menu slides to the current page.
function placeNavLine() {
  const link = document.querySelector("[data-nav][aria-current]"), line = $("nav-line");
  line.style.transform = `translate(${link.offsetLeft}px, ${link.offsetTop + link.offsetHeight}px)`;
  line.style.width = link.offsetWidth + "px";
}

// Where the last customer link was clicked: the next page grows from there.
let clicked = null;
document.addEventListener("click", (event) => {
  const link = event.target.closest('a[href^="#customer/"]');
  clicked = link && { link, x: event.clientX, y: event.clientY };
}, true);

const visibleLink = (id) => [...document.querySelectorAll(`.page.active td a[href="#customer/${id}"]`)][0];
const setMorph = (element, on) => { if (element) element.style.viewTransitionName = on ? "customer" : ""; };

// From the map, the customer opens as a circle around the mark. From a list, the name itself travels to the
// top of the new page, and travels back when the person returns to the list.
function changePage() {
  if (!canMove()) { showPage(); return; }
  const from = clicked;
  clicked = null;
  if (from && from.link.closest("#map") && from.x) {
    document.documentElement.style.setProperty("--open-x", from.x + "px");
    document.documentElement.style.setProperty("--open-y", from.y + "px");
    moveTo("open", showPage);
    return;
  }
  const openTitle = document.querySelector("#page-customer.active .customer-name");
  const source = from && !from.link.closest("#map") ? from.link : openTitle;
  let target = null;
  setMorph(source, true);
  moveTo("page", () => {
    const leftId = openTitle && openTitle.dataset.id;
    setMorph(source, false);
    showPage();
    target = from ? document.querySelector("#page-customer.active .customer-name") : leftId && visibleLink(leftId);
    if (source) setMorph(target, true);
  }).finally(() => setMorph(target, false));
}

function fillOptions() {
  const unique = (key) => [...new Set(CUSTOMER_LIST.map((c) => c[key]).filter(Boolean))].sort();
  const options = (values) => values.map((v) => `<option>${safe(v)}</option>`).join("");
  $("filter-zone").insertAdjacentHTML("beforeend", options(unique("zone")));
  $("filter-sales").insertAdjacentHTML("beforeend", options(unique("salesperson")));
  $("customer-options").innerHTML = CUSTOMER_LIST.map((c) => `<option value="${c.key}"></option>`).join("");
  $("f-customer").insertAdjacentHTML("beforeend",
    PICKER.customers.map((c) => `<option value="${c.id}">Customer ${c.id}</option>`).join(""));
  document.querySelectorAll("select[data-column]").forEach((s) => s.insertAdjacentHTML("beforeend", options(PICKER.options[s.dataset.column])));
  $("f-date").value = TODAY;
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.open) {
    const forecast = savedForecasts.find((f) => String(f.id) === button.dataset.open);
    if (forecast) {
      showForecast(forecast);
      $("new-result").dataset.id = forecast.id;
      $("new-result").scrollIntoView({ block: "nearest" });
    }
  }
  if (button.dataset.mode) setMode(button.dataset.mode);
  if (button.id === "print-sheet") window.print();
  if (button.id === "export-list") exportList();
  if (button.dataset.show) {
    document.querySelectorAll("[data-show]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    renderCustomers(button.dataset.show);
  }
  if (button.dataset.model) {
    document.querySelectorAll("[data-model]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    renderDrivers(button.dataset.model);
  }
  if (button.dataset.explain) {
    document.querySelectorAll("[data-explain]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    const c = CUSTOMER_LIST.find((one) => one.key === $("page-customer").querySelector(".customer-name").dataset.id);
    $("why-body").innerHTML = explanation(c, button.dataset.explain);
    playAll($("why-body"));
  }
  if ("replay" in button.dataset) playAll(button.parentElement);
  if (button.dataset.toggle) {
    const panel = $("panel-" + button.dataset.toggle);
    panel.hidden = !panel.hidden;
    button.setAttribute("aria-expanded", !panel.hidden);
    if (!panel.hidden) {
      panel.scrollIntoView({ block: "nearest", behavior: calm.matches ? "auto" : "smooth" });
      playAll(panel);
    }
  }
});

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const typed = $("search").value.trim().toLowerCase().replace("customer", "").trim();
  const found = typed && CUSTOMER_LIST.find((c) => c.key.includes(typed));
  if (!found) { showToast("No customer in test.csv with that number"); return; }
  $("search").value = "";
  location.hash = "#customer/" + found.key;
});

$("filters").addEventListener("change", renderOverview);
$("filters").addEventListener("reset", () => setTimeout(renderOverview));
$("map").addEventListener("mouseover", showTooltip);
$("map").addEventListener("focusin", showTooltip);
$("map").addEventListener("mouseleave", () => { $("tooltip").hidden = true; });
$("map").addEventListener("focusout", () => { $("tooltip").hidden = true; });

$("f-customer").addEventListener("change", () => {
  const c = PICKER.customers.find((one) => String(one.id) === $("f-customer").value);
  $("f-history").textContent = c
    ? `${c.purchases} purchases in the training data, the latest on ${longDate(c.last)}. Their history is filled in from these; the purchase must be dated after it.`
    : "Their purchase history is filled in for you.";
});

let savedTimer = null;
$("purchase-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const problem = formProblem();
  const fail = (message) => {
    $("form-error").textContent = message;
    $("form-error").hidden = !message;
  };
  fail(problem);
  if (problem) { emptyResult(); return; }

  $("predict").disabled = true;
  try {
    const result = await predictPurchase();
    const name = entryMode === "file" ? $("f-file").files[0].name : `Customer ${result.customer_id}, ${longDate(result.date)}`;
    const forecast = { id: Date.now(), savedAt: new Date().toISOString(), name, result };
    savedForecasts = [forecast, ...savedForecasts];
    writeSaved("forecasts", savedForecasts);
    showForecast(forecast);
    $("new-result").dataset.id = forecast.id;
    renderHistory(forecast.id);
    pulse($("predict"));
    $("saved-text").textContent = "Saved";
    clearTimeout(savedTimer);
    savedTimer = setTimeout(() => { $("saved-text").textContent = ""; }, 2500);
  } catch (error) {
    fail(error.message || "The server did not answer. Is `python main.py serve` still running?");
    emptyResult();
  } finally {
    $("predict").disabled = false;
  }
});

// The slider and the number box show the same total. The box also takes amounts above the slider's range.
const placeSlider = enableTiltSlider($("f-slider"), $("slider-value"), euro);
$("f-slider").addEventListener("input", () => { $("f-gross").value = $("f-slider").value; });
$("f-gross").addEventListener("input", () => {
  $("f-slider").value = $("f-gross").value || 0;
  placeSlider();
  $("slider-value").textContent = euro($("f-gross").value || 0);
});

enableRubber($("f-slider"), $("slider"), (past) => { $("limit-hint").hidden = !past; });
enableMagnet($("magnet"), $("predict"));
enableHold(deleteForecasts);

fillOptions();
drawMap();
renderOverview();
renderCustomers();
renderDrivers();
drawCalibration();
drawInterval();
renderHistory();
emptyResult();
$("map").addEventListener("seen", openMap);
watch(document);
window.addEventListener("hashchange", changePage);
window.addEventListener("resize", placeNavLine);
showPage();
document.fonts.ready.then(placeNavLine);   // the line is measured again once the font has loaded
