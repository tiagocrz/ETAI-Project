// Interface logic for the mock-up: which page is shown, and drawing it from sample_data.js.
// The animations live in effects.js.
// Nothing here predicts anything. Buttons marked data-todo are waiting for the Python pipeline.

const $ = (id) => document.getElementById(id);
const euro = (value) => "€" + Math.round(value).toLocaleString("en-GB");
const DAY = 24 * 60 * 60 * 1000;
const daysBetween = (a, b) => Math.round((new Date(b) - new Date(a)) / DAY);
const addDays = (date, n) => new Date(new Date(date).getTime() + n * DAY).toISOString().slice(0, 10);
const longDate = (date) => new Date(date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
const shortDate = (date) => new Date(date).toLocaleDateString("en-GB", { day: "numeric", month: "short" });

// Names typed by a person are shown as text, never read as HTML.
const safe = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---------- Facts about one customer ----------

const willReturn = (c) => c.chance >= RETURN_CUT;
const isNew = (c) => c.usualGapDays === null;
const spentLastYear = (c) => c.purchases.reduce((sum, [, amount]) => sum + amount, 0);
const daysSinceLast = (c) => daysBetween(c.purchases.at(-1)[0], TODAY);
const status = (c) => willReturn(c)
  ? '<span class="status"><span class="dot dot-return"></span>Expected to return</span>'
  : '<span class="status"><span class="dot dot-risk"></span>At risk</span>';
const customerLink = (c) => `<a href="#customer/${c.id}">${c.name}</a>`;

function suggestedAction(c) {
  if (isNew(c)) return "Follow up on the first order and introduce their salesperson.";
  if (!willReturn(c)) return "Contact them with a win-back offer.";
  if (daysSinceLast(c) > 1.3 * c.usualGapDays) return "Call them. They are later than usual.";
  return "Keep regular contact through their salesperson.";
}

// ---------- Small building blocks ----------

// columns: [heading, function that returns the cell, true if it is a number]
function table(rows, columns) {
  const head = columns.map(([name, , num]) => `<th${num ? ' class="num"' : ""}>${name}</th>`).join("");
  const body = rows.map((row) =>
    "<tr>" + columns.map(([, cell, num]) => `<td${num ? ' class="num"' : ""}>${cell(row)}</td>`).join("") + "</tr>").join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

// The factors of one forecast, as bars to the right (raises it) or left (lowers it).
// kind is "chance" (first model) or "spend" (second model).
function explanation(c, kind = "chance") {
  const spend = kind === "spend";
  const factors = spend ? c.spendFactors : c.factors;
  if (!factors) return '<p class="why">No spend is forecast for this customer, because they may not return.</p>';
  const show = spend ? euro : String;
  const largest = Math.max(...factors.map(([, points]) => Math.abs(points)));
  const rows = factors.map(([text, points]) => `
    <div class="why-row shown" data-points="${points}">
      <span>${text}</span>
      <span class="why-track"><span class="why-bar ${points > 0 ? "up" : "down"}" style="width:${50 * Math.abs(points) / largest}%"></span></span>
      <span class="num">${points > 0 ? "+" : "−"}${show(Math.abs(points))}</span>
    </div>`).join("");
  return `<div class="why" data-kind="${kind}" data-start="${spend ? AVERAGE_SPEND : AVERAGE_CHANCE}">
    <div class="why-row"><span>${spend ? "Average returning customer" : "Average purchase"}</span><span class="why-dirs"><span>Lowers it</span><span>Raises it</span></span><span class="num">${show(spend ? AVERAGE_SPEND : AVERAGE_CHANCE)}</span></div>
    ${rows}
    <div class="why-row total"><span>${spend ? "Forecast spend, next 90 days" : "Chance of returning, out of 100"}</span><span class="why-dirs"></span><span class="num"><span class="visually-hidden">${show(spend ? c.spend : c.chance)}</span><span class="why-total" aria-hidden="true"></span></span></div>
  </div><button type="button" class="text-btn" data-replay>Play again</button>`;
}

// Plays every explanation inside a container.
function playAll(container) {
  container.querySelectorAll(".why[data-kind]").forEach((why) => playExplanation(why, why.dataset.kind === "spend" ? euro : String));
}

// One hundred dots, as many filled as the chance.
function hundred(chance) {
  const dots = Array.from({ length: 100 }, (_, i) => `<i${i < chance ? ` class="on" style="--n:${i}"` : ""}></i>`).join("");
  return `<div class="hundred" role="img" aria-label="${chance} of 100">${dots}</div>`;
}

const tone = (c) => (willReturn(c) ? "tone-return" : "tone-risk");

const cautionNewCustomer = '<p class="caution">We know little about this customer. This is their first purchase, so read the forecast with care.</p>';

// ---------- Page 1: overview ----------

function filteredCustomers() {
  const zone = $("filter-zone").value, sales = $("filter-sales").value;
  return CUSTOMERS.filter((c) => (!zone || c.zone === zone) && (!sales || c.salesperson === sales));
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
    `${customerLink(c)}<span class="row-bar ${kind}" style="--w:${value(c) / value(list[0])};--n:${list.indexOf(c)}"></span>`;
  $("list-retain").innerHTML = returning.length ? table(returning.slice(0, 5), [
    ["Customer", withBar(returning, (c) => c.spend, "return")],
    ["Chance", (c) => c.chance + "%", true],
    ["Forecast spend", (c) => euro(c.spend), true]]) : none;
  $("list-winback").innerHTML = atRisk.length ? table(atRisk.slice(0, 5), [
    ["Customer", withBar(atRisk, spentLastYear, "risk")],
    ["Chance", (c) => c.chance + "%", true],
    ["Spent in 12 months", (c) => euro(spentLastYear(c)), true]]) : none;
}

// What all customers bought in each of the last 52 weeks.
function drawRhythm() {
  const weeks = Array(52).fill(0);
  CUSTOMERS.forEach((c) => c.purchases.forEach(([date, amount]) => {
    const week = 51 - Math.floor(daysBetween(date, TODAY) / 7);
    if (week >= 0) weeks[week] += amount;
  }));
  const largest = Math.max(...weeks);
  $("rhythm").innerHTML = weeks.map((amount, i) => `<i style="--h:${amount / largest};--n:${i}"></i>`).join("");
  const describe = (i) => {
    $("rhythm-text").textContent = i === null ? "What all customers bought, week by week, in the last 12 months"
      : `Week to ${longDate(addDays(TODAY, -7 * (51 - i)))}: ${euro(weeks[i])}`;
  };
  describe(null);
  enableWave($("rhythm"), describe);
}

// Every customer as a mark: chance of returning (across) by spend in the last 12 months (up).
// The spend axis uses a square root so that small customers do not pile up at the bottom.
// Drawn once, with every mark waiting on the dividing line; see openMap().
function drawMap() {
  const W = 1116, H = 380, left = 60, right = 12, top = 34, bottom = 46;
  const maxSpend = Math.max(...CUSTOMERS.map(spentLastYear));
  const x = (chance) => left + (W - left - right) * chance / 100;
  const y = (spend) => H - bottom - (H - top - bottom) * Math.sqrt(spend / maxSpend);

  const spendLines = [500, 2000, 5000, 10000, 20000].filter((s) => s < maxSpend).map((s) =>
    `<line class="gridline" x1="${left}" x2="${W - right}" y1="${y(s)}" y2="${y(s)}"/>
     <text x="${left - 10}" y="${y(s) + 4}" text-anchor="end">${euro(s)}</text>`).join("");
  const chanceLabels = [0, 25, 50, 75, 100].map((p) =>
    `<text x="${x(p)}" y="${H - 24}" text-anchor="${p === 100 ? "end" : "middle"}">${p}%</text>`).join("");

  // Marks are drawn around 0,0 and moved into place by styles.css, using --x and --y.
  const marks = CUSTOMERS.map((c, i) => {
    const shape = willReturn(c)
      ? '<circle class="mark return" r="9"/>'
      : '<rect class="mark risk" x="-7.5" y="-7.5" width="15" height="15" transform="rotate(45)"/>';
    return `<a href="#customer/${c.id}" data-tip="${c.id}" style="--x:${x(c.chance)}px;--y:${y(spentLastYear(c))}px;--i:${i}"
      aria-label="${c.name}, ${c.chance}% chance of returning"><circle r="16" fill="transparent"/>${shape}</a>`;
  }).join("");

  $("map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Customers by chance of returning and spend" style="--cut:${x(RETURN_CUT)}px">
    ${spendLines}
    <line class="gridline" x1="${left}" x2="${W - right}" y1="${H - bottom}" y2="${H - bottom}"/>
    <line class="cut" x1="${x(RETURN_CUT)}" x2="${x(RETURN_CUT)}" y1="${top - 14}" y2="${H - bottom}"/>
    <text class="strong" x="${x(RETURN_CUT) - 12}" y="${top - 12}" text-anchor="end">At risk</text>
    <text class="strong" x="${x(RETURN_CUT) + 12}" y="${top - 12}">Expected to return</text>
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
  const visible = new Set(customers.map((c) => c.id));
  document.querySelectorAll("#map a").forEach((mark) => mark.classList.toggle("out", !visible.has(mark.dataset.tip)));
}

function showTooltip(event) {
  const mark = event.target.closest("[data-tip]");
  $("tooltip").hidden = !mark;
  if (!mark) return;
  const c = CUSTOMERS.find((one) => one.id === mark.dataset.tip);
  $("tooltip").innerHTML = `<strong>${c.name}</strong><br>${c.chance}% chance of returning<br>${euro(spentLastYear(c))} in the last 12 months`;
  const box = mark.getBoundingClientRect();
  $("tooltip").style.left = Math.min(box.right + 6, window.innerWidth - 250) + "px";
  $("tooltip").style.top = box.top - 10 + "px";
}

// ---------- Page 2: customers ----------

function renderCustomers(show = "all") {
  const rows = CUSTOMERS.filter((c) => show === "all" || willReturn(c) === (show === "return"));
  $("customer-table").innerHTML = table(rows, [
    ["Customer", customerLink],
    ["Forecast", status],
    ["Chance", (c) => c.chance + "%", true],
    ["Forecast spend", (c) => c.spend === null ? "Not forecast" : euro(c.spend), true],
    ["Last purchase", (c) => `${daysSinceLast(c)} days ago`, true]]);
}

// The two answers for one customer. fillKpis() then rolls the numbers in.
function kpis(c) {
  return `<div class="kpis">
    <div><div class="kpi-value" data-kpi="chance"></div><p class="kpi-label">chance of buying again within 90 days</p></div>
    <div>${c.spend === null
      ? '<p class="kpi-none">No spend forecast</p><p class="kpi-label">because they may not return</p>'
      : '<div class="kpi-value" data-kpi="spend"></div><p class="kpi-label">forecast spend in the next 90 days</p>'}</div>
    ${hundred(c.chance)}
  </div>`;
}

function fillKpis(container, c) {
  odometer(container.querySelector('[data-kpi="chance"]'), c.chance + "%");
  if (c.spend !== null) odometer(container.querySelector('[data-kpi="spend"]'), euro(c.spend));
}

function renderCustomer(id) {
  const c = CUSTOMERS.find((one) => one.id === id);
  if (!c) { location.hash = "#customers"; return; }
  const history = [...c.purchases].reverse();
  $("page-customer").innerHTML = `
    <div class="hero">
      <div>
        <a class="back" href="#customers">All customers</a>
        <h1 class="customer-name" data-id="${c.id}">${c.name}</h1>
        <p class="hint">${c.id}, ${c.zone}, ${c.salesperson}</p>
      </div>
      ${kpis(c)}
      <p class="next-step">${willReturn(c) ? "Expected to return." : "At risk of not returning."} ${suggestedAction(c)}</p>
    </div>
    <div class="content">
    ${isNew(c) ? cautionNewCustomer : ""}
    <div class="sheet">
      <h2>Buying rhythm</h2>
      <p class="hint">${isNew(c) ? "Only one purchase so far, so there is no usual rhythm yet."
        : `Usually buys every ${c.usualGapDays} days. The last purchase was ${daysSinceLast(c)} days ago.`}</p>
      <div class="timeline" data-see>${timeline(c)}</div>
    </div>
    <div class="toolbar">
      <button type="button" class="btn-main" data-toggle="why" aria-expanded="false">Why this forecast?</button>
      <span></span>
      <button type="button" class="text-btn" data-toggle="history" aria-expanded="false">See purchases</button>
      <button type="button" class="text-btn" id="print-sheet">Print customer sheet</button>
    </div>
    <div id="panel-why" class="sheet" hidden>
      <div class="tabs" role="group" aria-label="Explain">
        <button type="button" data-explain="chance" data-customer="${c.id}" aria-pressed="true">Chance of returning</button>
        <button type="button" data-explain="spend" data-customer="${c.id}" aria-pressed="false">Forecast spend</button>
      </div>
      <div id="why-body">${explanation(c)}</div>
    </div>
    <div id="panel-history" class="sheet" hidden>
      <h2>Purchases in the last 12 months</h2>
      ${table(history, [["Date", ([date]) => longDate(date)], ["Amount", ([, amount]) => euro(amount), true]])}
    </div>
    </div>`;
  watch($("page-customer"));
}

// The last 12 months of purchases, today, and the 90 days the forecast covers.
function timeline(c) {
  const W = 1140, H = 210, base = 160, start = addDays(TODAY, -365), total = 365 + 90;
  const x = (date) => 10 + (W - 20) * daysBetween(start, date) / total;
  const largest = Math.max(...c.purchases.map(([, amount]) => amount));
  const bars = c.purchases.map(([date, amount]) => {
    const height = 12 + 88 * amount / largest;
    return `<rect class="purchase-bar" x="${x(date) - 3}" y="${base - height}" width="6" height="${height}" rx="2" style="--at:${daysBetween(start, date) / 365}"><title>${longDate(date)}: ${euro(amount)}</title></rect>`;
  }).join("");
  const end = addDays(TODAY, 90);

  // First "usual" date that is still ahead; nothing is drawn for customers already past it.
  let usual = "";
  const next = isNew(c) ? null : addDays(c.purchases.at(-1)[0], c.usualGapDays);
  if (next && next > TODAY && next < end) {
    const nearEnd = daysBetween(next, end) < 45;
    usual = `<g class="usual-date"><line class="usual" x1="${x(next)}" x2="${x(next)}" y1="66" y2="${base}"/>
      <text class="strong" x="${x(next) + (nearEnd ? -6 : 6)}" y="78" text-anchor="${nearEnd ? "end" : "start"}">Usual date, ${shortDate(next)}</text></g>`;
  } else if (next && next <= TODAY) {
    usual = `<text class="strong usual-date" x="${x(TODAY) + 12}" y="78">${next === TODAY ? "Due today" : "Was due " + shortDate(next)}</text>`;
  }

  const ticks = [365, 270, 180, 90].map((ago) => addDays(TODAY, -ago)).map((date, i) =>
    `<text x="${x(date)}" y="${base + 24}" text-anchor="${i ? "middle" : "start"}">${shortDate(date)}</text>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${c.purchases.length} purchases in the last 12 months, followed by the 90-day forecast period">
    <rect class="window" x="${x(TODAY)}" y="20" width="${x(end) - x(TODAY)}" height="${base - 20}"/>
    <line class="window-edge" x1="${x(TODAY)}" x2="${x(TODAY)}" y1="20" y2="${base}"/>
    <text class="strong" x="${x(TODAY) + 12}" y="42">Next 90 days</text>
    <line class="gridline" x1="10" x2="${W - 10}" y1="${base}" y2="${base}"/>
    ${bars}${usual}${ticks}
    <text class="strong" x="${x(TODAY)}" y="${base + 24}" text-anchor="middle">Today</text>
    <text x="${x(end)}" y="${base + 24}" text-anchor="end">${shortDate(end)}</text></svg>`;
}

// ---------- Page 3: new purchase ----------

let entryMode = "existing";

// Forecasts the person has made. They live only in this browser: deleting one never touches company data.
let savedForecasts = readSaved("forecasts", []);

function emptyResult() {
  delete $("new-result").dataset.id;
  $("new-result").className = "sheet";
  $("new-result").innerHTML = '<p class="hint">Will they buy again, and how much will they spend? Fill in the purchase and select Predict.</p>';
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
  if (entryMode === "existing" && !$("f-customer").value) return "Choose a customer, or switch to New customer.";
  if (entryMode === "new" && !$("f-name").value.trim()) return "Enter the customer's name, so you can find this forecast later.";
  if (!$("f-gross").value) return "Enter the total before discounts.";
  return "";
}

// Builds the forecast that is shown and saved. It returns a stored example, whatever was typed:
// this is the function to connect to the models.
function makeForecast() {
  const forecast = { id: Date.now(), savedAt: new Date().toISOString() };
  if (entryMode === "file") return { ...forecast, name: $("f-file").files[0].name, example: null };
  const c = entryMode === "new" ? CUSTOMERS.find(isNew) : CUSTOMERS.find((one) => one.id === $("f-customer").value);
  return { ...forecast, name: entryMode === "new" ? $("f-name").value.trim() : c.name, total: Number($("f-gross").value), example: c.id };
}

const exampleOf = (forecast) => CUSTOMERS.find((c) => c.id === forecast.example);

function showForecast(forecast) {
  const result = $("new-result");
  const note = '<p class="hint">Example result. It does not use the values you entered.</p>';
  const c = exampleOf(forecast);
  if (!c) {
    result.className = "sheet";
    result.innerHTML = `<h2>${safe(forecast.name)}</h2>` + table(CUSTOMERS.slice(0, 6), [
      ["Customer", (one) => one.name], ["Forecast", status],
      ["Spend", (one) => one.spend === null ? "Not forecast" : euro(one.spend), true]]) +
      `${note}<div><button type="button" class="text-btn" data-todo="Export results">Export results</button></div>`;
    return;
  }
  result.className = "sheet";
  result.innerHTML = `<div class="result-top ${tone(c)}"><h2>${safe(forecast.name)}</h2>${kpis(c)}</div>
    ${isNew(c) ? cautionNewCustomer : ""}
    <div><h2>Why this chance?</h2>${explanation(c)}</div>
    ${c.spend === null ? "" : `<div><h2>Why this spend?</h2>${explanation(c, "spend")}</div>`}
    ${note}`;
  fillKpis(result, c);
  playAll(result);
}

function historyRow(forecast, isFresh) {
  const c = exampleOf(forecast);
  const when = new Date(forecast.savedAt).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  return `<li class="history-item${isFresh ? " saved" : ""}" data-id="${forecast.id}"><div class="history-clip"><div class="history-row">
    <button type="button" class="history-open" data-open="${forecast.id}">${safe(forecast.name)}</button>
    <span class="history-when">${when}</span>
    ${c ? `${status(c)}<span class="num">${c.spend === null ? "No spend forecast" : euro(c.spend)}</span>` : "<span>Several purchases</span><span></span>"}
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
    : "Every forecast you make is kept here.";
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

// ---------- Page 4: general explanation ----------

function renderDrivers() {
  const largest = Math.max(...DRIVERS.map((d) => d.points));
  $("driver-list").innerHTML = DRIVERS.map((d, i) => `
    <div class="driver">
      <div><strong>${d.name}</strong><p class="hint">${d.effect}</p></div>
      <div><div class="driver-bar" style="width:${100 * d.points / largest}%;--i:${i}"></div></div>
      <div class="num">${d.points.toFixed(1)} points</div>
    </div>`).join("");
}

// ---------- Navigation and events ----------

// The address decides the page (#overview, #customer/EX-001, ...), so the browser's Back button works.
function showPage() {
  const [name, id] = (location.hash.slice(1) || "overview").split("/");
  const page = $("page-" + name) ? name : "overview";
  if (page === "customer") renderCustomer(id);
  const shown = page === "customer" && CUSTOMERS.find((c) => c.id === id);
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
  const unique = (key) => [...new Set(CUSTOMERS.map((c) => c[key]))].sort();
  const options = (values) => values.map((v) => `<option>${v}</option>`).join("");
  $("filter-zone").insertAdjacentHTML("beforeend", options(unique("zone")));
  $("filter-sales").insertAdjacentHTML("beforeend", options(unique("salesperson")));
  $("customer-options").innerHTML = CUSTOMERS.map((c) => `<option value="${c.id} ${c.name}"></option>`).join("");
  $("f-customer").insertAdjacentHTML("beforeend",
    CUSTOMERS.filter((c) => !isNew(c)).map((c) => `<option value="${c.id}">${c.id} ${c.name}</option>`).join(""));
  $("f-date").value = TODAY;
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.todo) showToast(`${button.dataset.todo} is not connected yet`);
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
  if (button.dataset.show) {
    document.querySelectorAll("[data-show]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    renderCustomers(button.dataset.show);
  }
  if (button.dataset.explain) {
    document.querySelectorAll("[data-explain]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    $("why-body").innerHTML = explanation(CUSTOMERS.find((c) => c.id === button.dataset.customer), button.dataset.explain);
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
  const text = $("search").value.trim().toLowerCase();
  const found = text && CUSTOMERS.find((c) => `${c.id} ${c.name}`.toLowerCase().includes(text));
  if (!found) { showToast("No customer found with that name"); return; }
  $("search").value = "";
  location.hash = "#customer/" + found.id;
});

$("filters").addEventListener("change", renderOverview);
$("filters").addEventListener("reset", () => setTimeout(renderOverview));
$("map").addEventListener("mouseover", showTooltip);
$("map").addEventListener("focusin", showTooltip);
$("map").addEventListener("mouseleave", () => { $("tooltip").hidden = true; });
$("map").addEventListener("focusout", () => { $("tooltip").hidden = true; });

$("f-customer").addEventListener("change", () => {
  const c = CUSTOMERS.find((one) => one.id === $("f-customer").value);
  $("f-history").textContent = c
    ? `${c.purchases.length} purchases in the last 12 months, the latest ${daysSinceLast(c)} days ago.`
    : "Their purchase history is filled in for you.";
});
let savedTimer = null;
$("purchase-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const problem = formProblem();
  $("form-error").textContent = problem;
  $("form-error").hidden = !problem;
  if (problem) { emptyResult(); return; }

  const forecast = makeForecast();
  savedForecasts = [forecast, ...savedForecasts];
  writeSaved("forecasts", savedForecasts);
  showForecast(forecast);
  $("new-result").dataset.id = forecast.id;
  renderHistory(forecast.id);

  pulse($("predict"));
  $("saved-text").textContent = "Saved";
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => { $("saved-text").textContent = ""; }, 2500);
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
drawRhythm();
renderOverview();
renderCustomers();
renderDrivers();
renderHistory();
emptyResult();
$("map").addEventListener("seen", openMap);
watch(document);
window.addEventListener("hashchange", changePage);
window.addEventListener("resize", placeNavLine);
showPage();
document.fonts.ready.then(placeNavLine);   // the line is measured again once the font has loaded
