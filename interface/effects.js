// Interface effects. Each one answers something the person did, and none of them changes data.
// People who ask their computer for less motion get the same result without the movement.

const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

// ---------- Saving small things in this browser (theme and saved forecasts) ----------

function readSaved(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function writeSaved(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* the page still works, it just forgets */ }
}

// ---------- Moving between two states of the page ----------

// Browsers without view transitions simply switch.
const canMove = () => Boolean(document.startViewTransition) && !calm.matches;

// kind picks the animation in styles.css: "wipe" (theme), "open" (from a mark on the map) or "page" (the rest).
function moveTo(kind, change) {
  document.documentElement.dataset.move = kind;
  const transition = document.startViewTransition(change);
  transition.ready.catch(() => {});   // a newer move replaces an unfinished one, which is fine
  return transition.finished;
}

// ---------- Dark and light mode, with a wipe across the screen ----------

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.getElementById("theme").setAttribute("aria-checked", theme === "dark");
}

document.getElementById("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  writeSaved("theme", next);
  if (canMove()) moveTo("wipe", () => setTheme(next));
  else setTheme(next);
});

setTheme(readSaved("theme", "light") === "dark" ? "dark" : "light");

// Printing always uses the light colours.
window.addEventListener("beforeprint", () => { document.documentElement.dataset.theme = "light"; });
window.addEventListener("afterprint", () => setTheme(readSaved("theme", "light")));

// ---------- Odometer: the digits of a number roll to their new value ----------

function odometer(element, text) {
  const before = (element.dataset.value || "").replace(/\D/g, "");
  const digits = text.replace(/\D/g, "");
  element.dataset.value = text;
  element.classList.add("odo");

  // Compare from the right, so units roll from units and tens from tens. New digits start at 0.
  const from = before.slice(-digits.length).padStart(digits.length, "0");
  const strip = '<b>' + [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].join("</b><b>") + "</b>";
  let k = 0;
  const shown = [...text].map((character) => {
    if (!/\d/.test(character)) return character;
    const digit = `<span class="odo-digit"><i>0</i><span class="odo-strip" data-to="${character}" style="transform:translateY(-${from[k] * 10}%)">${strip}</span></span>`;
    k += 1;
    return digit;
  }).join("");
  element.innerHTML = `<span class="visually-hidden">${text}</span><span aria-hidden="true">${shown}</span>`;

  element.getBoundingClientRect();   // makes the browser register the start position, so the change is animated
  element.querySelectorAll(".odo-strip").forEach((one) => { one.style.transform = `translateY(-${one.dataset.to * 10}%)`; });
}

// ---------- Start when seen ----------

// Adds "seen" the first time an element is on screen. styles.css keeps its animations paused until then.
const seer = new IntersectionObserver((entries) => entries.forEach((entry) => {
  if (!entry.isIntersecting) return;
  seer.unobserve(entry.target);
  entry.target.classList.add("seen");
  entry.target.dispatchEvent(new Event("seen"));
}), { threshold: 0.5 });

const watch = (container) => container.querySelectorAll("[data-see]").forEach((element) => seer.observe(element));

// ---------- Bars that rise around the mouse ----------

const REACH = 5;   // how many bars on each side follow

// onPoint(i) gets the bar under the mouse, or null when the mouse leaves.
function enableWave(box, onPoint) {
  const bars = [...box.children];
  const lift = (centre) => bars.forEach((bar, i) => {
    const near = centre === null ? 0 : Math.max(0, 1 - Math.abs(i - centre) / REACH);
    bar.style.setProperty("--lift", near * near);
  });
  box.addEventListener("pointermove", (event) => {
    const edges = box.getBoundingClientRect();
    const i = Math.min(bars.length - 1, Math.max(0, Math.floor((event.clientX - edges.left) / edges.width * bars.length)));
    lift(calm.matches ? null : i);
    onPoint(i);
  });
  box.addEventListener("pointerleave", () => { lift(null); onPoint(null); });
}

// ---------- Explanation that plays step by step ----------

const STEP_TIME = 330;   // milliseconds per reason

// Starts at the average and adds one reason at a time, while the total rolls to the final forecast.
function playExplanation(why, format) {
  const rows = [...why.querySelectorAll("[data-points]")];
  const total = why.querySelector(".why-total");
  let sum = Number(why.dataset.start);
  clearTimeout(why.timer);
  if (calm.matches) {
    rows.forEach((row) => { sum += Number(row.dataset.points); });
    odometer(total, format(sum));
    return;
  }
  why.classList.add("playing");
  rows.forEach((row) => row.classList.remove("shown"));
  odometer(total, format(sum));
  const step = (i) => {
    if (!why.isConnected) return;        // the person moved on to something else
    if (i === rows.length) { why.classList.remove("playing"); return; }
    rows[i].classList.add("shown");
    sum += Number(rows[i].dataset.points);
    odometer(total, format(sum));
    why.timer = setTimeout(() => step(i + 1), STEP_TIME);
  };
  why.timer = setTimeout(() => step(0), STEP_TIME);
}

// ---------- Messages that stack ----------

function showToast(text) {
  const stack = document.getElementById("toasts");
  const toast = document.createElement("div");
  toast.className = "toast enter";
  toast.textContent = text;
  toast.style.setProperty("--i", 0);
  stack.append(toast);
  const arrange = () => [...stack.children].reverse().forEach((one, i) => {
    one.style.setProperty("--i", i);
    one.style.zIndex = 10 - i;
  });
  while (stack.children.length > 3) stack.firstChild.remove();
  arrange();
  toast.getBoundingClientRect();
  toast.classList.remove("enter");

  const close = () => {
    if (stack.matches(":hover")) { setTimeout(close, 1000); return; }   // wait while someone is reading
    toast.classList.add("leave");
    setTimeout(() => { toast.remove(); arrange(); }, 300);
  };
  setTimeout(close, 4000);
}

// ---------- Hold to delete ----------

const HOLD_TIME = 900;   // milliseconds, the same as the fill in styles.css

// Calls onDone(button) when a [data-hold] button is held long enough, with the mouse, a finger or the keyboard.
function enableHold(onDone) {
  let timer = null, held = null;
  const stop = () => {
    clearTimeout(timer);
    if (held) held.classList.remove("holding");
    held = null;
  };
  const start = (event) => {
    const button = event.target.closest("[data-hold]");
    if (!button) return;
    stop();
    held = button;
    button.classList.add("holding");
    timer = setTimeout(() => { stop(); onDone(button); }, HOLD_TIME);
  };
  const isPressKey = (event) => event.key === "Enter" || event.key === " ";

  document.addEventListener("pointerdown", (event) => { if (event.button === 0) start(event); });
  ["pointerup", "pointercancel"].forEach((name) => document.addEventListener(name, stop));
  document.addEventListener("pointermove", (event) => { if (held && !held.contains(event.target)) stop(); });
  document.addEventListener("keydown", (event) => { if (isPressKey(event) && !event.repeat) start(event); });
  document.addEventListener("keyup", (event) => { if (isPressKey(event)) stop(); });
  window.addEventListener("blur", stop);
  // A long press on a phone must not open the browser's own menu.
  document.addEventListener("contextmenu", (event) => { if (event.target.closest("[data-hold]")) event.preventDefault(); });
}

// ---------- Magnetic button: leans towards the mouse when it is close ----------

function enableMagnet(area, button) {
  area.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || calm.matches) return;
    const box = area.getBoundingClientRect();
    const dx = event.clientX - (box.left + box.width / 2), dy = event.clientY - (box.top + box.height / 2);
    button.style.transform = `translate(${dx * 0.12}px, ${dy * 0.25}px)`;
  });
  area.addEventListener("pointerleave", () => { button.style.transform = ""; });
}

// ---------- Slider label that leans with the speed of the drag ----------

const MAX_TILT = 24;   // degrees

function enableTiltSlider(slider, label, format) {
  let lastX = null, lastTime = 0, rest = null;
  const place = () => {
    const share = (slider.value - slider.min) / (slider.max - slider.min);
    const x = 8 + share * (slider.offsetWidth - 16);   // 8 = half of the thumb
    label.style.left = x + "px";
    label.textContent = format(slider.value);
    return x;
  };
  slider.addEventListener("input", () => {
    const x = place(), now = performance.now();
    if (lastX !== null && !calm.matches) {
      const speed = (x - lastX) / Math.max(now - lastTime, 8);   // pixels per millisecond
      const tilt = Math.max(-MAX_TILT, Math.min(MAX_TILT, -speed * 22));
      label.style.setProperty("--tilt", tilt + "deg");
    }
    lastX = x; lastTime = now;
    clearTimeout(rest);
    rest = setTimeout(() => { label.style.setProperty("--tilt", "0deg"); lastX = null; }, 90);
  });
  window.addEventListener("resize", place);
  return place;
}

// ---------- Rubber slider: stretches when dragged past its end, then springs back ----------

const MAX_STRETCH = 14;   // pixels

// onLimit(true) is called when the drag goes past the highest value, onLimit(false) when a new drag starts.
function enableRubber(slider, box, onLimit) {
  let dragging = false;
  slider.addEventListener("pointerdown", () => { dragging = true; onLimit(false); });
  window.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    const edges = box.parentElement.getBoundingClientRect();   // the parent does not stretch, so it is a fixed reference
    const right = edges.left + box.offsetWidth;
    const past = event.clientX > right ? event.clientX - right : Math.min(0, event.clientX - edges.left);
    if (past > 0) onLimit(true);
    if (calm.matches) return;
    // The further it is pulled, the more it resists: it never goes beyond MAX_STRETCH.
    const stretch = MAX_STRETCH * (1 - Math.exp(-Math.abs(past) / 80));
    box.classList.add("pulling");
    box.style.transformOrigin = past > 0 ? "left" : "right";
    box.style.transform = `scaleX(${1 + stretch / box.offsetWidth})`;
  });
  const release = () => {
    dragging = false;
    box.classList.remove("pulling");
    box.style.transform = "";
  };
  ["pointerup", "pointercancel", "blur"].forEach((name) => window.addEventListener(name, release));
}

// ---------- Pulse: confirms that something was saved ----------

function pulse(element) {
  element.classList.remove("pulse");
  element.getBoundingClientRect();
  element.classList.add("pulse");
}
