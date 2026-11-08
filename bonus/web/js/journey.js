const SVG = "http://www.w3.org/2000/svg";
const SIZE = { width: 900, height: 380, left: 44, right: 16, top: 34, bottom: 78 };
const Y_MARGIN = 1.5;
const GRID_STEP = 2;
const LABEL_WIDTH = 24;
const TEST_SHIFT = 18;

const $ = (id) => document.getElementById(id);
const fixed = (value, digits = 1) => value.toFixed(digits);

function node(name, attributes = {}, parent = null) {
  const element = document.createElementNS(SVG, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  parent?.append(element);
  return element;
}

function wrap(text, width) {
  const lines = [""];
  for (const word of text.split(" ")) {
    const last = lines.length - 1;
    if (lines[last] && lines[last].length + word.length + 1 > width) lines.push(word);
    else lines[last] = lines[last] ? `${lines[last]} ${word}` : word;
  }
  return lines;
}

function scales(steps) {
  const values = steps.flatMap((s) => [...s.val.seeds, ...(s.test ? s.test.seeds : [])]);
  const low = Math.floor(Math.min(...values) - Y_MARGIN);
  const high = Math.ceil(Math.max(...values) + Y_MARGIN);
  const plotWidth = SIZE.width - SIZE.left - SIZE.right;
  const band = plotWidth / steps.length;
  const plotHeight = SIZE.height - SIZE.top - SIZE.bottom;
  return {
    band,
    low,
    high,
    x: (index) => SIZE.left + (index + 0.5) * band,
    y: (value) => SIZE.top + ((high - value) / (high - low)) * plotHeight,
  };
}

function drawAxes(svg, steps, scale) {
  for (let value = scale.low; value <= scale.high; value += GRID_STEP) {
    const y = scale.y(value);
    node("line", { class: "grid", x1: SIZE.left, x2: SIZE.width - SIZE.right, y1: y, y2: y }, svg);
    const label = node("text", { x: SIZE.left - 8, y: y + 4, "text-anchor": "end", "font-size": 11 }, svg);
    label.textContent = String(value);
  }
  steps.forEach((step, index) => {
    const text = node("text", { x: scale.x(index), y: SIZE.height - SIZE.bottom + 22, "text-anchor": "middle", "font-size": 12 }, svg);
    [`${step.id} · ${step.decision}`, ...wrap(step.en, LABEL_WIDTH)].forEach((line, row) => {
      const span = node("tspan", { x: scale.x(index), dy: row ? 15 : 0 }, text);
      span.textContent = line;
      if (!row) span.setAttribute("font-weight", 600);
    });
  });
}

function drawSteps(svg, steps, scale) {
  const points = steps.map((step, index) => [scale.x(index), scale.y(step.val.mean)]);
  const path = points.map(([x, y], index) => (index ? `H ${x} V ${y}` : `M ${x} ${y}`)).join(" ");
  const end = SIZE.width - SIZE.right;
  node("path", { d: `${path} H ${end}`, fill: "none", stroke: "var(--state-0)", "stroke-width": 2.5, "stroke-linejoin": "round" }, svg);
  steps.forEach((step, index) => {
    const [x, y] = points[index];
    step.val.seeds.forEach((seed) => {
      node("circle", { cx: x, cy: scale.y(seed), r: 3, fill: "var(--state-0)", "fill-opacity": 0.3 }, svg);
    });
    node("circle", { cx: x, cy: y, r: 6, fill: "var(--state-0)", stroke: "var(--card)", "stroke-width": 2 }, svg);
    const value = node("text", { class: "value-label", x, y: y - 14, "text-anchor": "middle", "font-size": 14 }, svg);
    value.textContent = `${fixed(step.val.mean)}%`;
    if (index) {
      const gain = step.val.mean - steps[index - 1].val.mean;
      // Under the previous plateau, next to the riser: short risers leave no room beside them.
      const below = points[index - 1][1] + 18;
      const delta = node("text", { x: x - 8, y: below, "text-anchor": "end", "font-size": 12 }, svg);
      delta.textContent = `${gain >= 0 ? "+" : ""}${fixed(gain)}`;
    }
    if (step.test) {
      const tx = x + TEST_SHIFT;
      const ty = scale.y(step.test.mean);
      node("rect", { x: tx - 5, y: ty - 5, width: 10, height: 10, transform: `rotate(45 ${tx} ${ty})`, fill: "var(--state-1)", stroke: "var(--card)", "stroke-width": 2 }, svg);
      const label = node("text", { x: tx, y: ty + 20, "text-anchor": "middle", "font-size": 11 }, svg);
      label.textContent = fixed(step.test.mean);
    }
  });
}

function tooltipContent(step) {
  const seeds = step.val.seeds.map((seed) => `${fixed(seed, 2)}%`).join(", ");
  const lines = [
    `${step.id} · ${step.en} (decision ${step.decision})`,
    `Seeds: ${seeds}`,
  ];
  if (step.test) lines.push(`Test set: ${fixed(step.test.mean, 2)}% ± ${fixed(step.test.std, 2)}`);
  const strong = document.createElement("strong");
  strong.textContent = `${fixed(step.val.mean, 2)}% ± ${fixed(step.val.std, 2)}`;
  return [strong, ...lines.map((line) => Object.assign(document.createElement("div"), { textContent: line }))];
}

function drawHits(svg, steps, scale) {
  const tooltip = $("journey-tooltip");
  const card = tooltip.parentElement;
  steps.forEach((step, index) => {
    const hit = node("rect", { class: "hit", x: scale.x(index) - scale.band / 2, y: SIZE.top, width: scale.band, height: SIZE.height - SIZE.top - SIZE.bottom, tabindex: 0 }, svg);
    const show = () => {
      tooltip.replaceChildren(...tooltipContent(step));
      tooltip.hidden = false;
      const box = hit.getBoundingClientRect();
      const origin = card.getBoundingClientRect();
      const left = Math.min(box.left - origin.left + box.width / 2, origin.width - 270);
      tooltip.style.left = `${Math.max(8, left)}px`;
      tooltip.style.top = `${box.top - origin.top + 8}px`;
    };
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", () => (tooltip.hidden = true));
    hit.addEventListener("blur", () => (tooltip.hidden = true));
  });
}

function legendItem(swatchStyle, text) {
  const item = document.createElement("li");
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  Object.assign(swatch.style, swatchStyle);
  item.append(swatch, text);
  return item;
}

export function setupJourney(progression) {
  const { steps, tried } = progression;
  let drawn = false;
  const draw = () => {
    const first = steps[0].val.mean;
    const last = steps[steps.length - 1].val.mean;
    $("journey-title").textContent = `From ${fixed(first)}% to ${fixed(last)}%, one measured decision at a time`;
    const scale = scales(steps);
    const svg = node("svg", { viewBox: `0 0 ${SIZE.width} ${SIZE.height}`, role: "img", "aria-label": "Validation accuracy after each adopted decision" });
    drawAxes(svg, steps, scale);
    drawSteps(svg, steps, scale);
    drawHits(svg, steps, scale);
    $("journey-chart").replaceChildren(svg);
    const legend = [legendItem({ background: "var(--state-0)" }, "Validation, mean of the seeds (light dots: each seed)")];
    if (steps.some((step) => step.test)) {
      legend.push(legendItem({ background: "var(--state-1)", transform: "rotate(45deg) scale(0.8)" }, "Test set, measured once"));
    }
    $("journey-legend").replaceChildren(...legend);
    $("journey-tried").replaceChildren(
      ...tried.map((t) => Object.assign(document.createElement("li"), { textContent: `${t.en} (${t.id})` })),
    );
  };
  return {
    show: () => {
      if (!drawn) draw();
      drawn = true;
    },
  };
}
