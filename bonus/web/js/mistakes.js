import { argmax } from "./network.js";

const ALL = "all";
const NUMBER = new Intl.NumberFormat("en-US");
const PERCENT = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });

const $ = (id) => document.getElementById(id);
const pairOf = (mistake) => `${mistake.expected}|${mistake.predicted}`;
const agreement = (mistake) => mistake.votes[argmax(mistake.probabilities)];
const sameColorMix = (mistake) =>
  mistake.expected.split(" ")[1] === mistake.predicted.split(" ")[1] &&
  mistake.expected !== "Nothing" &&
  mistake.predicted !== "Nothing";

function tile(label, value, note) {
  const card = document.createElement("div");
  card.className = "card tile";
  const eyebrow = document.createElement("span");
  eyebrow.className = "eyebrow";
  eyebrow.textContent = label;
  const number = document.createElement("div");
  number.className = "value";
  number.textContent = value;
  const text = document.createElement("p");
  text.className = "note";
  text.textContent = note;
  card.append(eyebrow, number, text);
  return card;
}

function renderTiles(data) {
  const { mistakes, positions, passes } = data;
  const share = (count) => PERCENT.format(count / mistakes.length);
  $("mistake-tiles").replaceChildren(
    tile("Right", PERCENT.format(1 - mistakes.length / positions), "of the validation positions"),
    tile(
      "Wrong",
      NUMBER.format(mistakes.length),
      `out of ${NUMBER.format(positions)} positions never used for training`,
    ),
    tile(
      "Check or mate?",
      share(mistakes.filter(sameColorMix).length),
      "of the mistakes only confuse a check and a mate of the same color",
    ),
    tile(
      "Sure and wrong",
      share(mistakes.filter((m) => agreement(m) === passes).length),
      `of the mistakes keep the same answer in all ${passes} dropout passes`,
    ),
  );
}

function renderFilter(mistakes) {
  const counts = new Map();
  mistakes.forEach((m) => counts.set(pairOf(m), (counts.get(pairOf(m)) ?? 0) + 1));
  const options = [...counts].sort((a, b) => b[1] - a[1]).map(([pair, count]) => {
    const [expected, predicted] = pair.split("|");
    return new Option(`${expected} taken for ${predicted} (${NUMBER.format(count)})`, pair);
  });
  $("confusion").replaceChildren(
    new Option(`All mistakes (${NUMBER.format(mistakes.length)})`, ALL),
    ...options,
  );
}

function card(mistake, passes, pieceTheme, open, index) {
  const container = document.createElement("article");
  container.className = "card mistake";
  const board = document.createElement("div");
  board.className = "mini";
  board.id = `mistake-board-${index}`;
  const details = document.createElement("dl");
  const rows = [
    ["Expected", mistake.expected],
    ["Network", mistake.predicted],
    ["Sure at", PERCENT.format(Math.max(...mistake.probabilities))],
    ["Passes", `${agreement(mistake)} / ${passes} agree`],
    ["To move", mistake.fen.split(" ")[1] === "w" ? "White" : "Black"],
  ];
  for (const [name, value] of rows) {
    const term = document.createElement("dt");
    term.textContent = name;
    const description = document.createElement("dd");
    description.textContent = value;
    details.append(term, description);
  }
  const button = document.createElement("button");
  button.type = "button";
  button.className = "ghost";
  button.textContent = "Open in analyzer";
  button.addEventListener("click", () => open(mistake.fen));
  container.append(board, details, button);
  return { container, board, mistake };
}

export function setupMistakes({ config, data, pieceTheme, open }) {
  const state = { shown: 0, rendered: false, boards: [], counter: 0 };
  const selection = () => {
    const pair = $("confusion").value;
    const chosen = data.mistakes.filter((m) => pair === ALL || pairOf(m) === pair);
    const sure = (m) => Math.max(...m.probabilities);
    return $("order").value === "sure"
      ? chosen.sort((a, b) => sure(b) - sure(a))
      : chosen.sort((a, b) => agreement(a) - agreement(b) || sure(a) - sure(b));
  };
  const more = () => {
    const chosen = selection();
    const page = chosen.slice(state.shown, state.shown + config.mistakes.pageSize);
    for (const mistake of page) {
      const item = card(mistake, data.passes, pieceTheme, open, state.counter);
      state.counter += 1;
      $("gallery").append(item.container);
      const placement = mistake.fen.split(" ")[0];
      state.boards.push(Chessboard(item.board.id, { position: placement, showNotation: false, pieceTheme }));
    }
    state.shown += page.length;
    $("more").hidden = state.shown >= chosen.length;
  };
  const reset = () => {
    state.shown = 0;
    state.boards = [];
    $("gallery").replaceChildren();
    more();
  };
  renderTiles(data);
  renderFilter(data.mistakes);
  $("confusion").addEventListener("change", reset);
  $("order").addEventListener("change", reset);
  $("more").addEventListener("click", more);
  const show = () => {
    if (!state.rendered) {
      state.rendered = true;
      reset();
    }
    state.boards.forEach((board) => board.resize());
  };
  return { show };
}
