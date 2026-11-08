import { createThinker } from "./thinker.js";
import { FenError, NOTHING, argmax, attacker, parseFen, toLabel } from "./network.js";

const EDITED_TAIL = "- - 0 1";
const CUSTOM = "Your own position";
const PERCENT = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });

const $ = (id) => document.getElementById(id);

function rulesVerdict(Chess, fen, board) {
  let game;
  try {
    game = new Chess(fen);
  } catch (error) {
    return { label: null, text: `Not a legal position (${error.message.replace("Invalid FEN: ", "")})` };
  }
  if (game.isCheckmate()) return { label: `Checkmate ${attacker(board)}` };
  if (game.isCheck()) return { label: `Check ${attacker(board)}` };
  if (game.isStalemate()) return { label: NOTHING, text: "Nothing (stalemate)" };
  return { label: NOTHING };
}

function renderProbabilities(probabilities, board) {
  const list = $("probs");
  list.replaceChildren(
    ...probabilities.map((value, index) => {
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = toLabel(index, board);
      const track = document.createElement("span");
      track.className = "track";
      const bar = document.createElement("span");
      bar.className = `bar state-${index}`;
      bar.style.display = "block";
      bar.style.width = `${100 * value}%`;
      track.append(bar);
      const number = document.createElement("span");
      number.className = "value";
      number.textContent = PERCENT.format(value);
      item.append(name, track, number);
      return item;
    }),
  );
}

function renderVotes(votes, done, answer, board) {
  $("votes-count").textContent = String(votes[answer]);
  $("votes-total").textContent = ` / ${done}`;
  $("votes-text").textContent = `passes say ${toLabel(answer, board)}`;
  for (const container of [$("stack"), $("evalbar")]) {
    container.querySelectorAll("[class*='fill']").forEach((fill, index) => {
      fill.style.flexGrow = String(votes[index]);
    });
  }
  $("evalbar-label").textContent = done ? `${Math.round((100 * votes[answer]) / done)}` : "";
  $("stack-legend").replaceChildren(
    ...votes.map((count, index) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = `swatch state-${index}`;
      item.append(swatch, `${toLabel(index, board)}: ${count}`);
      return item;
    }),
  );
}

function showError(message) {
  $("answer").textContent = message;
  $("answer").classList.add("error");
  $("probs").replaceChildren();
  $("rules").textContent = "-";
  $("rules-badge").hidden = true;
}

function showRules(verdict, answerLabel) {
  $("rules").textContent = verdict.text ?? verdict.label;
  const badge = $("rules-badge");
  badge.hidden = verdict.label === null;
  const agree = verdict.label === answerLabel;
  badge.textContent = agree ? "agrees" : "disagrees";
  badge.className = `badge ${agree ? "agree" : "disagree"}`;
}

function setupControls(state, refresh, load, config) {
  document.querySelectorAll("[data-side]").forEach((button) => {
    button.addEventListener("click", () => {
      state.side = button.dataset.side;
      refresh();
    });
  });
  $("flip").addEventListener("click", () => {
    state.board.flip();
    state.align();
  });
  $("clear").addEventListener("click", () => state.board.clear(false));
  const examples = $("examples");
  examples.replaceChildren(
    new Option(CUSTOM, ""),
    ...config.examples.map((example) => new Option(example.name, example.fen)),
  );
  examples.addEventListener("change", () => examples.value && load(examples.value));
  $("fen-form").addEventListener("submit", (event) => {
    event.preventDefault();
    load($("fen").value);
  });
  $("rethink").addEventListener("click", refresh);
}

function syncControls(state, config, fen) {
  document.querySelectorAll("[data-side]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.side === state.side));
  });
  $("fen").value = fen;
  const example = config.examples.find((item) => item.fen === fen);
  $("examples").value = example ? example.fen : "";
}

function evaluate({ network, Chess, thinker }, fen) {
  let board;
  try {
    board = parseFen(fen);
  } catch (error) {
    if (!(error instanceof FenError)) throw error;
    thinker.stop();
    showError(error.message);
    return;
  }
  const prepared = network.prepare(board);
  const probabilities = network.probabilities(prepared);
  const answer = argmax(probabilities);
  $("answer").textContent = toLabel(answer, board);
  $("answer").classList.remove("error");
  renderProbabilities(probabilities, board);
  showRules(rulesVerdict(Chess, fen, board), toLabel(answer, board));
  thinker.start(prepared, answer, board);
}

function makeLoad(state, refresh) {
  return (text) => {
    const fields = text.trim().split(/\s+/);
    try {
      parseFen(text);
    } catch (error) {
      if (!(error instanceof FenError)) throw error;
      showError(error.message);
      return;
    }
    state.side = fields[1];
    state.tail = [fields[2] ?? "-", fields[3] ?? "-", fields[4] ?? "0", fields[5] ?? "1"].join(" ");
    state.loading = true;
    state.board.position(fields[0], false);
    state.loading = false;
    refresh();
  };
}

function createBoard(state, config, pieceTheme, refresh) {
  return Chessboard("board", {
    position: config.examples[0].fen.split(" ")[0],
    draggable: true,
    sparePieces: true,
    dropOffBoard: "trash",
    pieceTheme,
    onChange: () => {
      if (state.loading) return;
      state.tail = EDITED_TAIL;
      setTimeout(refresh, 0);
    },
  });
}

// Keeps the vote bar as tall as the squares, between the two rows of spare pieces.
function alignBar() {
  const squares = document.querySelector("#board .board-b72b1");
  const bar = $("evalbar");
  bar.style.marginTop = `${squares.offsetTop}px`;
  bar.style.height = `${squares.offsetHeight}px`;
}

export function setupAnalyze({ config, network, Chess, pieceTheme }) {
  $("dropout-rate").textContent = PERCENT.format(network.dropoutRates[0] ?? 0);
  const thinker = createThinker(network, config.gauge, renderVotes);
  const state = { side: "w", tail: EDITED_TAIL, loading: false, align: alignBar };
  const refresh = () => {
    const fen = `${state.board.fen()} ${state.side} ${state.tail}`;
    syncControls(state, config, fen);
    evaluate({ network, Chess, thinker }, fen);
  };
  const load = makeLoad(state, refresh);
  state.board = createBoard(state, config, pieceTheme, refresh);
  setupControls(state, refresh, load, config);
  const resize = () => {
    state.board.resize();
    alignBar();
  };
  window.addEventListener("resize", resize);
  load(config.examples[0].fen);
  alignBar();
  return { load, resize };
}
