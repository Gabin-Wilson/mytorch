// The delivered network, run in plain JavaScript. No DOM here: the page and the node parity test
// both import this module. It mirrors my_torch/serialization.py, analyzer/fen.py,
// analyzer/encoding/canonical.py and analyzer/labels/canonical3.py.

const MAGIC = "MYTORCH-NN";
const FORMAT_VERSION = 1;
const NEWLINE = 10;
const BOARD_SIZE = 8;
const BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE;
export const PIECES = "PNBRQKpnbrqk";
const RANKS = "12345678";
const FILES = "abcdefgh";
const CASTLING_RIGHTS = "KQkq";
const NO_VALUE = "-";
const MAX_FIELDS = 6;
const EMPTY = ".";

export const NOTHING = "Nothing";
export const CHECK = "Check";
export const CHECKMATE = "Checkmate";
export const STATES = [NOTHING, CHECK, CHECKMATE];
const SUPPORTED = { encoder: "canonical768", labels: "canonical3" };

export class FenError extends Error {}
export class NetworkFileError extends Error {}

export function parseFen(text) {
  const fields = text.trim().split(/\s+/);
  if (fields.length < 2) {
    throw new FenError("expected at least the piece placement and the side to move");
  }
  if (fields.length > MAX_FIELDS) {
    throw new FenError(`expected at most ${MAX_FIELDS} FEN fields, got ${fields.length}`);
  }
  const [placement, side, castling = NO_VALUE, enPassant = NO_VALUE, half = "0", full = "1"] =
    fields;
  if (side !== "w" && side !== "b") {
    throw new FenError(`side to move must be 'w' or 'b', got '${side}'`);
  }
  checkCastling(castling);
  checkEnPassant(enPassant);
  checkCounter(half, "halfmove clock");
  checkCounter(full, "fullmove number");
  return { squares: parsePlacement(placement), whiteToMove: side === "w" };
}

function parsePlacement(field) {
  for (const char of field) {
    if (!PIECES.includes(char) && !RANKS.includes(char) && char !== "/") {
      throw new FenError(`unknown character '${char}' in piece placement`);
    }
  }
  const ranks = field.split("/");
  if (ranks.length !== BOARD_SIZE) {
    throw new FenError(`expected ${BOARD_SIZE} ranks, got ${ranks.length}`);
  }
  const expanded = ranks.map((rank) => rank.replace(/[1-8]/g, (n) => EMPTY.repeat(Number(n))));
  expanded.forEach((rank, index) => {
    if (rank.length !== BOARD_SIZE) {
      throw new FenError(`rank ${BOARD_SIZE - index} has ${rank.length} squares`);
    }
  });
  const squares = expanded.join("");
  for (const king of ["K", "k"]) {
    const count = squares.split(king).length - 1;
    if (count !== 1) {
      throw new FenError(`expected exactly one '${king}', got ${count}`);
    }
  }
  return squares;
}

function checkCastling(field) {
  if (field === NO_VALUE) {
    return;
  }
  const valid = [...field].every((char) => CASTLING_RIGHTS.includes(char));
  if (!valid || new Set(field).size !== field.length) {
    throw new FenError(`invalid castling rights '${field}'`);
  }
}

function checkEnPassant(field) {
  if (field === NO_VALUE) {
    return;
  }
  if (field.length !== 2 || !FILES.includes(field[0]) || !RANKS.includes(field[1])) {
    throw new FenError(`invalid en passant square '${field}'`);
  }
}

function checkCounter(field, name) {
  if (!/^[0-9]+$/.test(field)) {
    throw new FenError(`${name} must be a non-negative integer, got '${field}'`);
  }
}

// canonical768: the board seen from the side to move, one plane of 64 squares per piece.
export function encode(board) {
  const features = new Float32Array(PIECES.length * BOARD_SQUARES);
  for (let square = 0; square < BOARD_SQUARES; square += 1) {
    let piece = board.squares[square];
    let target = square;
    if (piece === EMPTY) {
      continue;
    }
    if (!board.whiteToMove) {
      const rank = Math.floor(square / BOARD_SIZE);
      target = (BOARD_SIZE - 1 - rank) * BOARD_SIZE + (square % BOARD_SIZE);
      piece = piece === piece.toUpperCase() ? piece.toLowerCase() : piece.toUpperCase();
    }
    features[PIECES.indexOf(piece) * BOARD_SQUARES + target] = 1;
  }
  return features;
}

// canonical3: the color of a check or a mate is the side that does not have the move.
export function attacker(board) {
  return board.whiteToMove ? "Black" : "White";
}

export function toLabel(stateIndex, board) {
  const state = STATES[stateIndex];
  return state === NOTHING ? state : `${state} ${attacker(board)}`;
}

export function softmax(logits) {
  const top = Math.max(...logits);
  const shifted = Array.from(logits, (value) => Math.exp(value - top));
  const total = shifted.reduce((sum, value) => sum + value, 0);
  return shifted.map((value) => value / total);
}

export function argmax(values) {
  return values.reduce((best, value, index) => (value > values[best] ? index : best), 0);
}

function dense(weights, bias) {
  const outputs = bias.length;
  return (input) => {
    const output = Float64Array.from(bias);
    for (let row = 0; row < input.length; row += 1) {
      const value = input[row];
      if (value === 0) {
        continue;
      }
      const offset = row * outputs;
      for (let column = 0; column < outputs; column += 1) {
        output[column] += value * weights[offset + column];
      }
    }
    return output;
  };
}

const ACTIVATIONS = {
  elu: (spec) => (x) => x.map((v) => (v > 0 ? v : (spec.alpha ?? 1) * Math.expm1(v))),
  relu: () => (x) => x.map((v) => (v > 0 ? v : 0)),
  leaky_relu: (spec) => (x) => x.map((v) => (v > 0 ? v : spec.alpha * v)),
  sigmoid: () => (x) => x.map((v) => 0.5 * (1 + Math.tanh(0.5 * v))),
  tanh: () => (x) => x.map((v) => Math.tanh(v)),
};

// Inverted dropout, as in my_torch/layers/dropout.py: only active for MC passes.
function dropout(rate) {
  return (x, random) => {
    if (!random || rate === 0) {
      return x;
    }
    const scale = 1 / (1 - rate);
    return x.map((v) => (random() >= rate ? v * scale : 0));
  };
}

function splitFile(buffer) {
  const bytes = new Uint8Array(buffer);
  const first = bytes.indexOf(NEWLINE);
  const second = bytes.indexOf(NEWLINE, first + 1);
  if (first < 0 || second < 0) {
    throw new NetworkFileError("not a my_torch network (truncated header)");
  }
  const decoder = new TextDecoder();
  if (decoder.decode(bytes.subarray(0, first)) !== `${MAGIC} ${FORMAT_VERSION}`) {
    throw new NetworkFileError(`not a ${MAGIC} ${FORMAT_VERSION} network`);
  }
  let header;
  try {
    header = JSON.parse(decoder.decode(bytes.subarray(first + 1, second)));
  } catch (error) {
    throw new NetworkFileError(`invalid JSON header: ${error.message}`);
  }
  // Copy the weights so that every Float32Array view starts on a 4 byte boundary.
  return { header, data: buffer.slice(second + 1) };
}

function readTensor(table, data, name, shape) {
  const entry = table.get(name);
  if (!entry) {
    throw new NetworkFileError(`missing tensor '${name}'`);
  }
  if (entry.shape.join("x") !== shape.join("x")) {
    throw new NetworkFileError(`tensor '${name}' has shape ${entry.shape}, expected ${shape}`);
  }
  const count = shape.reduce((product, size) => product * size, 1);
  if (entry.offset % 4 !== 0 || entry.offset + 4 * count > data.byteLength) {
    throw new NetworkFileError(`tensor '${name}' lies outside the weight data`);
  }
  return new Float32Array(data, entry.offset, count);
}

function buildLayers(header, data) {
  const table = new Map(header.tensors.map((entry) => [entry.name, entry]));
  let width = header.network.input;
  return header.network.layers.map((spec, index) => {
    if (spec.type === "dense") {
      const weights = readTensor(table, data, `${index}.dense.W`, [width, spec.units]);
      const bias = readTensor(table, data, `${index}.dense.b`, [spec.units]);
      width = spec.units;
      return { stochastic: false, apply: dense(weights, bias) };
    }
    if (spec.type === "dropout") {
      return { stochastic: true, apply: dropout(spec.rate) };
    }
    if (spec.type in ACTIVATIONS) {
      return { stochastic: false, apply: ACTIVATIONS[spec.type](spec) };
    }
    throw new NetworkFileError(`layer ${index}: type '${spec.type}' is not supported here`);
  });
}

export function loadNetwork(buffer) {
  const { header, data } = splitFile(buffer);
  for (const [key, expected] of Object.entries(SUPPORTED)) {
    if (header.metadata?.[key] !== expected) {
      throw new NetworkFileError(`metadata.${key} must be '${expected}' for this demo`);
    }
  }
  const layers = buildLayers(header, data);
  const firstStochastic = layers.findIndex((layer) => layer.stochastic);
  const cut = firstStochastic < 0 ? layers.length : firstStochastic;
  const run = (x, part, random) => part.reduce((value, layer) => layer.apply(value, random), x);
  return {
    header,
    // The layers before the first dropout never change between passes, so they run once.
    prepare: (board) => run(encode(board), layers.slice(0, cut), null),
    probabilities: (prepared, random = null) => softmax(run(prepared, layers.slice(cut), random)),
    dropoutRates: header.network.layers.filter((spec) => spec.type === "dropout").map((s) => s.rate),
    parameters: header.tensors.reduce((sum, t) => sum + t.shape.reduce((a, b) => a * b, 1), 0),
  };
}
