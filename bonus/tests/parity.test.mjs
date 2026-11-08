// Checks that the browser network answers like the delivered program.
// The reference file comes from `python -m bonus.visuals.parity`; `make -C bonus test` writes it.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { argmax, loadNetwork, parseFen, toLabel } from "../web/js/network.js";

const TOLERANCE = 1e-4;
const referencePath = process.env.PARITY_FILE;

test("parity with my_torch_analyzer", { skip: !referencePath && "PARITY_FILE is not set" }, () => {
  const reference = JSON.parse(readFileSync(referencePath, "utf-8"));
  const file = readFileSync(reference.network);
  const network = loadNetwork(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
  assert.ok(reference.positions.length > 0);
  for (const position of reference.positions) {
    const board = parseFen(position.fen);
    const probabilities = network.probabilities(network.prepare(board));
    probabilities.forEach((value, index) => {
      const gap = Math.abs(value - position.probabilities[index]);
      assert.ok(gap < TOLERANCE, `${position.fen}: class ${index} differs by ${gap}`);
    });
    assert.equal(toLabel(argmax(probabilities), board), position.label, position.fen);
  }
});

test("rejects a FEN without exactly one king per side", () => {
  assert.throws(() => parseFen("8/8/8/8/8/8/8/K7 w - - 0 1"), /exactly one 'k'/);
});

test("rejects a bad side to move", () => {
  assert.throws(() => parseFen("k7/8/8/8/8/8/8/K7 x"), /side to move/);
});

test("accepts a FEN with only placement and side", () => {
  const board = parseFen("k7/8/8/8/8/8/8/K7 b");
  assert.equal(board.whiteToMove, false);
  assert.equal(board.squares.length, 64);
});
