import { STATES, argmax } from "./network.js";

// Runs dropout passes a few per frame, so the vote gauge fills up while the page stays smooth.
// Starting again cancels the previous run: votes of an old position never mix with a new one.
export function createThinker(network, settings, render) {
  let run = 0;
  const stop = () => {
    run += 1;
  };
  const start = (prepared, answer, board) => {
    stop();
    const current = run;
    const votes = STATES.map(() => 0);
    let done = 0;
    render(votes, done, answer, board);
    if (!network.dropoutRates.length) {
      return;
    }
    const step = () => {
      if (current !== run) return;
      for (let i = 0; i < settings.passesPerFrame && done < settings.passes; i += 1) {
        votes[argmax(network.probabilities(prepared, Math.random))] += 1;
        done += 1;
      }
      render(votes, done, answer, board);
      if (done < settings.passes) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  return { start, stop };
}
