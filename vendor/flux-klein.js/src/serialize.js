// One job at a time per pipeline. A pipeline's generate / encodeRef / encodePrompt share GPU
// buffers, engines and ORT sessions, so overlapping calls used to interleave (duplicate weight
// loads, one run's inputs overwritten by another's). Calls now queue in arrival order; each
// still sees its own AbortSignal when its turn comes.

/** Returns `run(fn)`: awaits the queue, then `fn()`. `run.pending` counts waiting + active. */
export function createLock() {
  let tail = Promise.resolve();
  let pending = 0;
  const run = (fn) => {
    pending++;
    const turn = tail.then(fn);
    tail = turn.then(
      () => void pending--,
      () => void pending--,
    );
    return turn;
  };
  Object.defineProperty(run, "pending", { get: () => pending });
  return run;
}
