# Design notes

## `map_results()` `buffersize`

### Why bounded by default

`map_results()` defaults to `buffersize='auto'`, which bounds read-ahead to `default_buffersize(executor)` (`2 * workers`, or `1` serially).

Typical library callers (e.g. data-access layers parsing many export snapshots) have roughly uniform per-file costs, large parsed results (full JSON documents or SQLite table dumps), and consumers doing non-trivial work (deduplication, caching, database writes).
Submitting every item up front in that setting has four failure modes:

- **Memory / OOM**: if workers outpace the consumer, finished results pile up for the entire input before the consumer catches up.
- **Early-stop waste**: if the consumer only takes a few items (e.g. `--limit 1`), eagerly submitting everything creates futures for the whole input and runs extra items unnecessarily.
- **Lazy / infinite iterables**: eager submission consumes the entire input iterator before yielding the first item.
- **Shared-pool fairness**: one map dumping thousands of tasks into the process-wide FIFO pool starves any other concurrent map sharing the pool.

A default window of `2 * workers` keeps each worker busy with roughly one task queued behind it while keeping memory, early-stop waste and shared-pool queueing small.

#### Why consumption-paced instead of completion-paced

Because `map_results()` yields results in input order and only submits a new item when the oldest one is yielded, a heavily skewed workload (e.g. one slow PDF taking seconds among hundreds of 10ms PDFs) can stall the other workers once `buffersize` items are pending behind the slow head.

An alternative is completion-paced submission (as in `joblib.Parallel` or .NET's `TransformBlock`): keep `~2 * workers` tasks in flight and submit a new one whenever *any* task completes, buffering out-of-order finished results separately.
`koncurrent` deliberately stays consumption-paced instead:

- Ordered output behind a slow head still has to hold all completed results in memory, so memory protection either disappears during a stall or comes back as a second buffer knob.
- Completion-paced submission adds cross-thread callbacks, slow-consumer refill heuristics, extra per-item overhead and a harder mental model.
- Pull-based stdlib primitives make the same simplicity trade-off: CPython 3.14's `Executor.map(..., buffersize=...)`, Java 24's `Gatherers.mapConcurrent()`, Rust's `futures::StreamExt::buffered()` and Elixir's `Task.async_stream(..., ordered: true)` all bound a single window paced by consumption.

For the minority of workloads that have heavily skewed item costs *and* small results (so holding all finished results in memory is cheap), callers can opt into `buffersize='unbounded'` (or `None`).
If a caller ever has both skewed costs and huge results and doesn't need input order, an unordered variant is a cleaner escape hatch than complicating ordered `map_results()`.

### Why `buffersize=None` means unbounded (and `'auto'` is the default)

In CPython 3.14, `concurrent.futures.Executor.map(fn, *iterables, buffersize=None)` uses `buffersize=None` to mean unbounded eager submission.
CPython kept `None` as its default for backwards compatibility with Python 3.2: existing code that calls `results = ex.map(...)` inside a `with Executor() as ex:` block and consumes `results` afterwards, or calls `ex.map(...)` for side effects without iterating, would break if submission became bounded by default.

Because `koncurrent` wants a bounded default (`2 * workers`), it cannot simultaneously have `None` mean "use the default" and match `Executor.map(..., buffersize=None)`.
We chose to stay consistent with `Executor.map()` on what `buffersize=None` means:

- `buffersize='auto'` is the default (bounded to `default_buffersize(executor)`, matching `KONCURRENT_EXECUTOR=auto`).
- `buffersize=None` means unbounded, matching `Executor.map(..., buffersize=None)`.
- `buffersize='unbounded'` is an explicit alias for `None`, so call sites can state their intent clearly without relying on readers remembering what `buffersize=None` does.

Note for wrapper libraries (such as DAL classes exposing `self.buffersize`): default the wrapper attribute to `'auto'` (`self.buffersize: koncurrent.BufferSize = 'auto'`), not `None`, since forwarding `None` requests unbounded read-ahead.

### Why serial mode always caps read-ahead at 1

On a serial executor (`SynchronousExecutor`, or a nested map running inline inside a worker of the shared pool, both reporting `_max_workers == 0`), `submit()` executes the callable synchronously before returning.
Read-ahead can never overlap work serially: honouring a large or unbounded `buffersize` would only run everything before yielding the first item, defeating early-stopping consumers (e.g. `--limit 1`) whenever parallelism isn't configured.

`map_results()` therefore always caps effective read-ahead at `1` in serial mode, while still validating `buffersize` first so invalid values (`<= 0`, wrong types) fail identically in serial and parallel runs.
