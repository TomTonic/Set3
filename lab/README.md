# lab — experiments and long-running suites

Everything in this directory is **switched off by default**. It is real,
maintained code, but it is not part of the library and it must never slow down
or clutter the everyday `go build ./...` / `go test ./...` cycle.

The switch is a single Go build tag: **`set3lab`**. Every `.go` file below
`lab/` starts with

```go
//go:build set3lab
```

Without the tag the Go tool does not see these packages at all — `go list ./...`
does not name them, `go test ./...` does not run them, and coverage does not
count them. With the tag everything is compiled, vetted, linted, and runnable.

## Which Go the lab runs on

Whatever `go.mod` requires, which is Go 1.27 or newer. That is a deliberate
floor for the whole module, not just for the lab, and it matters here for one
reason worth knowing when comparing old numbers with new: Go 1.27 generates
size-specialized allocation routines for objects under 80 bytes, cutting the
cost of small allocations by up to 30%. A comparison of two containers is
partly a comparison of their allocation behaviour, so a measurement taken on an
older toolchain describes a different runtime.

`run.txt` records the toolchain every measurement was taken on, so a recorded
result always says which runtime it describes. To check whether that change is
what moved a number, `GOEXPERIMENT=nosizespecializedmalloc` turns it back off.

## Running it

```sh
go build   -tags set3lab ./...      # compile everything, including lab
go vet     -tags set3lab ./...
golangci-lint run --build-tags set3lab ./...

go test    -tags set3lab -short ./...   # every suite, cheap paths only
go test    -tags set3lab ./...          # the real thing — hours, not minutes
```

`-short` is the useful middle setting: every suite is compiled and executed, but
the parts that run for tens of minutes skip themselves. That is what CI uses to
prove nothing here has rotted (see `.github/workflows/lab.yml`, weekly and on
demand).

## How the lab measures runtime

One way, everywhere: **rtcompare's `Compare`, repeated across processes by its
`multiproc` package and pooled**, as rtcompare's
[HOWTO](https://github.com/TomTonic/rtcompare/blob/main/HOWTO.md) lays out.
One process measures one heap layout, one set of code addresses and one
alignment of its data, and two candidates can differ by several percent for
that reason alone. Only the scatter between processes says how much of a
difference survives a fresh start, so a single process's verdict — whether
from a hand-written A/B loop, a Go benchmark or an in-process `Compare` — is
not one the lab quotes. There are no Go benchmarks left in the module, and a new
runtime comparison must not add one.

[`measure/`](measure) is the shared harness. A test hands `measure.Run` its
pairs, built with `measure.Pair`, and gets one summary line per comparison —
median ns/op of each side, pooled delta, its interval, the verdict — followed
by rtcompare's full report. It starts the children with the parent's `-short`
and without the test timeout, skips itself under coverage, and under `-short`
runs a four-process smoke schedule that proves the comparison works and
measures nothing. Structures that are modified while measured go through
`measure.RunSuite` with rtcompare's `workload.Suite` instead, whose streams end
where they began; a hand-written insert-then-delete loop does not.

Two rules make a comparison worth running:

- **Build everything a candidate reads inside its builder.** The builders run
  after the heap perturbation and in an order that alternates between
  processes; data built before them defeats both.
- **Call what is being compared directly.** A function passed in as a value is
  an indirect call, which nothing inlines through. Only compare through a
  function value when that is how Set3 calls it — the generated hash closures.

`lab/setcompare` uses the same machinery at a larger scale: every cell is a
named comparison recorded by each process, pooled in the parent (see below).

## What lives here

| Package | What it is |
| --- | --- |
| [`hashalt/`](hashalt) | Hash functions that Set3 does *not* use — candidates that lost the comparison, were never finished, or were superseded. The `Serial*` routines are the byte-block hashes the lane-parallel ones replaced, kept runnable so the speed claim stays checkable. |
| [`hashbench/`](hashbench) | Shared plumbing for the hash experiments: data generators, statistics, small PRNGs. |
| [`hashquality/`](hashquality) | Distribution, uniformity, avalanche and ranking suites over `hashalt` and the production functions, plus the Go authors' SMHasher port retargeted onto `hashing` (`smhasher_test.go`). Some suites run for tens of minutes. |
| [`measure/`](measure) | The runtime harness every comparison here goes through; see above. |
| [`hashperf/`](hashperf) | Runtime comparisons of hash functions: the integer hashes in throughput and latency, the byte hashes against the serial routines they replaced. |
| `../internal/hashing/*_rtcompare_test.go` | Lab code that does not live here. It carries the `set3lab` tag like everything in this directory, but sits in the `hashing` package because it compares package-internal closure builders — the word-mixing struct hasher against the seed-threading chain, generated closures against the maphash fallback, unrolled against looped, the fixed-size block helpers against the generic path — and a replica of any of them would be a baseline nobody could check. Run them with `go test -tags set3lab -run TestRtcompare_ -v ./internal/hashing`. |
| [`inlining/`](inlining) | What it costs `Set3` to call its hash: the library against generated copies of it that differ only in how they reach the hash, down to not calling it at all. `SET3_INLINING_REGEN=1` rewrites the copies after a change to `set3.go` or `compact.go`. |
| [`setbench/`](setbench) | The older `Set3` vs. `map[T]struct{}` measurements: lookup and insert/delete comparisons over five key routes — the only place a float struct key is measured inside a set — and a lookup sweep over sizes, plus the historical fill/lookup series, the memory footprint survey and a randomised operation mix for CPU profiling. |
| [`setcompare/`](setcompare) | The current `Set3` vs. `map[T]struct{}` suite: fourteen workloads, weighted by what programs do with sets, across four key types and nine sizes from five elements to two million, every cell measured in several processes and pooled, plus a calibrated memory pass. Writes CSV. |
| [`cmd/powerchi2/`](cmd/powerchi2) | Chi-squared power and sample-size calculator, used to size the tests in `hashquality`. |
| [`cmd/primetest/`](cmd/primetest) | Standalone driver for the primality search that `internal/prime` does inside the library. |
| [`cmd/setchart/`](cmd/setchart) | Turns `setcompare`'s CSV into the SVG charts the top-level README embeds. |
| [`results/`](results) | Recorded measurement output, kept for reference. |

## Three levels of "off"

Some things are too expensive even for a tagged full run, so they are gated a
second time:

1. **Build tag `set3lab`** — off unless asked for. Applies to everything here.
2. **`testing.Short()`** — the expensive body of a suite is skipped under
   `-short`. Applies to most suites.
3. **Environment variables** — the exhaustive runs stay off until named
   explicitly:

   | Variable | Effect |
   | --- | --- |
   | `SET3_HASH32_EXHAUSTIVE=1` | full 2^32 ranking sweep in `hashquality` |
   | `SET3_HASH32_EXHAUSTIVE_WORKERS=n` | worker count for that sweep |
   | `SET3_STRING_HASH=name` | string hash the SMHasher suite examines: `HashString` (default), `StringPar`, `StringFold`, `StringWide`, `StringMaphash`, or `StringSIMD` in a build with `GOEXPERIMENT=simd` on arm64 |
   | `SET3_HASH_EXHAUSTIVE_MULTI=1` | exhaustive multi-criteria ranking |
   | `SET3_HASH_RANK_SEEDS=n` | number of seeds in the ranking runs |
   | `SET3_RTCOMPARE_SIZE=n` | elements at rest in the `setbench` comparisons (16384 by default) |
   | `SET3_CMP_HUGE=1` | adds the 9-million-element tier to the `setcompare` suite |
   | `SET3_CMP_*` | everything else about `setcompare`: sizes, key types, scenarios, budget |

A handful of suites are hard-skipped with a bare `t.Skip("unskip for …")`
because they run for hours and only make sense when you are looking at their
output. Those say so in the skip message.

## Reproducing the README benchmarks

The charts in the top-level [README](../README.md) come from `setcompare`, in
two steps — measure, then draw:

```sh
go test -tags set3lab -run TestCompareSuite -v -count=1 -timeout 0 ./lab/setcompare
go run  -tags set3lab ./lab/cmd/setchart -in lab/results/setcompare
```

The first command runs every cell in six child processes, one after another,
with a fresh heap layout, a shuffled cell order and an alternating build order
in each, and pools what they measured. That takes about nine and a half hours on an
M1 Pro — several times what one process would, and the price of numbers that
survive a fresh start. The description of each cell (occupancy, allocation,
hash route) and the memory pass involve no timing and run once, in the parent,
afterwards. It writes `runtime.csv`, `memory.csv`, `loadcurve.csv` and
`run.txt` into `lab/results/setcompare`. The
second reads them and writes the SVGs plus `README-snippet.md`, which holds the
markdown to paste. Drawing is instant, so a chart can be reworked without
measuring again.

What runs where follows from how programs use sets, not from what is easy to
measure. In 4,500 sets of twenty Go projects, a fifth deduplicate within one
loop, a sixth are built and then probed like one side of a join, a sixth hold
constants and are only looked up, a quarter are filled and handed on, and six in
ten hold strings. One in fifteen both inserts and removes. So:

| Workloads | Key types | Sizes |
| --- | --- | --- |
| `join`, `dedup-stream`, `build-growing`, `lookup-hit30`, `lookup-hit95` | `uint64`, `string`, struct | all nine, 5 to 2.25 million (`join` to 335,000) |
| `build-presized`, `iterate`, `intersect`, `graph-visited`, and the lookups at equal occupancy (`-eqload`) | those that make sense | three or four |
| `mixed-index`, `sliding-window`, `churn-fresh`, which keep replacing elements | two each | 1,100 and 335,000 |
| `join`, `lookup-hit30` for `int`, to confirm that it behaves as `uint64` | `int` | four |

`SET3_CMP_SIZES` overrides this: every workload then runs at the sizes given.

The README's section on Go 1.28 comes from a second run against the map layout
planned for that release, which Go 1.27 builds on request. It takes about
five and a half hours:

```sh
GOEXPERIMENT=mapsplitgroup \
SET3_CMP_OUT=../results/setcompare-mapsplitgroup SET3_CMP_TAG=mapsplitgroup \
SET3_CMP_SKIP_CURVE=1 SET3_CMP_KEYS=uint64,string,struct3x64 \
SET3_CMP_SCENARIOS=join,dedup-stream,build-growing,lookup-hit30,lookup-hit95,iterate,sliding-window \
  go test -tags set3lab -run TestCompareSuite -v -count=1 -timeout 0 ./lab/setcompare
```

### One setting to know about

`setcompare` does not use rtcompare's default batch length, and the reason
generalises to any suite in this directory. rtcompare sizes batches through
`MaxQuantizationError`, a relative bound on what the *clock* contributes;
its default of 0.001 gives roughly a thousand clock ticks per batch, about
30 microseconds on Linux. That is the right size for the thing it bounds and
much too short for these workloads, for reasons that have nothing to do with
the clock:

- A short batch amortises its own cold start over very few operations. One
  `setcompare` cell calibrated to **five operations per batch** at the default.
- A collection between batches — rtcompare's `GCBetween` — evicts the caches,
  and the two candidates do not re-warm equally: `Set3`'s table is a third the
  size of the native map's. On a workload that allocates nothing, that alone
  moved the answer by five percentage points, in `Set3`'s favour.
- A workload whose working set is tens of megabytes measures cache and TLB
  state as much as it measures code. A short batch samples the state it started
  in instead of averaging over it.

Together those are not a small correction. On the largest cell the suite
measures, a 30-microsecond batch reported **-44.5%** where a converged
measurement reports **+8.3%** — a sign flip across 53 percentage points.

`setcompare` therefore targets a batch **duration** (`targetBatchDuration`,
3 ms) and derives rtcompare's relative knob from the clock precision measured
on the machine, so the batch stays the same length on a 30 ns Linux clock and a
100 ns Windows one. `TestQuantizationTargetDoesNotChangeTheAnswer` is the
standing guard: it re-measures the most sensitive cells at four batch lengths
and fails if doubling the suite's length still moves the answer.

If you write a new comparison in `lab/`, start from that test rather than from
the default. `lab/measure` arrived at the same place independently — its
`MaxQuantizationError: 0.00001` is a 3 ms batch on this machine.

### Running it on a quiet machine

Run it on a machine that is doing nothing else, plugged in, with no CPU
frequency scaling if you can turn it off. The suite will tell you if you did
not: every row carries the noise floor this machine produced between two runs
of identical code, and rows that did not clear it are reported as unresolved
rather than as small wins. A run whose warnings mention a false signal rate
well above 10% was measured on a machine that was not holding still, and its
magnitudes should not be quoted.

Useful settings:

| Variable | Effect |
| --- | --- |
| `SET3_CMP_SIZES=1100,50000` | measure every workload at these set sizes, and only at them. Avoid measuring only powers of two: the native map is always sparse there |
| `SET3_CMP_MEM_SIZES=1100,50000` | measure memory at these sizes instead; the default is four per doubling |
| `SET3_CMP_KEYS=uint64` | measure only this key type |
| `SET3_CMP_SCENARIOS=lookup-hit30,iterate` | measure only these workloads |
| `SET3_CMP_BUDGET=30s` | more time per cell and process (15 s by default), so fewer cells fall back to a reduced schedule |
| `SET3_CMP_PROCESSES=10` | pool over more processes (6 by default): a narrower interval, a proportionally longer run |
| `SET3_CMP_PARALLEL=3` | run that many processes at a time: faster, but it measures a loaded machine, and its results must not be compared with a serial run's |
| `SET3_CMP_HUGE=1` | add the 9-million-element tier |
| `SET3_CMP_SKIP_MEMORY=1` | runtime pass only |
| `SET3_CMP_TAG=pgo` | label the run in `run.txt` |

### The older setbench charts

The previous generation of charts came from `setbench` and is kept because the
data behind them is:

```sh
go test -tags set3lab -v -count=1 -timeout=120m \
  -run "^(TestSet3Fill|TestNativeMapFill|TestSet3Find|TestNativeMapFind)$" \
  ./lab/setbench > lab/results/benchresult.txt
```

Those four tests start with `t.Skip`; comment the skip out first. The full run
takes about 45 minutes. They time Set3 and the map in separate runs of one
process, so they produce absolute series for those charts and not a comparison
— see `setvsmap_test.go`. Do not quote a difference from them.

## Adding something here

Give the new file the `//go:build set3lab` line, put it in the package it
belongs to, and make sure it survives `go test -tags set3lab -short ./...`.
If it takes longer than a few seconds, guard the expensive part with
`testing.Short()` so the weekly CI run stays useful. If it compares runtimes,
it goes through `lab/measure` — see "How the lab measures runtime" — whose
`-short` path is already cheap.
