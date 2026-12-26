# Set3

[![Go Reference](https://pkg.go.dev/badge/github.com/TomTonic/Set3.svg)](https://pkg.go.dev/github.com/TomTonic/Set3)
[![Linter](https://github.com/TomTonic/Set3/actions/workflows/lint.yml/badge.svg)](https://github.com/TomTonic/Set3/actions/workflows/lint.yml)
[![Tests](https://github.com/TomTonic/Set3/actions/workflows/coverage.yml/badge.svg?branch=main)](https://github.com/TomTonic/Set3/actions/workflows/coverage.yml)
![coverage](https://raw.githubusercontent.com/TomTonic/Set3/badges/.badges/main/coverage.svg)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/9470/badge)](https://www.bestpractices.dev/projects/9470)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/TomTonic/Set3/badge)](https://scorecard.dev/viewer/?uri=github.com/TomTonic/Set3)

Set3 is a high-performance, native Golang set implementation built on the Abseil "Swiss table" layout rather than on
`map[type]struct{}`, the standard foundation for most Go set implementations.

Out of the box it holds 42% of the native map's bytes for `uint64` keys and is faster in all 131 measured cases — by a
median of 42%, and by 48% to 74% on iteration. It is smaller and faster at the same time, which is possible because the
two containers sit at different operating points: Set3 fills its table to 60% where the native map stops near 47%, and
its slot costs 9 bytes where the map's costs 17. Unlike a map, Set3 lets you move that operating point with
`RehashToCapacity(newCapacity)` — a lookup-bound set can trade memory back for a few more percent. The
[Performance](#performance) section shows the whole curve, one workload at a time, each number with its confidence
interval and the machine's own noise floor beside it.

The memory lead will shrink. Go 1.28 is planned to pack the map's slots more tightly, which brings the 42% to 75% for a
set created at its final size and leaves a set that has grown or churned level with the map or above it. The speed lead
stays. Both are measured in [Against the map of Go 1.28](#against-the-map-of-go-128).

The code is derived from [SwissMap](https://github.com/dolthub/swiss) and it implements the "Fast, Efficient, Cache-friendly Hash Table" found in [Abseil](https://abseil.io/blog/20180927-swisstables).
For details on the algorithm see the [CppCon 2017 talk by Matt Kulukundis](https://www.youtube.com/watch?v=ncHmEUmJZf4).
The dependency on x86 assembler for [SSE2/SSE3](https://en.wikipedia.org/wiki/Streaming_SIMD_Extensions) instructions has been removed for portability and speed; the code runs faster without SSE and the necessary additional stack frame.
Hashing is done by the [`hashing`](hashing) package, which picks a hash function per element type when a set is created and falls back to Go's own `hash/maphash` for types it has no specialised routine for.

The name "Set3" comes from the fact that this was the 3rd attempt for an optimized datastructure/code-layout to get the best runtime performance.

## Installation

To use the `Set3` package in your Go project, follow these steps:

1. **Initialize a Go module** (if you haven't already):

   ```sh
   go mod init your-module-name
   ```

2. **Add the package**: Simply import the package in your Go code, and Go modules will handle the rest:

   ```go
   import "github.com/TomTonic/Set3"
   ```

3. **Download dependencies**: Run the following command to download the dependencies:

   ```sh
   go mod tidy
   ```

   This will automatically download and install the Set3 package along with any other dependencies.

## Using Set3

The following test case creates two sets and demonstrates some operations. For a full list of operations on the `Set3` type, see [API doc](https://pkg.go.dev/github.com/TomTonic/Set3#Set3).

```go
func TestExample(t *testing.T) {
    // create a new Set3
    set1 := Empty[int]()
    // add some elements
    set1.Add(1)
    set1.Add(2)
    set1.Add(3)
    // add some more elements
    set1.AddAllOf(4, 5, 6)
    // create a second set directly from an array
    set2 := FromArray([]int{2, 3, 4, 5})
    // check if set2 is a subset of set1. must be true in this case
    isSubset := set1.ContainsAll(set2)
    assert.True(t, isSubset, "%v is not a subset of %v", set2, set1)
    // mathematical operations like Unite, Subtract and Intersect
    // do not manipulate a Set3 but return a new set
    intersect := set1.Intersect(set2)
    // compare sets. as set2 is a subset of set1, intersect must be equal to set2
    equal := intersect.Equals(set2)
    assert.True(t, equal, "%v is not equal to %v", intersect, set2)
}
```

## Repository layout

```text
set3.go            the library — the Set3 type and every operation on it
compact.go         in-place tombstone reclamation, called from Remove
hashing/           hash function selection and the per-type hash routines
internal/prime/    the primality search that sizes the control table
lab/               experiments and long-running measurements (see lab/README.md)
```

Everything under `lab/` is compiled out by default. It carries the `set3lab`
build tag, so `go build ./...` and `go test ./...` do not see it at all:

```sh
go test ./...                          # the library — seconds
go test -tags set3lab -short ./lab/... # the experiments too — minutes
```

The linter is configured with the tag on, so the experiment code is still
checked on every run and cannot rot unnoticed. `lab/README.md` explains what
lives there and how to run each suite for real.

## Performance

Set3 is measured against `map[T]struct{}` by the suite in
[`lab/setcompare`](lab/setcompare): thirteen workloads, four key types —
`uint64`, `int`, `string` and a struct of three `uint64` — and set sizes from a thousand elements to two
million by default, or to eight million with `SET3_CMP_HUGE=1`. Eight of the
workloads are shaped after something a program actually does with a set: a
membership filter on a request path, a deduplicator over a skewed event stream,
a sliding dedup window with an expiry, the same window over keys it has never
seen before, a live index under churn, the visited set of a graph traversal, an
inverted-index intersection, and a flush that walks every element. Three isolate
one cost each, because a realistic workload that mixes four costs cannot tell
you which of them moved. The last two repeat the membership workloads with Set3
rehashed to the native map's occupancy, so that the space/time trade is held
fixed and the layouts are compared on their own.

Every number comes with the evidence for it. The suite runs the full
[rtcompare](https://github.com/TomTonic/rtcompare/blob/main/HOWTO.md) protocol:
batches sized so the clock contributes a bounded error, each candidate run
against *itself* first to find out what this machine reports as a difference
when there provably is none, the two candidates then measured interleaved,
each series tested for a trend across the run, and correlated samples resampled
in blocks. A result that does not clear both zero and that noise floor is
reported as **unresolved** rather than as a small win, and such cells are drawn
in the charts rather than dropped.

All figures in this section were measured on an Apple M1 Pro with Go 1.27.5 in
December 2026, unless a passage names another machine. The ones that do are
records of design decisions whose losing variants are no longer in the tree.

```sh
go test -tags set3lab -run TestCompareSuite -v -count=1 -timeout 0 ./lab/setcompare
go run  -tags set3lab ./lab/cmd/setchart -in lab/results/setcompare
```

The measurement runs every cell in six separate processes and pools them; on
the M1 Pro the figures below come from, that took six hours and twenty minutes.
Drawing takes an instant. It writes
`lab/results/setcompare/` as CSV, with a `run.txt` naming the machine and the
configuration, and the chart tool turns those into the SVGs below. See
[lab/README.md](lab/README.md) for the knobs.

Read the machine's own verdict on itself before reading any result: `run.txt`
and the `note` column record the noise floor, the cells that drifted, and the
rate at which the setup reported a difference between two runs of *identical*
code. Each process estimates that rate from ten A/A runs, so one process
reporting 30% is what chance alone produces now and then; read the rate across
the whole run instead. In the run below, 65 of 786 process
results were flagged — 8%, which is about what chance predicts. A run where that share is well above 10%
was taken on a machine that was not holding still, and its magnitudes should
not be quoted.

### Set3 is a curve; a map is a point

This is the measurement that frames all the others. Both axes are costs, so
down and left is better, and the shaded region is everything cheaper than the
native map *on both axes at once*. Each Set3 point is labelled with the
occupancy that produced it.

![Set3's space/time curve, uint64 keys](lab/results/setcompare/loadcurve-uint64.svg)

Read at 16 384 `uint64` elements, 30% hit rate:

| operating point | bytes/element | ns/lookup | vs. the map |
| --- | --- | --- | --- |
| `map[uint64]struct{}` | 36.1 | 14.09 | — |
| Set3 at 0.59 load — **as shipped** | 15.3 | 9.57 | **+32.4%** |
| Set3 at 0.50 load | 18.0 | 8.76 | **+37.8%** |
| Set3 at 0.41 load | 22.0 | 8.28 | **+41.3%** |
| Set3 at 0.34 load | 26.5 | 8.14 | **+42.5%** |
| Set3 at 0.29 load | 31.5 | 8.17 | +42.2% |
| Set3 at 0.24 load | 38.0 | 8.11 | +42.9% |

The curve has no right-hand half, and that is deliberate: `set3maxAvgGroupLoad`
is 4.8 elements per group of eight, so 0.60 is the highest average occupancy any
table reaches. The default *is* the right-hand end.

Three things follow, and none of them is visible in a single-number comparison.

**The default sits inside the shaded region.** As shipped, Set3 is 32% faster
on this workload while holding 42% of the map's bytes. Both axes at once, with
no tuning and no call to `RehashToCapacity`.

**One step left is cheap, and the last ones are not.** Going from 0.59 to 0.50
costs 2.8 bytes per element and buys 5.3 percentage points; going on to 0.41
costs four more and buys 3.5. From there to 0.24 costs another sixteen bytes —
putting Set3 *above* the map's 36.1 — and buys 1.6 more. The knee is around
0.41: +41.3% at 61% of the map's memory.

**Past the knee it can reverse.** At two million elements the curve turns back
up, because by then the table stops fitting where it did. For `uint64` a lookup
costs 12.63 ns at 0.42 occupancy and 14.06 ns at 0.24 — +50.1% against the map
falling to +45.0%; for `struct3x64` keys the best point is +50.2% at 0.51,
falling to +41.4%. Those intervals are four to eight points wide, so where
exactly the peak sits is approximate; for `string` keys they are wider still and
the turn is not established. The optimum occupancy is a function of your working
set, which is exactly why the knob exists and why the chart is a curve rather
than a recommendation.

So the actionable advice is short: **leave it alone.** The default is a good
operating point on both axes. If a profile says a particular set is
lookup-bound and you have the memory, one `RehashToCapacity` to about 0.50 is
worth a few percent, and one to about 0.40 a few more; below that you are paying
bytes for next to nothing.

#### Why the default is 4.8

`set3maxAvgGroupLoad` was 6.667 — 0.83 occupancy — and that was chosen for
memory alone. It was retuned against measurement: five values, each with its own
build and its own full run of the suite, 61 cells apiece.

That retuning is a record of the decision, not a current measurement. It was
made in September 2026 on a 24-core x86 machine under Linux, with the earlier
hasher and with rtcompare in a single process, and it has not been repeated
with the method behind the rest of this section; ten hours of five builds
would be needed to do so. The current run does confirm the property 4.8 was
chosen for: at 4.8, no cell of the suite loses.

| `set3maxAvgGroupLoad` | occupancy | `uint64` B/elem | vs. map | `lookup-hit30`, 6 cells | worst cell in the suite |
| --- | --- | --- | --- | --- | --- |
| 6.5 | 0.81 | 11.1 | 0.31× | −25.2% … +10.0% | −25.2% |
| 5.5 | 0.69 | 13.1 | 0.36× | +5.6% … +26.0% | −11.6% |
| **4.8** | **0.60** | **15.0** | **0.42×** | **+13.5% … +29.9%** | **−8.1%** |
| 4.2 | 0.53 | 17.1 | 0.48× | +16.3% … +31.5% | −7.4% |
| 3.6 | 0.45 | 20.0 | 0.55× | +14.5% … +33.9% | −37.4% |

The median across all 61 cells barely moves — +30.1%, +30.0%, +30.7%, +31.5%,
+29.9% — so the choice is not about the typical case at all. What moves is the
worst case. At 6.5 the table is tight enough that `lookup-hit30` *loses* to the
native map in four of six cells: −25.2% for `string` keys at 16 384 elements,
−17.0% for `uint64`, and Set3 is then on the wrong side of the shaded region in
the chart above. At 3.6 it fails from the other direction — `build-growing` with
`string` keys at two million falls to −37.4%, because a roomier table means more
memory to touch while filling it.

4.8 is the largest value at which nothing in the suite loses by more than 8%,
and it keeps the memory ratio under a half. 4.2 is marginally better on speed
for 14% more memory; that is the trade the default declines and
`RehashToCapacity` exposes.

### Workload by workload

Positive means Set3 is faster. The whisker is the 95% confidence interval, the
pale band is the noise floor, and a grey bar established nothing. Set3 is at
its default occupancy here except in the `-eqload` rows, which repeat the
membership workloads with it rehashed to the map's.

![Set3 vs map[uint64]struct{}](lab/results/setcompare/speedup-uint64.svg)

All 131 cells cleared both zero and this machine's noise floor, and every one of
them is a win. The median is 42% over the 119 cells of the table below; the
other twelve are `int` keys, which take the same path as `uint64` and would only
count it twice. An `int` set was measured in three workloads to check that:
+29 … +46% on `lookup-hit30`, +53 … +54% on `build-growing` and +63 … +65% on
`sliding-window`.

| Workload | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| `iterate` | +59 … +74% | +48 … +66% | +60 … +73% |
| `build-presized` | +42 … +74% | +33 … +68% | +46 … +75% |
| `sliding-window` | +62 … +64% | +48 … +53% | — |
| `churn-fresh` | +61 … +64% | — | +24 … +60% |
| `intersect` | +50 … +67% | +30 … +50% | — |
| `build-growing` | +52 … +54% | +29 … +35% | — |
| `mixed-index` | +34 … +51% | +14 … +34% | — |
| `graph-visited` | +32 … +47% | — | — |
| `lookup-hit30` | +29 … +50% | +10 … +27% | +26 … +51% |
| `lookup-hit30-eqload` | +36 … +48% | +15 … +29% | +34 … +48% |
| `lookup-hit95` | +33 … +41% | — | +35 … +48% |
| `lookup-hit95-eqload` | +32 … +45% | — | +24 … +43% |
| `dedup-stream` | +37 … +42% | +9 … +18% | +32 … +37% |

Iteration is the most durable difference: Set3 scans its groups linearly, the
native map walks buckets from a randomised start, and at two million `uint64`
elements that is 3.19 ns against 8.12 ns per element. Building a presized set of
two million is 11.66 ns against 45.39 ns per element — most of which is not
hashing but touching under half as much memory.

The two `-eqload` rows hold the space/time trade fixed and ask what is left when
the operating point is removed from the comparison: the answer is most of it.
At the map's own occupancy Set3 is +36 … +48% faster on `lookup-hit30` with
`uint64` keys. The default's denser table gives some of that back on this
miss-heavy workload — 6.1 points at 16 384 elements, 7.2 at 262 144 and 1.3 at
two million; at a thousand the default is the faster of the two. On the hit-heavy
`lookup-hit95` the two rows are within about five points of each other in either
direction, except for `struct3x64` at two million, where the roomier table is
13 points behind and the interval is 14 points wide. That is the curve above
seen from the other side: the default trades a few points of lookup speed for
less than half the memory, and mostly where lookups miss.

String keys remain Set3's weakest case, though no longer a losing one. The
narrowest wins are `dedup-stream` at two million strings, +9.4% [+8.3%, +10.4%],
and `lookup-hit30` at 16 384, +9.6% [+9.0%, +10.2%]. `dedup-stream` is
`Contains`-then-`Add` over a skewed stream, so it pays the hash twice per event
against a map that pays it once and reuses the lookup's position; a string hash
is expensive enough for that to show.

![Set3 vs map[string]struct{}](lab/results/setcompare/speedup-string.svg)

The hash is a large share of a small-set string lookup — about 3 of the 12 ns
at a thousand elements. `TestStringHashRoutes` puts Set3's routine at 3.14 ns
against the runtime's 4.54 ns for a 20-byte key, 30.6% faster [29.3%, 31.9%], even though the runtime hashes strings with AES
instructions on this processor. It used to be the other way round, and what
made it so was a serial dependency chain of widening multiplies — an N-word key
cost 2N multiplies that the processor could not overlap, because each one needed
the previous one's result.

That chain is gone. The byte routines are now a specialization of
`memHashFallback` from the Go runtime's own map hasher — the Go authors'
adaptation of [wyhash](https://github.com/wangyi-fudan/wyhash) — which consumes
words in independent lanes and closes with two mixing steps instead of one per
word. Set3 specializes it to native endianness, derives its four secret words
from the per-set seed instead of a process-global random array, and pins the hot
fixed key sizes to straight-line entry points. It also departs from the original
in one place: from 17 to 48 bytes the parts of a key are mixed side by side
instead of one after another. Strings longer than 128 bytes go to `hash/maphash`
after all, because from there on the AES instructions win.

Measured as latency, where nothing can overlap, and pooled over six processes:
a 16-byte key falls from 9.97 ns to 3.39, a 24-byte struct key from 13.00 to
4.39, a 32-byte one from 16.01 to 4.28, a 24-byte string from 18.85 to 10.09 and
a 64-byte string from 35.93 to 12.05. `lab/hashperf` keeps the superseded
routine runnable as the baseline, so the comparison stays checkable.

Quality is not argued from the speedup. `lab/hashquality/smhasher_test.go` is the
Go authors' port of [SMHasher](https://github.com/aappleby/smhasher) retargeted
onto this package — sanity, appended zeros, small keys, all-zero lengths, two
nonzero bytes, cyclic repeats, sparse bit patterns, block permutations, windowed
rotations, text, avalanche and seed sensitivity, all measured against a collision
bound derived from the birthday paradox. The `hashing` package carries its own
structural tests on top of that, including one that pins the read window to
exactly the key and one that holds each fixed-size entry point equal to the
generic path.

#### Struct keys that are not one block

A struct of integers or pointers merges into a single block of memory and goes
straight through the routine above — that is the `struct3x64` column here, and
it never had a problem. A struct holding floats cannot: -0.0 and +0.0 compare
equal and must not hash apart, every NaN has to hash alike, and the padding
between fields holds whatever was there before. The generator therefore used to
hash such a struct one field at a time, threading each field's hash into the
next as its seed. An N-field struct cost 2N widening multiplies that the
processor could not overlap, because each one needed the previous one's result.

It no longer does. Fields that reduce to a canonical 64-bit word — a float, a
complex part, an eight-byte run of byte-stable fields — are turned into a word
sequence, and that sequence is hashed by `wyBlock`'s own arithmetic, which
consumes two words per multiply and, from three words on, runs those multiplies
side by side. Fields that cannot become a word keep threading the seed, and
strings deliberately do: `HashString` is a real call, so the calls serialize
whatever the data dependencies say, and lane-mixing three string fields
measured 6% *slower* than chaining them (single process, on the earlier x86
machine).

Measured with rtcompare in six processes and pooled, comparing the two closures
the generator builds for the same type over 256 distinct values:

| struct shape | chain | words | words are faster by | 95% interval |
| --- | --- | --- | --- | --- |
| 2 × `float64` | 4.04 ns | 2.48 ns | **38.5%** | 38.5 … 38.5% |
| 3 × `float64` | 5.90 ns | 4.11 ns | **30.4%** | 30.3 … 30.4% |
| 4 × `float64` | 7.46 ns | 4.83 ns | **35.3%** | 35.3 … 35.3% |
| 6 × `float64` | 11.03 ns | 6.72 ns | **39.1%** | 39.1 … 39.1% |
| 8 × `float64` | 15.13 ns | 8.39 ns | **44.6%** | 44.6 … 44.6% |
| 3 × `float32` | 6.83 ns | 4.04 ns | **40.9%** | 40.9 … 41.0% |
| 4 × `float32` | 9.33 ns | 4.68 ns | **49.8%** | 49.8 … 49.9% |
| 6 × `float32` | 14.82 ns | 6.42 ns | **56.7%** | 56.6 … 56.7% |
| 8 × `float32` | 20.36 ns | 8.87 ns | **56.4%** | 56.4 … 56.5% |
| 2 × `complex128` | 5.85 ns | 4.83 ns | **17.5%** | 17.4 … 17.6% |
| 2 × `int64` + `float64` | 4.04 ns | 3.42 ns | **15.3%** | 15.3 … 15.3% |
| 2 × `float64` + `string` | 5.90 ns | 4.92 ns | **16.9%** | 16.6 … 17.3% |

Every row is resolved. The `float32` rows gain most because the chain hashed
each float32 with splitmix64: two dependent multiplies for four bytes of input.

One case is still declined: a struct mixing four-byte and eight-byte words, an
`int32` beside a `float64` for instance. Supporting it needs a second branch
per word to choose the load width, and that branch was measured to cost more
than the mixing saves — 7.22 ns against 3.65 on six words, in a single-process
measurement on the earlier x86 machine. Such a type keeps
the chain and is correct, just not accelerated.

The mixing is not new arithmetic. Each of the seven word mixers is a
transcription of `wyBlock` at one length, and
`TestWordMixersAreTheGenericPath` requires each to return exactly what the
generic routine returns for the same bytes — an exact oracle rather than a
statistical argument. On top of that, `TestWordPathMatchesAnIndependentWordSequence`
spells out by hand which words each type should produce, and
`TestWhichTypesTakeTheWordPath` pins the classification including every
declined case.

The chart below does not exercise this path: `struct3x64` is three `uint64`
fields, which merge into one 24-byte block and never took the per-field path at
all.

![Set3 vs map[struct]struct{}](lab/results/setcompare/speedup-struct3x64.svg)

### What it costs

The percentages say who won. These say what it cost, which is what decides
whether a percentage is worth anything. Both axes are logarithmic.

![Cost per operation, uint64 keys](lab/results/setcompare/cost-uint64.svg)

### Memory

Set3 holds between 42% and 83% of the native map's bytes, depending on the key
type and on how the container was filled. This is measured as heap still live
after a full collection with the container reachable — not as anything either
container reports about itself — and the measurement is calibrated against a
`[]uint64` of known size on every run.

![Retained memory per element, uint64 keys](lab/results/setcompare/memory-uint64.svg)

At two million elements:

| Fill history | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| created at the right capacity | **0.42×** | **0.53×** | **0.52×** |
| grown from empty | **0.54×** | **0.70×** | **0.68×** |
| filled, then half removed | **0.42×** | **0.53×** | **0.52×** |
| a window after 4× its size in churn | **0.62×** | **0.80×** | **0.78×** |

In absolute terms the first row is 15.0 B/element against the map's 36.1 for
`uint64`, 28.3 against 53.3 for `string`, and 41.7 against 80.1 for
`struct3x64`.

Two mechanisms account for all of the difference on Go 1.27, and both are
properties of the Go runtime rather than of anyone's benchmark:

1. **A `struct{}` value is not free.** The native map's slot is a struct of key
   and element, and Go pads a struct whose last field is zero-sized so that a
   pointer one past the end cannot escape the object. `struct{uint64; struct{}}`
   therefore occupies 16 bytes — exactly as much as `struct{uint64; uint64}`,
   which is why a `map[uint64]struct{}` and a `map[uint64]uint64` measure
   identically here. With eight control bytes per group of eight slots, the
   native map pays 17 bytes per slot. Set3 stores the keys themselves in a
   `[8]T` array with one 64-bit control word beside it, and pays 9.
2. **The occupancy differs.** At 17 bytes per slot, 36.1 bytes per element works
   out to 2.12 slots per element, so the map runs about 47% full. Set3 runs to
   its limit of 4.8 slots in 8, which is 60%.

Nine bytes per slot at 60% against seventeen at 47% is the whole of it: 15.0
against 36.1. Note what that is *not*: it is not waste on either side. A lower
load factor buys shorter probe sequences, and the native map spends memory on
exactly that — which is what
[the curve above](#set3-is-a-curve-a-map-is-a-point) is measuring. The two
mechanisms are separable: the padded slot is worth a factor of about 1.9
whatever the occupancy, so at an identical load factor Set3 would hold roughly
53% of the bytes. Only the remaining 11 points are the tuning.

The `grown` row is one growth's worth of headroom: a table that arrives at two
million elements by doubling its way up lands wherever the last growth put it,
which averages out to 0.54 rather than 0.42. `EmptyWithCapacity`,
`RehashToCapacity` and `FromArray` exist to skip that, and the first two size
the table so that the requested count lands exactly at the default load factor.

#### Against the map of Go 1.28

The first of those two mechanisms is about to go. Go 1.28 is planned, as of
December 2026, to store the keys of a group side by side and the elements behind
them, so that a `struct{}` value is padded once per group and not once per slot.
A `uint64` slot then costs 10 bytes instead of 17. Go 1.27 can already build
that layout with `GOEXPERIMENT=mapsplitgroup`, so it was measured the same way,
over 68 cells of seven workloads. This is the new map layout in today's
toolchain, not Go 1.28, which changes other things as well.

Set3's bytes as a multiple of the map's, at two million elements:

| Fill history | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| created at the right capacity | **0.75×** | **0.76×** | **0.78×** |
| grown from empty | 0.98× | 0.99× | 1.02× |
| filled, then half removed | **0.75×** | **0.76×** | **0.78×** |
| a window after 4× its size in churn | 1.12× | 1.14× | 1.17× |

What is left of the memory lead is the occupancy, and only a set that knows its
size keeps it. A set grown from empty is level with that map, and one that has
gone through a long churn is 12% to 17% larger; at other sizes the worst case is
25%. `EmptyWithCapacity` and `RehashToCapacity` matter more there than today.

The speed lead mostly stays. Set3 is faster in all 68 cells, by a median of 43%
where the same cells give 48% against today's map:

| Workload | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| `iterate` | +59 … +73% | +47 … +68% | +59 … +73% |
| `build-presized` | +34 … +70% | +27 … +68% | +45 … +75% |
| `sliding-window` | +57 … +65% | +49 … +52% | — |
| `build-growing` | +44 … +50% | +20 … +31% | — |
| `mixed-index` | +30 … +44% | +17 … +35% | — |
| `lookup-hit30` | +25 … +43% | +10 … +26% | +26 … +44% |
| `lookup-hit95` | +28 … +37% | — | +33 … +43% |

The map gains most where the tables are large, because it then touches less
memory. The raw results are in
[`lab/results/setcompare-mapsplitgroup`](lab/results/setcompare-mapsplitgroup).

#### Tombstones, and the churn that finds them

`Remove` can clear a slot outright only when its group has an empty slot to
terminate probes with; in a crowded table it usually does not, and leaves a
tombstone instead. If tombstones counted towards the load limit, a workload that
removes as often as it inserts could push a table to grow while holding a
constant number of elements. `Add` therefore grows the table for live elements
only, and `Remove` keeps the tombstones few. `Add` reuses a tombstone only
when one happens to lie on the probe path of the element being inserted.

Whether that drifts depends entirely on where the new keys come from, and the
difference is stark enough that a suite can measure one and miss the other.
Measured at a constant 262 144 `uint64` elements, with and without the in-place
compaction described below:

| key source | window turns | without compaction | with it |
| --- | --- | --- | --- |
| a ring of `2n` keys cycled through | 400 | 22.50 B/element, 40% full | 22.50 B/element, 40% full |
| fresh keys, never repeating | 20 | 33.76 B/element, 27% full | 22.50 B/element, 40% full |
| fresh keys, never repeating | 400 | 50.65 B/element, 18% full | 22.50 B/element, 40% full |

A re-inserted key hashes to the home group it had before and very often lands on
its own tombstone, so a cyclic window reuses tombstones almost perfectly and
never drifts at all. A cache, a work queue, or a deduplicator over a live stream
sees keys it has never seen, each probing from a fresh home group, and those
reuse a tombstone only by luck. Without compaction that table grew from 81 929
groups to 122 921 to 184 409 over the run and had not stopped; with it, it
settles after one growth and stays there for as long as the workload runs.

This is why the suite now has two churn scenarios rather than one.
`sliding-window` cycles a bounded ring and measures the first row above — it
could not have shown this defect at any size or duration. `churn-fresh` is the
same fixed-size window over keys the container has never seen, and it is the row
that decides whether tombstones are reused or merely accumulate. Both now report
0.000 B/op in steady state, which is the point: the growth is gone, not merely
amortised.

The reclamation is `compactInPlace` in [compact.go](compact.go), Abseil's
`drop_deletes_without_resize`: it rewrites the control bytes so that every
tombstone becomes empty and every live element becomes a tombstone, then walks
the table moving each element to where it would now probe to, swapping when the
target is still occupied. It allocates nothing — no second table — and a test
asserts that at several sizes. `Remove` calls it when tombstones reach an eighth
of the element limit, so a group of eight never holds more than 5.4 elements and
tombstones on average. A higher threshold would compact less often and make
lookups in a churning set slower.

The check lives in `Remove` rather than in `Add` for two reasons: tombstones are
created there and nowhere else, and removal is the rarer operation in practice,
so the branch is on the colder path. Not every `Remove` creates a tombstone
either, so the condition is only evaluated when one was just made.

Note also that these figures moved with Go itself. On the bucket map that this
README's original 25% figure was taken on, `map[uint64]struct{}` cost about 12
bytes per element; the Swiss-table rewrite in Go 1.24 tripled it. The suite
carries that as an executable note — `TestNativeMapFootprintIsWhatWeMeasure`
fails if the runtime's representation changes again.

### Profile-Guided Optimization

`Set3` hashes integers, floats, pointers and channels of four and eight bytes
inline. For strings, structs and the remaining types it picks a hash function
when the set is created and calls it through a function value, which the compiler
cannot resolve on its own. [Profile-guided optimization](https://go.dev/doc/pgo)
can: with a profile that covers the hot path, it puts a guarded direct call in
place of the indirect one.

What that is worth today has not been measured. Before the inline hashes
existed, in September 2026, PGO made Set3 +3.9% faster over 59 cells, with a 95%
bootstrap interval of [+1.7%, +5.1%]; part of that is now there without a
profile. The native map gained +1.3% in the same runs, and the lead over it
moved by +0.7pp with an interval of [−0.4pp, +1.3pp], which includes zero.
Collect PGO because it makes your program faster, not because it changes this
comparison.

PGO is applied by the binary being built, not by this library, so the win is
yours to collect: record a CPU profile of your application under a realistic
load, drop it in your main package as `default.pgo`, and rebuild. Nothing in
`Set3` needs to change.


### Earlier measurements (v0.4.0, Go 1.23)

The charts below predate the suite above. They were produced with
[v0.4.0](https://github.com/TomTonic/Set3/releases/tag/v0.4.0) on Go 1.23.1
without PGO, by `lab/setbench`, and they cover a range the current suite does
not: every size from 1 to 300 elements, one at a time, where the constant costs
of allocating a container still dominate. Raw results are
[in plain text](lab/results/benchresult.txt); see
[lab/README.md](lab/README.md) for how to reproduce them.

#### Inserting Nodes into an Empty Set

The following chart illustrates the time required to insert random uint64 values into newly allocated sets.
The displayed times encompass the set allocation process.
All sets were allocated with an initial capacity of 21 elements, the default in Set3 at the time; today it is 14.
As a result, rehashing occurs—sometimes multiple times—for larger sets.
This effect is clearly visible in the two charts below.

n = 1 ... 300 (step size +1, linear scale)
![Time for Inserting n Random Elements into an Empty Set, n = 1 ... 300 (step size +1, linear scale)](https://github.com/user-attachments/assets/b2496fb4-2ff8-4539-9e95-748d108df830)

Please note that the memory chart displays the total memory consumption divided by the number of elements in the set.
This effectively represents the memory usage for storing a single element, i.e., 8 bytes.
Additionally, be aware of the lower bound of 10 bytes and the logarithmic scale of the y-axis.

n = 1 ... 300 (step size +1, linear scale)
![Memory required to store an Element in a Set of Size n, n = 1 ... 300 (step size +1, linear scale)](https://github.com/user-attachments/assets/ba04f5cf-bca1-453b-9f90-e55d9ede58e5)

#### Searching Nodes in a Populated Set

The following chart illustrates the time required to determine whether a random value is present in the set.
The test driver maintains a 30% hit ratio, ensuring that 30% of the queried values are contained within the set, while the remaining 70% are not.
The x-axis represents sets of varying sizes, and the y-axis indicates the average time taken to look up a random value in a set of the corresponding size.

n = 1 ... 300 (step size +1, linear scale)
![Time for Searching Random Values in a Set of Size n, 30% Hit Rate, n = 1 ... 300 (step size +1, linear scale)](https://github.com/user-attachments/assets/bf77efc4-fb60-4de4-a65e-087318e3958c)
