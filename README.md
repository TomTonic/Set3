# Set3

[![Go Reference](https://pkg.go.dev/badge/github.com/TomTonic/Set3.svg)](https://pkg.go.dev/github.com/TomTonic/Set3)
[![Linter](https://github.com/TomTonic/Set3/actions/workflows/lint.yml/badge.svg)](https://github.com/TomTonic/Set3/actions/workflows/lint.yml)
[![Tests](https://github.com/TomTonic/Set3/actions/workflows/coverage.yml/badge.svg?branch=main)](https://github.com/TomTonic/Set3/actions/workflows/coverage.yml)
![coverage](https://raw.githubusercontent.com/TomTonic/Set3/badges/.badges/main/coverage.svg)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/9470/badge)](https://www.bestpractices.dev/projects/9470)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/TomTonic/Set3/badge)](https://scorecard.dev/viewer/?uri=github.com/TomTonic/Set3)

Set3 is a high-performance, native Golang set implementation built on the Abseil "Swiss table" layout rather than on
`map[type]struct{}`, the standard foundation for most Go set implementations.

Out of the box it is faster than the native map in 182 of the 185 cases measured at twelve elements or more — by a
median of 38%, and by 43% to 75% on iteration — and from a thousand elements up a set created at its final size holds half of
the map's bytes for `uint64` keys and about two thirds for strings. It is smaller and faster at the same time because its slot costs 9 bytes
where the map's costs 17. Unlike a map, Set3 also lets you choose how full the table is, with
`RehashToCapacity(newCapacity)` — a lookup-bound set can trade memory back for a few more percent. The
[Performance](#performance) section shows all of it, one workload at a time, each number with its confidence interval
and the machine's own noise floor beside it.

There is one range where the map is the better choice: [sets that never hold more than eight
elements](#very-small-sets). The map keeps those in a single group, which is smaller than any table Set3 creates and
faster to fill.

The memory lead will mostly go. Go 1.28 is planned to pack the map's slots more tightly. Against that layout Set3 needs
7% to 9% less for a large set created at its final size, and 12% to 15% more for one that grew from empty. The speed lead
stays. Both are measured in [Against the map of Go 1.28](#against-the-map-of-go-128).

The code is derived from [SwissMap](https://github.com/dolthub/swiss) and it implements the "Fast, Efficient, Cache-friendly Hash Table" found in [Abseil](https://abseil.io/blog/20180927-swisstables).
For details on the algorithm see the [CppCon 2017 talk by Matt Kulukundis](https://www.youtube.com/watch?v=ncHmEUmJZf4).
The dependency on x86 assembler for [SSE2/SSE3](https://en.wikipedia.org/wiki/Streaming_SIMD_Extensions) instructions has been removed for portability and speed; the code runs faster without SSE and the necessary additional stack frame.
Hashing is done by the internal [`hashing`](internal/hashing) package, which picks a hash function per element type when a set is created and falls back to Go's own `hash/maphash` for types it has no specialised routine for.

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
internal/hashing/  hash function selection and the per-type hash routines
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
[`lab/setcompare`](lab/setcompare): fourteen workloads, four key types —
`uint64`, `int`, `string` and a struct of three `uint64` — and set sizes from five elements to 2.25
million, or to nine million with `SET3_CMP_HUGE=1`. The sizes are deliberately not powers of two: there
the native map is always at its emptiest, which flatters Set3's memory figures.

What is measured where follows from how programs use sets. In a survey of 4,500 sets in twenty Go projects, a
fifth deduplicate within one loop, a sixth are built and then probed like one side of a join, a sixth hold
constants and are only looked up, a quarter are filled and handed on, and six in ten hold strings. So the join,
the deduplicator, the growing build and two lookup filters run for integers, strings and structs at
every size. Presized builds, iteration, intersection, a graph traversal, and the two lookups repeated with Set3
rehashed to the map's occupancy run at three or four sizes. Only one set in fifteen both inserts and
removes, so the three workloads that keep replacing elements are treated as an edge case and run at two sizes.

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
the M1 Pro the figures below come from, that took nine and a half hours.
Drawing takes an instant. It writes
`lab/results/setcompare/` as CSV, with a `run.txt` naming the machine and the
configuration, and the chart tool turns those into the SVGs below. See
[lab/README.md](lab/README.md) for the knobs.

Read the machine's own verdict on itself before reading any result: `run.txt`
and the `note` column record the noise floor, the cells that drifted, and the
rate at which the setup reported a difference between two runs of *identical*
code. Each process estimates that rate from ten A/A runs, so one process
reporting 30% is what chance alone produces now and then; read the rate across
the whole run instead. In the run below, 112 of 1,200 process results were flagged — 9%, which is about what chance
predicts. A run where that share is well above 10% was taken on a machine that was not holding still, and its
magnitudes should not be quoted.

### Set3 is a curve; a map is a point

This is the measurement that frames all the others. Both axes are costs, so
down and left is better, and the shaded region is everything cheaper than the
native map *on both axes at once*. Each Set3 point is labelled with the
occupancy that produced it.

![Set3's space/time curve, uint64 keys](lab/results/setcompare/loadcurve-uint64.svg)

Read at 7,400 `uint64` elements, 30% hit rate:

| operating point | bytes/element | ns/lookup | vs. the map |
| --- | --- | --- | --- |
| `map[uint64]struct{}` | 39.9 | 12.92 | — |
| Set3 at 0.55 load — **as shipped** | 16.2 | 9.34 | **+28.1%** |
| Set3 at 0.48 load | 18.8 | 8.49 | **+34.8%** |
| Set3 at 0.40 load | 22.4 | 8.20 | **+37.1%** |
| Set3 at 0.34 load | 26.2 | 7.89 | **+39.0%** |
| Set3 at 0.28 load | 32.5 | 7.83 | +39.2% |
| Set3 at 0.23 load | 38.8 | 7.74 | +39.8% |

The curve stops on the left at the default, and that is deliberate: `set3maxAvgGroupLoad`
is 4.8 elements per group of eight, so 0.60 is the highest average occupancy any
table reaches.

Three things follow, and none of them is visible in a single-number comparison.

**The default sits inside the shaded region**, for every key type and size on these charts. How far inside depends on
where the size falls for the map. At 7,400 elements the map is 43% full and Set3 holds 41% of its bytes; at 50,000 the
map is 72% full, about as full as it gets, and Set3 still holds only 64% of its bytes and is 56% faster.

**One step is cheap, and the later ones are not.** Going from 0.55 to 0.48
costs 2.6 bytes per element and buys 6.7 percentage points; going on to 0.40
costs 3.6 more and buys 2.3. From there to 0.23 costs another sixteen bytes and
buys 2.7.

**Past the knee it can reverse.** At 2.25 million elements the curve turns back
up, because the larger table no longer fits where the smaller one did. For `uint64` a lookup
costs 12.51 ns at 0.51 occupancy and 14.09 ns at 0.24 — +50.9% against the map
falling to +45.0%; for `struct3x64` keys the best point is +52.0%, also at 0.51,
falling to +41.2%. For `string` keys the intervals are up to twelve points wide and the turn is not established.

So the actionable advice is short: **leave it alone.** The default is a good
operating point on both axes. If a profile says a particular set is
lookup-bound and you have the memory, one `RehashToCapacity` to about 0.50 — a
capacity 1.2 times the number of elements — is worth two to seven points; below that you are paying
bytes for next to nothing.

#### Why the default is 4.8

`set3maxAvgGroupLoad` was 6.5 — 0.81 occupancy — and that was chosen for
memory alone. It was retuned against measurement: five values, each with its own
build and its own full run of the suite, 61 cells apiece.

That retuning is a record of the decision, not a current measurement. It was
made in September 2026 on a 24-core x86 machine under Linux, with the earlier
hasher and with rtcompare in a single process, and it has not been repeated
with the method behind the rest of this section; ten hours of five builds
would be needed to do so.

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

Of the 200 cells, 185 are at twelve elements or more, and Set3 wins 182 of them. The median is +38%. The other three:

- `churn-fresh` with struct keys at 1,100 elements loses clearly, −28.4% [−29.5%, −27.3%]. See
  [what reclaiming costs](#tombstones-and-the-churn-that-finds-them).
- `build-growing` with strings at 50,000 elements is unresolved, −5.9% [−16.8%, +5.0%]. Set3 grows at 47,524 elements
  and has just paid for it at that size, while the map is about to and has not yet.
- `lookup-hit95` with strings at 45 elements is unresolved, +8.6% [−0.1%, +17.4%].

The table covers those 185 cells except `int`, which takes the same path as `uint64`: it was measured in two workloads
to check that, and gave +38 … +52% on `join` and +29 … +48% on `lookup-hit30`. The remaining fifteen cells are at five
elements and have [a section of their own](#very-small-sets).

| Workload | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| `join` | +38 … +64% | +17 … +42% | +32 … +57% |
| `dedup-stream` | +33 … +47% | +11 … +34% | +32 … +44% |
| `build-growing` | +35 … +55% | −6 … +49% | +21 … +52% |
| `lookup-hit30` | +28 … +56% | +7 … +38% | +24 … +51% |
| `lookup-hit95` | +26 … +47% | +9 … +25% | +33 … +45% |
| `build-presized` | +18 … +52% | +11 … +60% | +22 … +72% |
| `iterate` | +54 … +75% | +43 … +70% | +55 … +75% |
| `intersect` | +56% | +26 … +40% | — |
| `graph-visited` | +27 … +45% | — | — |
| `lookup-hit30-eqload` | +38 … +48% | +16 … +22% | +34 … +50% |
| `lookup-hit95-eqload` | +33 … +40% | +16 … +24% | — |
| `mixed-index` | +43 … +54% | +30 … +34% | — |
| `sliding-window` | +41 … +43% | +21 … +51% | — |
| `churn-fresh` | +33 … +43% | — | −28 … +57% |

Iteration is the most durable difference: Set3 scans its groups linearly, the
native map walks its buckets from a randomised start, and at 335,000 `uint64`
elements that is 3.18 ns against 6.93 ns per element. Building a presized set of
that size takes 6.57 ns against 13.91 ns per element.

The two `-eqload` rows hold the space/time trade fixed and ask what is left when
the operating point is removed from the comparison: the answer is all of it.
At the map's own occupancy Set3 is +38 … +48% faster on `lookup-hit30` with
`uint64` keys. The default's denser table gives some of that back on this
miss-heavy workload where the map happens to be emptier: 9.7 points at 7,400 elements,
2.3 at 1,100 and 1.2 at 2.25 million.

String keys are Set3's weakest case. The narrowest wins at twelve elements or more are `lookup-hit30` at
7,400 strings, +7.4% [+5.6%, +9.2%], and at 300, +8.6% [+5.0%, +12.1%]. `dedup-stream` drops to
+10.8% [+7.6%, +14.0%] at 2.25 million strings: it is `Contains`-then-`Add` over a skewed stream, so a new key is
hashed twice.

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

#### Very small sets

Up to eight elements the native map is a single group of eight slots with no table around it. Set3 starts with three
groups, room for 14 elements, so that the many sets that grow a little further do not have to grow at once. At five
elements that start is what is being measured:

| Workload, 5 elements | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| `build-growing` | −28% | −63% | −71% |
| `dedup-stream` | −12% | +13% | +11% |
| `join` | −10% | +16% | +23% |
| `lookup-hit30` | −11% | +7% | +29% |
| `lookup-hit95` | +29% | +52% | +28% |
| bytes kept, created with `Empty` | 312 against 192 | 504 against 256 | 696 against 336 |

The gap closes as soon as the map needs more than one group. At twelve elements Set3 is
ahead in every workload, by +49 … +55% on `build-growing`. If a program keeps very many sets
that never exceed eight elements, a map is the better container for them. For a set that is created, used and dropped
within one function the bytes matter less, because both containers then live on the stack.

### What it costs

The percentages say who won. These say what it cost, which is what decides
whether a percentage is worth anything. Both axes are logarithmic.

![Cost per operation, uint64 keys](lab/results/setcompare/cost-uint64.svg)

### Memory

Memory is measured as heap still live
after a full collection with the container reachable — not as anything either
container reports about itself — and the measurement is calibrated against a
`[]uint64` of known size on every run. It is taken at 75 sizes, about four per doubling, because the answer depends on
where a size falls between two growths.

![Retained memory per element, uint64 keys](lab/results/setcompare/memory-uint64.svg)

Set3's bytes as a multiple of the map's, averaged over the sizes from 1,000 elements up, with the smaller
sizes from five elements in brackets:

| Fill history | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| created at the right capacity | **0.51×** (0.65×) | **0.64×** (0.81×) | **0.62×** (0.85×) |
| grown from empty | **0.62×** (0.74×) | **0.79×** (0.94×) | **0.77×** (0.99×) |
| filled, then half removed | **0.51×** (0.65×) | **0.64×** (0.81×) | **0.62×** (0.85×) |
| a window after 4× its size in churn | **0.41×** (0.54×) | **0.52×** (0.68×) | **0.44×** (0.62×) |

In absolute terms the first row is 15.6 B/element against the map's 30.8 for
`uint64`, 29.2 against 45.5 for `string`, and 42.4 against 68.4 for
`struct3x64`.

These are averages over a sawtooth. From 1,000 elements up a `uint64` set never holds more than the map, however it was
filled. A set of strings or structs that grew from empty does at 5 of the 44 sizes, by up to 24%, where Set3 has just
grown and the map is about to.

Nearly all of the difference on Go 1.27 comes from one property of the Go runtime: **a `struct{}` value is not free.**
The native map's slot is a struct of key and element, and Go pads a struct whose last field is zero-sized so that a
pointer one past the end cannot escape the object. `struct{uint64; struct{}}`
therefore occupies 16 bytes — exactly as much as `struct{uint64; uint64}`,
which is why a `map[uint64]struct{}` and a `map[uint64]uint64` measure
identically here. With eight control bytes per group of eight slots, the
native map pays 17 bytes per slot. Set3 stores the keys themselves in a
`[8]T` array with one 64-bit control word beside it, and pays 9.

Occupancy matters less than it seems. The map doubles its table, so between two growths it runs from about 42% to about
72% full. A presized Set3 stays between 51% and 60% from 1,000 elements up, and just under 60% at the large
sizes. Averaged over the sizes the two are nearly level; at a power of two, where such comparisons are usually made, the map is at its emptiest and Set3
appears to hold only 42% of its bytes.

The `grown` row includes the headroom of the last growth: a table that grows by half each time lands wherever that
growth put it. `EmptyWithCapacity`,
`RehashToCapacity` and `FromArray` exist to skip that, and the first two size
the table so that the requested count lands exactly at the default load factor.

#### Against the map of Go 1.28

That padding is about to go. Go 1.28 is planned, as of
December 2026, to store the keys of a group side by side and the elements behind
them, so that a `struct{}` value is padded once per group and not once per slot.
A `uint64` slot then costs 10 bytes instead of 17. Go 1.27 can already build
that layout with `GOEXPERIMENT=mapsplitgroup`, so it was measured the same way,
over 148 cells of seven workloads. This is the new map layout in today's
toolchain, not Go 1.28, which changes other things as well.

Set3's bytes as a multiple of the map's, averaged from 1,000 elements up, with the smaller sizes in brackets:

| Fill history | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| created at the right capacity | **0.91×** (1.09×) | **0.92×** (1.11×) | **0.93×** (1.16×) |
| grown from empty | 1.12× (1.24×) | 1.12× (1.27×) | 1.15× (1.34×) |
| filled, then half removed | **0.91×** (1.09×) | **0.92×** (1.11×) | **0.93×** (1.16×) |
| a window after 4× its size in churn | **0.74×** (0.92×) | **0.74×** (0.92×) | **0.66×** (0.85×) |

What is left is a small lead for large sets that know their size, and a clear one for sets that keep replacing
elements. A set grown from empty is larger than that map on average, by up to 80% at the worst size above 1,000 elements,
and at five to seven elements it is 2.4 to 2.7 times as large. `EmptyWithCapacity` and `RehashToCapacity` matter more
there than today.

The speed lead mostly stays. Over all 148 cells the median is +35%, where the same cells give +37% against today's map.
At twelve elements or more Set3 wins 131 of 133:

| Workload | `uint64` | `string` | `struct3x64` |
| --- | --- | --- | --- |
| `join` | +38 … +64% | +17 … +42% | +31 … +56% |
| `dedup-stream` | +29 … +45% | +3 … +34% | +32 … +39% |
| `build-growing` | +30 … +52% | −14 … +44% | +10 … +48% |
| `lookup-hit30` | +26 … +55% | +9 … +39% | +22 … +50% |
| `lookup-hit95` | +21 … +47% | +7 … +26% | +28 … +43% |
| `iterate` | +54 … +76% | +43 … +70% | +54 … +75% |
| `sliding-window` | +35 … +39% | +21 … +47% | — |

The loss is `build-growing` at 50,000 strings again, −13.8% [−26.6%, −1.0%]; `lookup-hit95` at twelve strings is
unresolved. At five elements the picture is that of [today's map](#very-small-sets), except that filling `uint64` falls
to −66%. In this run 11% of the process results were flagged, slightly more than chance predicts. The raw results are in
[`lab/results/setcompare-mapsplitgroup`](lab/results/setcompare-mapsplitgroup).

#### Tombstones, and the churn that finds them

`Remove` can clear a slot outright only when its group has an empty slot to
terminate probes with; in a crowded table it usually does not, and leaves a
tombstone instead. If tombstones counted towards the load limit, a workload that
removes as often as it inserts could push a table to grow while holding a
constant number of elements. `Add` therefore grows the table for live elements
only, and `Remove` keeps the tombstones few. `Add` reuses a tombstone only
when one happens to lie on the probe path of the element being inserted.

Whether tombstones pile up depends on where the new keys come from. A re-inserted key hashes to the home group it had
before and very often lands on its own tombstone, so a window that cycles through a bounded ring of keys reuses them
almost perfectly. A cache, a work queue, or a deduplicator over a live stream
sees keys it has never seen, each probing from a fresh home group, and those
reuse a tombstone only by luck. Before Set3 reclaimed tombstones, such a window over 262 144 `uint64` elements grew its
table from 81 929 groups to 184 409 over 400 turns and had not stopped.

Now neither grows. A set created for 262 144 elements keeps its 54 617 groups, 15.0 bytes per element at 60% occupancy,
after 400 turns with recycled keys and after 400 turns with fresh ones. The suite has a scenario for each,
`sliding-window` and `churn-fresh`, and Set3 allocates nothing in either.

That memory is paid for in time, because a table that stays small has to be reclaimed more often. Replacing one element
costs 36.9 ns at 1,100 `uint64` elements; the previous rule, which let the table grow by half, took 20.7 ns
at 1,000. Set3 is still 33% to 43% faster than the map there. With struct keys it is not
always: at 1,100 elements a replacement costs 48.6 ns against the map's 37.9, the one clear loss at twelve elements
or more. A set that spends its life replacing elements is better off with spare capacity: created with
`EmptyWithCapacity` for a quarter more elements than it holds, the same set needs 34.3 ns per replacement, and for half
more 28.0 ns (rtcompare, six processes; 29% and 42% faster than without).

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
without PGO, by `lab/setbench`, and they are finer than the current suite at the
small end: every size from 1 to 300 elements, one at a time, where the constant costs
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
