//go:build set3lab

// Copyright 2024 TomTonic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package setcompare

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"
	"unsafe"

	set3 "github.com/TomTonic/Set3"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare/multiproc"
)

// TestWorkloadsAgree verifies that for every workload in the suite, the Set3
// side and the native map side compute the same answer — not merely a
// similar-looking amount of work.
//
// This is the guard that stands in front of every number this package
// produces. A benchmark whose two candidates quietly diverge (a key generator
// that collided, a query stream that turned out to be all misses, a sliding
// window that fell out of step) does not fail: it reports a confident,
// meaningless speedup. Every workload builder therefore ships a Verify closure
// that compares the two containers, and this test runs all of them at a tiny
// size, where a pass takes its input from a pool, at one that has just outgrown
// the first table, and at one that has grown several times.
func TestWorkloadsAgree(t *testing.T) {
	for _, info := range Workloads {
		for _, cell := range cellsAt(info, SizeTiny, SizeFew, 4096) {
			keyType, size := cell.keyType, cell.size
			t.Run(fmt.Sprintf("%s/%s/%d", info.name, keyType, size), func(t *testing.T) {
				w, err := newWorkload(info.name, keyType, size)
				if err != nil {
					t.Fatalf("building the workload failed: %v", err)
				}
				defer w.Release()

				if w.Set3Batch == nil || w.MapBatch == nil {
					t.Fatal("a candidate has no batch function")
				}
				if w.ItemsPerOp <= 0 {
					t.Fatalf("items per operation is %v, so the reported unit would be meaningless", w.ItemsPerOp)
				}
				if err := w.Verify(); err != nil {
					t.Fatalf("the two candidates do not agree: %v", err)
				}
			})
		}
	}
}

// cellsAt lists the cells of a scenario for all its key types at those of the
// given sizes it can run at.
func cellsAt(info scenarioInfo, sizes ...int) []runtimeCell {
	var cells []runtimeCell
	for _, keyType := range info.keyTypes {
		for _, size := range sizes {
			if info.appliesTo(keyType, size) {
				cells = append(cells, runtimeCell{info, keyType, size})
			}
		}
	}
	return cells
}

// TestLocalSetsStayOnTheStack makes sure the suite charges a small set what it
// costs in a real program, where a set that does not leave its function needs no
// memory from the heap.
//
// The join and the deduplication workload run each pass in a function of its own
// for that reason. Moved into the batch closure, the same code allocates every
// set, and nothing but the timings would show it.
//
// It counts what both workloads allocate per element, for Set3 at up to 12
// elements and for the map at 5, and requires nothing.
func TestLocalSetsStayOnTheStack(t *testing.T) {
	if testing.CoverMode() != "" {
		t.Skip("coverage counters make set3.Empty too large to inline")
	}
	for _, scenario := range []string{scJoin, scDedupStream} {
		for _, keyType := range []string{keyTypeUint64, keyTypeString, keyTypeStruct} {
			for _, size := range []int{SizeTiny, SizeSmall} {
				w, err := newWorkload(scenario, keyType, size)
				if err != nil {
					t.Fatal(err)
				}
				var res RuntimeResult
				measureAllocations(w, &res, 1000)
				// The runtime itself allocates a few objects now and then.
				if res.Set3MallocsPerItem*w.ItemsPerOp > 0.1 {
					t.Errorf("%s/%s/%d: Set3 allocates %.2f objects per pass", scenario, keyType, size, res.Set3MallocsPerItem*w.ItemsPerOp)
				}
				if size == SizeTiny && res.MapMallocsPerItem*w.ItemsPerOp > 0.1 {
					t.Errorf("%s/%s/%d: the map allocates %.2f objects per pass", scenario, keyType, size, res.MapMallocsPerItem*w.ItemsPerOp)
				}
			}
		}
	}
}

// TestScheduleFollowsHowSetsAreUsed makes sure the published comparison answers
// for the sets people have: mostly small ones, mostly of strings, filled once and
// then probed, and rarely ones that keep replacing their elements.
//
// The schedule comes from the catalogue in Workloads and Config.schedules.
//
// It counts the cells of a default run and requires that the common uses make up
// more than half of them and run for strings from five elements up, that strings
// get as many cells as uint64 there, and that replacement gets less than a tenth.
// It also requires that asking for a size gives it to every workload that can run
// there.
func TestScheduleFollowsHowSetsAreUsed(t *testing.T) {
	cfg, err := LoadConfig(false)
	if err != nil {
		t.Fatal(err)
	}
	common := []string{scJoin, scDedupStream, scBuildGrowing, scLookupHit30, scLookupHit95}
	churn := []string{scMixedIndex, scSlidingWindow, scChurnFresh}
	cells := runtimeCells(cfg)
	var nCommon, nChurn, nString, nUint64 int
	for _, c := range cells {
		switch {
		case slices.Contains(common, c.info.name):
			nCommon++
			switch c.keyType {
			case keyTypeString:
				nString++
			case keyTypeUint64:
				nUint64++
			}
		case slices.Contains(churn, c.info.name):
			nChurn++
		}
	}
	t.Logf("%d cells: %d for the common uses, %d of them strings, and %d for replacement", len(cells), nCommon, nString, nChurn)
	if 2*nCommon <= len(cells) || nString != nUint64 || nChurn == 0 || 10*nChurn >= len(cells) {
		t.Errorf("of %d cells %d are common uses (%d string, %d uint64) and %d replacement", len(cells), nCommon, nString, nUint64, nChurn)
	}
	for _, name := range common {
		info, _ := scenarioByName(name)
		for _, size := range []int{SizeTiny, SizeSmall, SizeFew, SizeSome, SizeL1, SizeL2, SizeMid, SizeL3} {
			if !cfg.schedules(info, keyTypeString, size) {
				t.Errorf("%s does not run for %d strings", name, size)
			}
		}
	}

	t.Setenv("SET3_CMP_SIZES", "2000")
	if cfg, err = LoadConfig(false); err != nil {
		t.Fatal(err)
	}
	for _, info := range Workloads {
		if !cfg.schedules(info, info.keyTypes[0], 2000) {
			t.Errorf("%s ignores the size asked for", info.name)
		}
	}
}

// TestSmallContainersAreWeighedExactly makes sure the memory figures hold for the
// sets most programs have, which take a few hundred bytes each.
//
// The memory pass weighs containers by how much the heap grows, and one small
// container disappears in what the runtime allocates for itself; the pass
// therefore weighs many together.
//
// It weighs sets of five uint64 grown from empty. Such a set is its struct plus
// three groups of a control word and eight elements, and the allocator rounds
// each up by at most an eighth.
func TestSmallContainersAreWeighedExactly(t *testing.T) {
	res := measureMemoryCell(shapeGrown, keyTypeUint64, SizeTiny, 3)
	want := float64(unsafe.Sizeof(set3.Set3[uint64]{}) + 3*(8+8*8))
	t.Logf("a set of %d uint64 takes %.1f bytes, a map %.1f; the set's parts add up to %.0f", res.Elements, res.Set3Bytes, res.MapBytes, want)
	if res.Set3Bytes < want || res.Set3Bytes > want*9/8 {
		t.Errorf("weighed %.1f bytes for a set whose parts take %.0f", res.Set3Bytes, want)
	}
	if res.MapBytes < 5*8 || res.MapBytes > 1000 {
		t.Errorf("%.1f bytes is not what a map of five uint64 can take", res.MapBytes)
	}
}

// TestBatchesHonourTheirLoopCount verifies that a batch of n operations really
// performs n operations, which is the one assumption rtcompare's whole
// measurement rests on.
//
// If a batch ignores its n, calibration cannot make batches longer and fails
// with "could not reach target batch duration" — or worse, succeeds against a
// constant and reports the time it takes to do nothing. The check is a coarse
// one on purpose: batches at two very different sizes, asserting only that the
// larger one takes materially longer, because anything tighter would be a
// timing assertion in a unit test.
func TestBatchesHonourTheirLoopCount(t *testing.T) {
	for _, info := range Workloads {
		t.Run(info.name, func(t *testing.T) {
			w, err := newWorkload(info.name, info.keyTypes[0], 1024)
			if err != nil {
				t.Fatalf("building the workload failed: %v", err)
			}
			defer w.Release()

			w.Set3Batch(1) // warm
			small := timeBatch(w.Set3Batch, 1)
			large := timeBatch(w.Set3Batch, 64)
			if large <= small {
				t.Fatalf("64 operations took %v and one took %v, so the batch is not looping over n", large, small)
			}
		})
	}
}

func timeBatch(b func(uint64), n uint64) time.Duration {
	start := time.Now()
	b(n)
	return time.Since(start)
}

// TestHashRouteIsWhatTheSuiteClaims verifies that the four key types really do
// take the four different routes through the hashing package that the suite
// says they do.
//
// It matters for reading the results, not for correctness: a row where Set3
// lost on a struct key means something quite different depending on whether it
// hashed the struct as one raw byte block or handed it to hash/maphash. The
// CSV records that per row, and this test is what keeps the recorded value
// honest if the hashing package's eligibility rules ever change.
func TestHashRouteIsWhatTheSuiteClaims(t *testing.T) {
	if !rawBlockEligible[uint64]() {
		t.Error("uint64 should be hashed as a raw byte block")
	}
	if !rawBlockEligible[tenantKey]() {
		t.Error("a struct of three uint64 fields should be hashed as a raw byte block")
	}
	if rawBlockEligible[eventKey]() {
		t.Error("a struct holding a string cannot be hashed as a raw byte block")
	}
	if rawBlockEligible[string]() {
		t.Error("a string is not a fixed-size block")
	}
}

// TestBudgetPlannerStaysInsideItsBudget verifies that the scheduler never
// promises a cell more time than the run allows, and that it degrades in the
// documented order when it cannot.
//
// The suite runs for tens of minutes across ninety-odd cells, and a planner
// that mis-sizes one expensive cell turns that into hours. The planner is
// therefore checked at three regimes: an operation far below the clock's
// resolution, one at the calibration target, and one that costs a tenth of a
// second all by itself.
func TestBudgetPlannerStaysInsideItsBudget(t *testing.T) {
	cases := []struct {
		name    string
		batchNs float64
		budget  time.Duration
		wantFit bool
	}{
		{"a two-nanosecond lookup", 60_000, 15 * time.Second, true},
		{"a one-millisecond pass", 1e6, 15 * time.Second, true},
		{"a hundred-millisecond pass", 1e8, 15 * time.Second, true},
		{"a one-second pass", 1e9, 15 * time.Second, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			step, cost, fits := planBudget(tc.batchNs, tc.budget, 5000)
			if fits != tc.wantFit {
				t.Fatalf("fits=%v, want %v (cost %v at %d runs / %d repeats)", fits, tc.wantFit, cost, step.validationRuns, step.repeats)
			}
			if fits && cost > tc.budget {
				t.Fatalf("planner claimed a fit at %v, over the %v budget", cost, tc.budget)
			}
			if !fits && (step != budgetLadder[len(budgetLadder)-1]) {
				t.Fatalf("a cell that does not fit must fall back to the cheapest rung, got %+v", step)
			}
			if step.repeats < 11 {
				t.Fatalf("%d repeats is below rtcompare's minimum", step.repeats)
			}
		})
	}
}

// TestCompareSuite is the suite itself: it measures Set3 against
// map[T]struct{} across every workload, key type and size in the
// configuration, and writes the CSV files the README charts are drawn from.
//
// This is the entry point a maintainer runs on a quiet machine before updating
// the performance section:
//
//	go test -tags set3lab -run TestCompareSuite -timeout 0 -v ./lab/setcompare
//
// Every timing comes from rtcompare across processes: SET3_CMP_PROCESSES child
// processes, six by default, each measure every cell once with a fresh heap
// layout, a shuffled cell order and an alternating build order, and the parent
// pools them. The memory pass and the description of each cell — occupancy,
// allocation, hash route — involve no timing and run once, in the parent,
// after the children are done. That makes a full run take several times as
// long as one process would — five and a half hours on an M1 Pro at the
// defaults — which is the price of numbers that survive a fresh start. Under
// -short it runs a two-size, one-key-type schedule over four processes into a
// temporary directory, which proves the whole pipeline still works without
// pretending the numbers mean anything; that is what the weekly lab job runs.
//
// The test asserts almost nothing about the measurements themselves, which is
// deliberate — a performance number is not a pass/fail property of the code,
// and a threshold here would either be so loose it never fires or so tight it
// fires on a busy machine. What it does assert is that the run produced rows,
// that they were written, and that the suite did not silently skip everything.
func TestCompareSuite(t *testing.T) {
	cfg, err := LoadConfig(testing.Short())
	if err != nil {
		t.Fatalf("configuration: %v", err)
	}

	var suites []func(*multiproc.Process) error
	if !cfg.SkipRuntime {
		suites = append(suites, RuntimeSuite(cfg))
	}
	if !cfg.SkipLoadCurve {
		suites = append(suites, LoadCurveSuite(cfg))
	}
	started := time.Now()
	var res multiproc.Results
	if len(suites) > 0 {
		opt := measure.ProcessOptions(t)
		if !testing.Short() {
			// Even, so that both build orders are equally represented.
			n := cfg.Processes + cfg.Processes%2
			opt.MinProcesses, opt.MaxProcesses, opt.Parallel = n, n, cfg.Parallel
		}
		opt.Progress = func(r multiproc.Results) {
			t.Logf("[%6.0fs] %d processes done", time.Since(started).Seconds(), r.Processes)
		}
		res = measure.RunSuiteWith(t, opt, multiproc.Suites(suites...))
		if res.Child {
			return
		}
	} else if testing.CoverMode() != "" {
		t.Skip("coverage instrumentation makes timing comparisons meaningless; run without -cover")
	}

	if testing.Short() && os.Getenv("SET3_CMP_OUT") == "" {
		cfg.OutDir = t.TempDir()
	}
	t.Logf("configuration: %s", cfg)
	t.Logf("output: %s", cfg.OutDir)

	var runtimeRows []RuntimeResult
	var memoryRows []MemoryResult
	var curvePoints []LoadCurvePoint
	if !cfg.SkipRuntime {
		t.Log("=== runtime pass ===")
		runtimeRows = DescribeRuntime(cfg)
		PoolRuntime(runtimeRows, res, t.Logf)
	}
	if !cfg.SkipMemory {
		t.Log("=== memory pass ===")
		memoryRows = MeasureMemory(cfg, func(format string, args ...any) { t.Logf(format, args...) })
	}
	if !cfg.SkipLoadCurve {
		t.Log("=== load curve pass ===")
		curvePoints = DescribeLoadCurve(cfg)
		PoolLoadCurve(curvePoints, res, t.Logf)
	}

	elapsed := time.Since(started)
	written, err := WriteResults(cfg, runtimeRows, memoryRows, curvePoints, elapsed)
	if err != nil {
		t.Fatalf("writing results: %v", err)
	}

	t.Logf("=== summary after %s ===", elapsed.Round(time.Second))
	if len(suites) > 0 {
		t.Logf("%d processes, %d at a time; precise as requested: %v", res.Processes, max(res.Parallel, 1), res.Precise)
	}
	if len(runtimeRows) > 0 {
		t.Log("\n" + Summarize(runtimeRows))
	}
	if len(memoryRows) > 0 {
		t.Log("\n" + SummarizeMemory(memoryRows))
	}
	if len(curvePoints) > 0 {
		t.Log("\n" + SummarizeLoadCurve(curvePoints))
	}
	for _, path := range written {
		t.Logf("wrote %s", path)
	}
	t.Logf("batch sink (ignore, it exists so the compiler cannot fold a batch away): %d", SinkValue())

	if !cfg.SkipRuntime {
		assertSomethingWasMeasured(t, runtimeRows)
	}
	if !cfg.SkipMemory && len(memoryRows) == 0 {
		t.Error("the memory pass produced no rows")
	}
}

// assertSomethingWasMeasured fails the run when every cell was skipped, which
// is the one outcome that means the suite is broken rather than the machine
// merely being noisy.
func assertSomethingWasMeasured(t *testing.T, rows []RuntimeResult) {
	t.Helper()
	if len(rows) == 0 {
		t.Fatal("the runtime pass produced no rows at all")
	}
	measured := 0
	for _, r := range rows {
		if !r.Skipped {
			measured++
		}
	}
	if measured == 0 {
		t.Fatalf("all %d cells were skipped; check SET3_CMP_BUDGET and SET3_CMP_HARDCAP", len(rows))
	}
	t.Logf("%d of %d cells were measured", measured, len(rows))
}

// TestMemoryMeasurementIsCalibrated verifies that the memory pass reports the
// footprint of a container it does not know, by first reporting the footprint
// of one whose size is arithmetic.
//
// The memory numbers this suite produces are the surprising ones — a native
// map costs several times what a naive slot count suggests — and a surprising
// number is exactly the kind that has to be defended before it is published.
// A slice of n uint64 occupies 8n bytes and nothing else, so measuring one
// through the same code path the containers go through turns "the ratio looks
// wrong" into a question with an answer.
//
// The tolerance is one percent, which covers the allocator's size classes; a
// failure here means measureOnce is counting something it should not, not that
// the machine was busy.
func TestMemoryMeasurementIsCalibrated(t *testing.T) {
	const n = 1 << 20
	retained, _, _ := measureOnce(func() any { return make([]uint64, n) })

	perElement := retained / n
	if perElement < 7.92 || perElement > 8.08 {
		t.Fatalf("a slice of %d uint64 measured %.4f bytes per element; it is 8 by construction, "+
			"so measureOnce is counting something else", n, perElement)
	}
	t.Logf("calibration: []uint64 measures %.4f bytes per element", perElement)
}

// TestNativeMapFootprintIsWhatWeMeasure records, as an executable note, the
// per-element cost of the container Set3 is compared against.
//
// It is here because the memory result changed drastically with Go's rewrite
// of the map to a Swiss table: on the bucket map that the README's original
// numbers were taken on, map[uint64]struct{} cost about 12 bytes per element,
// and Set3's advantage was the 25% the README still quotes. On the current
// runtime it costs three times that. That is a fact about Go, not about Set3,
// and it deserves to fail loudly when it changes again rather than to be
// discovered in a chart.
//
// The bounds are wide on purpose: this asserts the order of magnitude, so that
// a future Go release which halves or doubles the figure gets noticed.
func TestNativeMapFootprintIsWhatWeMeasure(t *testing.T) {
	const n = 1 << 20
	keys := buildKeys(makeUint64Key, memberDomain, n)

	mapBytes, _, _ := measureOnce(func() any {
		m := make(map[uint64]struct{}, n)
		for _, k := range keys {
			m[k] = struct{}{}
		}
		return m
	}, keys)
	set3Bytes, _, _ := measureOnce(func() any {
		s, _ := buildSet3Shape(shapePresized, keys, n)
		return s
	}, keys)

	mapPer := mapBytes / n
	set3Per := set3Bytes / n
	t.Logf("at %d uint64 elements: Set3 %.2f B/element, map[uint64]struct{} %.2f B/element, ratio %.3f",
		n, set3Per, mapPer, set3Per/mapPer)

	// Nine bytes per slot — eight for the key plus one control byte — divided
	// by the occupancy the library fills to. This is derived from the load
	// constant rather than written down, because the written-down version went
	// stale the moment the default load factor moved from 6.667 to 4.8 and
	// this test started failing for a reason that was not about Go's map at
	// all. set3MaxAvgGroupLoad is itself held against the library by
	// TestLabLoadConstantMatchesTheLibrary.
	const bytesPerSlot = 9.0
	expectedPer := bytesPerSlot / set3MaxReachableLoad
	// The band allows for the group count being rounded up to a prime-sized
	// table and for a presized table carrying its headroom.
	loPer, hiPer := expectedPer*0.85, expectedPer*1.20
	if set3Per < loPer || set3Per > hiPer {
		t.Errorf("Set3 measured %.2f bytes per element; expected %.2f to %.2f, which is %.0f bytes "+
			"per slot at the %.2f occupancy set3maxAvgGroupLoad = %.2f fills to",
			set3Per, loPer, hiPer, bytesPerSlot, set3MaxReachableLoad, set3MaxAvgGroupLoad)
	}
	if mapPer < 15 || mapPer > 60 {
		t.Errorf("map[uint64]struct{} measured %.2f bytes per element, outside the 15 to 60 this was last seen in; "+
			"the runtime's map representation has changed and the README's memory claim needs revisiting", mapPer)
	}
}
