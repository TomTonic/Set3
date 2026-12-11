//go:build set3lab

// Package measure is the one way the lab compares the runtime of two pieces of
// code: rtcompare's Compare, repeated across processes by its multiproc
// package and pooled.
//
// One process is one observation. A single process measures one heap layout,
// one set of code addresses and one alignment of the data it built, and two
// candidates can differ by several percent for that reason alone; only the
// scatter between processes says how much of a difference survives a fresh
// start. A hand-rolled A/B loop, a Go benchmark or a single in-process Compare
// cannot see that scatter, which is why the lab no longer uses them. See
// rtcompare's HOWTO.md for the reasoning and lab/README.md for the settings.
//
// A test hands Run its pairs, built with Pair. Each pair builds both candidates'
// data inside its builders, so that the data is laid out after rtcompare's heap
// perturbation and in an order that alternates between processes. Under -short
// the same code runs a cheap smoke schedule that proves the comparison still
// works and says nothing about speed.
//
// This package is behind the set3lab build tag; see lab/README.md.
package measure

import (
	"fmt"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
)

// BatchQuantization is the MaxQuantizationError every lab comparison uses. It
// asks for batches of about a hundred thousand clock ticks, roughly 3 ms here,
// where rtcompare's default asks for a thousand. lab/README.md explains why the
// default is too short for this code: short batches sample cold starts and
// cache states instead of averaging over them.
const BatchQuantization = 0.00001

// ValidationBudget bounds the A/A validation of one comparison in one process;
// see rtcompare.CompareOptions.MaxDuration. Half of it is spent before the
// validation stops starting new runs, and never fewer than ten run.
const ValidationBudget = 30 * time.Second

// Options returns the CompareOptions for one lab comparison.
//
// Outside -short these are the lab's measurement settings: 3 ms batches and a
// validation bounded by ValidationBudget, everything else at rtcompare's
// defaults. Under -short they are a smoke schedule: the fewest repeats Compare
// accepts, rtcompare's default batch length and no validation, which exercises
// every line of the comparison in well under a second and measures nothing.
//
// Use it as the Options of a hand-built multiproc.Pair or workload suite; Pair
// uses it already.
func Options() rtcompare.CompareOptions {
	if testing.Short() {
		return rtcompare.CompareOptions{
			Collect:        rtcompare.CollectOptions{Repeats: rtcompare.MinimumDataPoints},
			SkipValidation: true,
		}
	}
	return rtcompare.CompareOptions{
		Collect:     rtcompare.CollectOptions{MaxQuantizationError: BatchQuantization},
		MaxDuration: ValidationBudget,
	}
}

// Pair is one comparison of candidate A against candidate B under name, with
// the lab's Options.
//
// a and b build their candidate: they create every piece of data the candidate
// reads and return it. Build the data there and not before, or the heap
// perturbation and the alternating build order cannot do their work. A
// candidate's Batch(n) must perform n operations and leave a result in a
// package-level sink, or the compiler may remove the work.
//
// Positive deltas in the results mean A is faster.
func Pair(name string, a, b func() rtcompare.Candidate) multiproc.Pair {
	return multiproc.Pair{Name: name, A: a, B: b, Options: Options()}
}

// Run compares every pair across processes and reports the pooled results in
// the test log.
//
// t must be the top-level test function: the children re-run exactly that test
// up to this call, so everything before it runs once per process and should be
// cheap. Run returns the results in the parent; in a child it skips the rest of
// the test. It skips the whole test under coverage instrumentation, whose
// counters in the hot loops can invert the small differences being measured.
//
// Use it for anything that fits in the caches as well as for anything that does
// not; for structures that are modified while measured, use RunSuite with
// rtcompare's workload.Suite instead.
func Run(t *testing.T, pairs ...multiproc.Pair) multiproc.Results {
	t.Helper()
	skipUnderCoverage(t)
	res := multiproc.RunTest(t, ProcessOptions(t), pairs...)
	logResults(t, res)
	return res
}

// RunSuite is Run for a suite, such as the one rtcompare's workload.Suite
// returns for structures that are modified while measured.
func RunSuite(t *testing.T, suite func(*multiproc.Process) error) multiproc.Results {
	t.Helper()
	skipUnderCoverage(t)
	res := multiproc.RunTestSuite(t, ProcessOptions(t), suite)
	logResults(t, res)
	return res
}

// RunSuiteWith is RunSuite with the caller's process options and without the
// logging, for a suite that records too many comparisons to read as one table
// and reports them itself, such as lab/setcompare.
//
// Start opt from ProcessOptions(t), which carries the arguments the children
// need, and change only the counts: under -short, keep its smoke schedule.
func RunSuiteWith(t *testing.T, opt multiproc.Options, suite func(*multiproc.Process) error) multiproc.Results {
	t.Helper()
	skipUnderCoverage(t)
	return multiproc.RunTestSuite(t, opt, suite)
}

// skipUnderCoverage keeps coverage runs from producing meaningless numbers.
func skipUnderCoverage(t *testing.T) {
	t.Helper()
	if testing.CoverMode() != "" {
		t.Skip("runtime comparisons are skipped under coverage instrumentation; run without -cover")
	}
}

// ProcessOptions returns the multiproc options Run uses for the test t: the
// children run only t, with the parent's -short, because the pairs are built in
// the child and would otherwise run the full schedule under a smoke-test
// parent, and without the go test timeout, which would otherwise kill a long
// child after ten minutes. Under -short the run is four processes, the fewest
// that pool; otherwise the counts are multiproc's defaults.
func ProcessOptions(t *testing.T) multiproc.Options {
	args := []string{"-test.run=^" + regexp.QuoteMeta(t.Name()) + "$", "-test.timeout=0"}
	if testing.Short() {
		// Four processes are the fewest a two-way build-order rotation allows
		// for Combine's minimum of three.
		return multiproc.Options{MinProcesses: 4, MaxProcesses: 4, Args: append(args, "-test.short")}
	}
	return multiproc.Options{Args: args}
}

// logResults writes one summary line per comparison, then rtcompare's full
// rendering, which carries the warnings.
func logResults(t *testing.T, res multiproc.Results) {
	t.Helper()
	if res.Child {
		return
	}
	t.Log("\n" + Summary(res))
	t.Log("\n" + res.String())
	if testing.Short() {
		t.Log("-short: smoke schedule, the numbers above measure nothing")
	}
}

// Summary renders one line per comparison: the median ns/op of A and B over the
// processes, the pooled delta with its interval, and whether it is resolved.
//
// It is the line to quote. rtcompare's own rendering, which Run logs as well,
// has the evidence behind it.
func Summary(res multiproc.Results) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%-52s %10s %10s %9s %20s  %s\n", "comparison (A vs B)", "A ns/op", "B ns/op", "A faster", "interval", "verdict")
	for _, c := range res.Comparisons {
		var a, bb []float64
		warnings := 0
		for _, r := range c.Reports {
			a = append(a, r.NsPerOpA)
			bb = append(bb, r.NsPerOpB)
			warnings += len(r.Warnings)
		}
		p := c.Pooled
		verdict := "not resolved"
		if p.Resolved {
			verdict = "resolved"
		}
		if warnings+len(p.Warnings) > 0 {
			verdict += fmt.Sprintf(", %d warnings", warnings+len(p.Warnings))
		}
		fmt.Fprintf(&b, "%-52s %10.3f %10.3f %+8.2f%% [%+7.2f%%, %+7.2f%%]  %s\n",
			c.Name, rtcompare.Median(a), rtcompare.Median(bb), 100*p.Delta, 100*p.Low, 100*p.High, verdict)
	}
	fmt.Fprintf(&b, "%d processes, %d at a time", res.Processes, max(res.Parallel, 1))
	if !res.Precise {
		b.WriteString(", stopped before every interval was as precise as requested")
	}
	return b.String()
}
