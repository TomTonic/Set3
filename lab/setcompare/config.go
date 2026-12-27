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
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Size tiers used across the suite. The four below a thousand are the sizes most
// sets in real programs have: they are created, filled and dropped within one
// function, and what creating them costs matters as much as what a lookup does.
// The others are spread over three orders of magnitude, because the interesting
// part of comparing large tables is where they stop fitting into a cache level,
// and that boundary moves with the machine.
//
// They are also spread over the native map's growth cycle. The map doubles, so
// how full it is depends on where between two doublings a size falls: about 44%
// just after a table has split, 87% just before. Powers of two, which this suite
// used to measure, all sit at the same, sparse place and make the map look
// larger than it usually is. From SizeL1 on, successive tiers are a factor of about
// 6.7 apart, two and three quarter doublings, so that each of the first four
// meets the map a quarter of a cycle away from the others: presized, it is about
// 51, 43, 72 and 60 percent full. TestSizesCoverTheMapsGrowthCycle checks the
// spread.
const (
	// SizeTiny fits into the single group of eight slots a new map starts with,
	// and into the first table of an empty Set3.
	SizeTiny = 5
	// SizeSmall no longer fits into the map's first group and still fits into
	// Set3's first table.
	SizeSmall = 12
	// SizeFew has outgrown the first table of both.
	SizeFew = 45
	// SizeSome is a few kilobytes: a table that has grown several times and
	// still is in the L1 cache.
	SizeSome = 300
	// SizeL1 fits in L1/L2 on every machine — pure instruction cost, no misses.
	SizeL1 = 1_100
	// SizeL2 is a table of about a hundred kilobytes, around the L1 boundary.
	SizeL2 = 7_400
	// SizeMid is around the L2 boundary on a typical desktop core, and the tier
	// at which the native map is at its densest.
	SizeMid = 50_000
	// SizeL3 sits inside L3 on most server parts and outside it on laptops.
	SizeL3 = 335_000
	// SizeRAM is well past any cache: every probe is a memory access.
	SizeRAM = 2_250_000
	// SizeHuge is the "does this still hold up" size. Off by default because
	// one cell at this size keeps both containers plus their key material
	// resident, which is several gigabytes for the string key type.
	SizeHuge = 9_000_000
)

// memorySizesPerDoubling is how finely the memory pass samples sizes. Retained
// memory follows a sawtooth over each doubling, for both containers but at
// different places, so a ratio at one size says little and only an average over
// whole doublings can be quoted.
const memorySizesPerDoubling = 4

// memorySizes returns the sizes the memory pass measures by default, evenly
// spaced on a logarithmic axis from SizeTiny to SizeRAM, 31 below SizeL1 and
// eleven whole doublings from there.
// SizeL1 is one of them, which keeps the others off the powers of two.
func memorySizes() []int {
	var sizes []int
	first := int(math.Round(memorySizesPerDoubling * math.Log2(float64(SizeTiny)/SizeL1)))
	for i := first; ; i++ {
		n := int(math.Round(SizeL1 * math.Pow(2, float64(i)/memorySizesPerDoubling)))
		if n > SizeRAM {
			return sizes
		}
		sizes = append(sizes, n)
	}
}

// Config is the knob board for one suite run. Every field is settable through
// an environment variable so a run can be retargeted without editing code,
// which matters because these runs are long and are usually launched from a
// shell on a quiet machine rather than from an editor.
//
// Call [LoadConfig] to build one; the zero value is not usable.
type Config struct {
	// OutDir is where the CSV files are written. SET3_CMP_OUT.
	OutDir string

	// Budget is the wall-clock time one comparison cell may take. It decides
	// how many validation runs and repeats a cell gets: cheap cells get the
	// rtcompare defaults, expensive ones get fewer. SET3_CMP_BUDGET.
	Budget time.Duration

	// HardCap is the point at which a cell is skipped rather than measured.
	// A cell whose cheapest admissible setting still exceeds this is recorded
	// as skipped, with its estimated cost, instead of stalling the run.
	// SET3_CMP_HARDCAP.
	HardCap time.Duration

	// Sizes are the set sizes the runtime pass measures, and the memory pass as
	// well if SET3_CMP_SIZES sets them. Comma separated.
	Sizes []int

	// AllSizes runs every workload at all of Sizes. Off by default: workloads
	// that isolate one cost, or stand for a rare use, name the few sizes they
	// need, see scenarioInfo.sizes. SET3_CMP_SIZES turns it on, because someone
	// who asks for a size wants to see it.
	AllSizes bool

	// MemorySizes are the set sizes of the memory pass, which can afford many
	// more; see memorySizes. SET3_CMP_MEM_SIZES, comma separated.
	MemorySizes []int

	// LoadCurveSizes are the sizes the load-curve pass sweeps. It is a short
	// list on purpose: the pass measures six occupancies per size, so each
	// entry costs six comparisons. Two sizes in the caches, one where the native
	// map is sparse and one where it is dense, and one beyond them.
	// SET3_CMP_CURVE_SIZES.
	LoadCurveSizes []int

	// KeyTypes selects which key types run. SET3_CMP_KEYS, comma separated,
	// from uint64, int, string, struct3x64, structmixed.
	KeyTypes []string

	// Scenarios filters the workload list by name. Empty means all.
	// SET3_CMP_SCENARIOS, comma separated.
	Scenarios []string

	// Resamples is the bootstrap resample count. SET3_CMP_RESAMPLES.
	Resamples uint64

	// Level is the coverage level of the reported interval. SET3_CMP_LEVEL.
	Level float64

	// MemRepeats is how many times the memory pass rebuilds each container
	// before taking the median of the retained heap. SET3_CMP_MEM_REPEATS.
	MemRepeats int

	// SkipMemory and SkipRuntime turn off one of the two passes, for when a
	// run only needs to refresh half the charts. SET3_CMP_SKIP_MEMORY /
	// SET3_CMP_SKIP_RUNTIME.
	SkipMemory  bool
	SkipRuntime bool

	// SkipLoadCurve turns off the load-curve pass. SET3_CMP_SKIP_CURVE.
	SkipLoadCurve bool

	// Cells restricts the runtime pass to named cells, each written
	// "scenario/keytype/size". Empty means every cell the other filters allow.
	// SET3_CMP_CELLS, comma separated.
	//
	// It exists for one job: re-measuring the handful of cells a run reported
	// as untrustworthy, without paying for the whole schedule again. Pair it
	// with Merge and a longer Budget.
	Cells []string

	// Merge folds this run's rows into the CSV files already in OutDir instead
	// of replacing them: a row with the same scenario, key type and size is
	// overwritten, everything else is kept where it was. SET3_CMP_MERGE.
	//
	// Without it a targeted re-measurement would leave an output directory
	// holding four rows.
	Merge bool

	// Tag is an optional label written into the CSV header, e.g. a Go version
	// or "pgo". SET3_CMP_TAG.
	Tag string

	// Processes is how many processes measure every cell; their results are
	// pooled. SET3_CMP_PROCESSES. It is a fixed count rather than multiproc's
	// adaptive one, because with a hundred cells the noisiest one would decide
	// the length of the whole run. At least four, which pool; six by default;
	// an odd count is rounded up so that both build orders are represented
	// equally.
	Processes int

	// Parallel is how many of those processes run at the same time.
	// SET3_CMP_PARALLEL. One, the default, measures a quiet machine; more is
	// faster and measures a loaded one, whose results must not be compared
	// with a serial run's. See multiproc.Options.Parallel.
	Parallel int
}

// LoadConfig builds a Config from the environment, falling back to the
// defaults documented on each field.
//
// short selects the reduced schedule used by `go test -short`: a tiny and a
// middling size, one key type, a two-second budget. It exists so that CI can prove the
// suite still compiles and runs end to end in well under a minute without
// pretending the numbers mean anything.
//
// Returns an error only for values that are present but unparseable; a missing
// variable is never an error. Call it once at the top of a test and pass the
// result down.
func LoadConfig(short bool) (Config, error) {
	cfg := Config{
		OutDir:         envString("SET3_CMP_OUT", "../results/setcompare"),
		Budget:         envDuration("SET3_CMP_BUDGET", 15*time.Second),
		HardCap:        envDuration("SET3_CMP_HARDCAP", 300*time.Second),
		Sizes:          []int{SizeTiny, SizeSmall, SizeFew, SizeSome, SizeL1, SizeL2, SizeMid, SizeL3, SizeRAM},
		MemorySizes:    memorySizes(),
		LoadCurveSizes: []int{SizeL2, SizeMid, SizeRAM},
		KeyTypes:       []string{keyTypeUint64, keyTypeInt, keyTypeString, keyTypeStruct},
		Resamples:      envUint("SET3_CMP_RESAMPLES", 5_000),
		Level:          envFloat("SET3_CMP_LEVEL", 0.95),
		MemRepeats:     int(envUint("SET3_CMP_MEM_REPEATS", 7)), //nolint:gosec
		Tag:            envString("SET3_CMP_TAG", ""),
		Processes:      int(envUint("SET3_CMP_PROCESSES", 6)), //nolint:gosec
		Parallel:       int(envUint("SET3_CMP_PARALLEL", 1)),  //nolint:gosec
	}
	if envBool("SET3_CMP_HUGE", false) {
		cfg.Sizes = append(cfg.Sizes, SizeHuge)
	}
	if short {
		cfg.Sizes = []int{SizeSmall, SizeL1}
		cfg.AllSizes = true
		cfg.MemorySizes = cfg.Sizes
		cfg.LoadCurveSizes = []int{SizeL2}
		cfg.KeyTypes = []string{keyTypeUint64}
		cfg.Budget = envDuration("SET3_CMP_BUDGET", 2*time.Second)
		cfg.HardCap = envDuration("SET3_CMP_HARDCAP", 10*time.Second)
		cfg.MemRepeats = 3
	}

	if raw := os.Getenv("SET3_CMP_SIZES"); raw != "" {
		sizes, err := parseInts(raw)
		if err != nil {
			return cfg, fmt.Errorf("SET3_CMP_SIZES: %w", err)
		}
		cfg.Sizes, cfg.MemorySizes, cfg.AllSizes = sizes, sizes, true
	}
	if raw := os.Getenv("SET3_CMP_MEM_SIZES"); raw != "" {
		sizes, err := parseInts(raw)
		if err != nil {
			return cfg, fmt.Errorf("SET3_CMP_MEM_SIZES: %w", err)
		}
		cfg.MemorySizes = sizes
	}
	if raw := os.Getenv("SET3_CMP_KEYS"); raw != "" {
		cfg.KeyTypes = splitList(raw)
	}
	if raw := os.Getenv("SET3_CMP_CURVE_SIZES"); raw != "" {
		sizes, err := parseInts(raw)
		if err != nil {
			return cfg, fmt.Errorf("SET3_CMP_CURVE_SIZES: %w", err)
		}
		cfg.LoadCurveSizes = sizes
	}
	if raw := os.Getenv("SET3_CMP_SCENARIOS"); raw != "" {
		cfg.Scenarios = splitList(raw)
	}
	if raw := os.Getenv("SET3_CMP_CELLS"); raw != "" {
		cfg.Cells = splitList(raw)
	}
	cfg.Merge = envBool("SET3_CMP_MERGE", false)
	cfg.SkipMemory = envBool("SET3_CMP_SKIP_MEMORY", false)
	cfg.SkipRuntime = envBool("SET3_CMP_SKIP_RUNTIME", false)
	cfg.SkipLoadCurve = envBool("SET3_CMP_SKIP_CURVE", false)

	return cfg, cfg.validate()
}

// validate rejects the settings that would produce a meaningless run rather
// than an obviously broken one, which is the harder failure to notice.
func (c Config) validate() error {
	if len(c.Sizes) == 0 {
		return fmt.Errorf("no sizes selected")
	}
	for _, n := range slices.Concat(c.Sizes, c.MemorySizes) {
		if n < 1 {
			return fmt.Errorf("size %d is not a number of elements", n)
		}
	}
	if len(c.KeyTypes) == 0 {
		return fmt.Errorf("no key types selected")
	}
	for _, k := range c.KeyTypes {
		if !knownKeyType(k) {
			return fmt.Errorf("unknown key type %q", k)
		}
	}
	if c.Level <= 0.5 || c.Level >= 1 {
		return fmt.Errorf("level %v is not in (0.5, 1)", c.Level)
	}
	if c.MemRepeats < 1 {
		return fmt.Errorf("mem repeats %d must be at least 1", c.MemRepeats)
	}
	if c.Budget <= 0 || c.HardCap < c.Budget {
		return fmt.Errorf("budget %v / hard cap %v is not a usable pair", c.Budget, c.HardCap)
	}
	if c.Processes < 4 {
		return fmt.Errorf("%d processes cannot be pooled; four is the fewest a two-way build order allows", c.Processes)
	}
	if c.Parallel < 1 {
		return fmt.Errorf("parallel %d must be at least 1", c.Parallel)
	}
	return nil
}

// wantsScenario reports whether the named workload is in this run's filter.
func (c Config) wantsScenario(name string) bool {
	if len(c.Scenarios) == 0 {
		return true
	}
	for _, s := range c.Scenarios {
		if s == name {
			return true
		}
	}
	return false
}

// String renders the configuration as the one line that goes into the run log
// and the CSV header, so a recorded result can be traced back to what produced
// it.
func (c Config) String() string {
	return fmt.Sprintf("sizes=%v memorySizes=%v curveSizes=%v keys=%v scenarios=%v budget=%v hardcap=%v resamples=%d level=%.2f memRepeats=%d processes=%d parallel=%d tag=%q",
		c.Sizes, c.MemorySizes, c.LoadCurveSizes, c.KeyTypes, c.Scenarios, c.Budget, c.HardCap, c.Resamples, c.Level, c.MemRepeats, c.Processes, c.Parallel, c.Tag)
}

func parseInts(raw string) ([]int, error) {
	parts := splitList(raw)
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := strconv.Atoi(strings.ReplaceAll(p, "_", ""))
		if err != nil {
			return nil, fmt.Errorf("%q is not an integer: %w", p, err)
		}
		out = append(out, v)
	}
	return out, nil
}

func splitList(raw string) []string {
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func envString(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func envUint(key string, def uint64) uint64 {
	v, err := strconv.ParseUint(os.Getenv(key), 10, 64)
	if err != nil {
		return def
	}
	return v
}

func envFloat(key string, def float64) float64 {
	v, err := strconv.ParseFloat(os.Getenv(key), 64)
	if err != nil {
		return def
	}
	return v
}

func envBool(key string, def bool) bool {
	v, err := strconv.ParseBool(os.Getenv(key))
	if err != nil {
		return def
	}
	return v
}

func envDuration(key string, def time.Duration) time.Duration {
	v, err := time.ParseDuration(os.Getenv(key))
	if err != nil {
		return def
	}
	return v
}

// schedules reports whether this run measures the workload for the given key type
// and size: always if AllSizes is set and the workload can run there, otherwise
// only at the sizes the workload names for itself.
func (c Config) schedules(info scenarioInfo, keyType string, size int) bool {
	if !info.appliesTo(keyType, size) || !c.wantsCell(info.name, keyType, size) {
		return false
	}
	sizes := info.sizes
	if keyType == keyTypeInt {
		// int is there to confirm that it behaves as uint64, which a few sizes do.
		sizes = isolatedSizes
	}
	return c.AllSizes || sizes == nil || slices.Contains(sizes, size)
}

// wantsCell reports whether one cell is in the Cells filter. An empty filter
// admits everything, which is the ordinary case.
func (c Config) wantsCell(scenario, keyType string, size int) bool {
	if len(c.Cells) == 0 {
		return true
	}
	want := fmt.Sprintf("%s/%s/%d", scenario, keyType, size)
	return slices.Contains(c.Cells, want)
}

// CellName spells a cell the way SET3_CMP_CELLS expects it, so that a tool
// reading a runtime.csv can hand the untrustworthy rows straight back.
func CellName(scenario, keyType string, size int) string {
	return fmt.Sprintf("%s/%s/%d", scenario, keyType, size)
}
