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
	"runtime"

	set3 "github.com/TomTonic/Set3"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
)

// The load curve is the measurement this whole comparison was missing.
//
// Every other scenario compares two containers at whatever occupancy each one
// happens to choose, which conflates two different things: how the table is
// laid out, and where on the space/time curve it is being operated. Set3 fills
// to about 60%, Go's map to between 44% and 87% depending on the size, and a lower occupancy buys shorter
// probe sequences at the cost of memory. A single number comparing them is the
// sum of a layout difference and a tuning difference, and it cannot be read as
// either.
//
// Set3 has RehashToCapacity, so its operating point is a parameter rather than
// a property. The native map has no such knob: it is one point. This pass
// therefore measures Set3 at a range of occupancies and the map once, and
// reports each as a (bytes per element, nanoseconds per lookup) pair. The
// result is a curve and a point, and the question "which is better" turns into
// the question it should always have been: better at what price.
//
// The occupancies are chosen to span from Set3's own default down to the point
// where it occupies as many bytes as the native map does, so the curve covers
// the whole range a caller could reasonably ask for.

// set3MaxReachableLoad is the highest occupancy a Set3 will hold.
//
// Above it the insert path grows the table on its own, so a higher target
// cannot be measured — only asked for and then silently missed, which is what
// used to happen: with the default at 4.8 elements per group, a request for
// 0.80 produced 0.51 because the fill overran the element limit and the table
// grew underneath the measurement.
const set3MaxReachableLoad = set3MaxAvgGroupLoad / set3groupSizeInLab

// set3groupSizeInLab is Set3's group size, eight slots. Also unexported over
// there; unlike the load factor this one has never moved, and the same test
// that checks the load constant would notice if it did.
const set3groupSizeInLab = 8.0

// loadCurveTargets are the occupancies Set3 is measured at.
//
// The top of the curve is Set3 as shipped: EmptyWithCapacity(n) filled with n
// elements sits at set3MaxReachableLoad, and nothing above that exists to
// measure. The bottom is chosen so that the last point costs roughly what the
// native map costs per element, which makes it a like-for-like memory
// comparison; the map's own occupancy lies inside the range just
// after it has grown and above it later.
//
// They are written as fractions of the reachable maximum rather than as
// absolute numbers, so that retuning the default moves the whole curve with it
// instead of pushing its top end off the end of what the library permits.
var loadCurveTargets = curveTargets()

func curveTargets() []float64 {
	fractions := []float64{1.00, 0.85, 0.70, 0.58, 0.48, 0.40}
	out := make([]float64, len(fractions))
	for i, f := range fractions {
		out[i] = set3MaxReachableLoad * f
	}
	return out
}

// LoadCurvePoint is one measured operating point.
//
// The native map contributes exactly one of these per cell, with TargetLoad
// zero and DeltaPct zero, because it is the reference the Set3 points are
// compared against rather than a point on any curve.
type LoadCurvePoint struct {
	KeyType string
	Size    int

	// Impl is "Set3" or "map".
	Impl string

	// TargetLoad is the occupancy that was asked for; Load is what the
	// container actually ended up at, which differs because Set3 rounds its
	// group count up to a prime.
	TargetLoad float64
	Load       float64

	// BytesPerElement is retained heap, measured the same way the memory pass
	// measures it.
	BytesPerElement float64

	// NsPerLookup is the median cost of one membership query at this point.
	NsPerLookup float64

	// DeltaPct and its interval compare this Set3 point against the native map,
	// positive meaning Set3 is faster. Zero for the map's own row.
	DeltaPct      float64
	CILowPct      float64
	CIHighPct     float64
	NoiseFloorPct float64
	Resolved      bool

	Note string
}

// loadCurveName identifies one Set3 point's comparison across processes.
func loadCurveName(keyType string, size int, target float64) string {
	return fmt.Sprintf("loadcurve/%s/%d/%.4f", keyType, size, target)
}

// loadCurveCell is one (key type, size) of the load-curve pass.
type loadCurveCell struct {
	keyType string
	size    int
}

// loadCurveCells lists the pass's cells. It leaves out int, whose curve is that
// of uint64: same size, same hash, same map code.
func loadCurveCells(cfg Config) []loadCurveCell {
	var cells []loadCurveCell
	for _, keyType := range cfg.KeyTypes {
		if keyType == keyTypeInt {
			continue
		}
		for _, size := range cfg.LoadCurveSizes {
			cells = append(cells, loadCurveCell{keyType, size})
		}
	}
	return cells
}

// LoadCurveSuite is what one process of the load-curve pass does: for every
// cell, compare Set3 at each occupancy in loadCurveTargets against the native
// map, and record each report under the point's name. It shuffles the cells
// and keeps the build order RuntimeSuite set, for the same reasons.
func LoadCurveSuite(cfg Config) func(*multiproc.Process) error {
	return func(p *multiproc.Process) error {
		mapBuiltFirst = p.Index%2 == 1
		cells := loadCurveCells(cfg)
		p.Rand().Shuffle(len(cells), func(i, j int) { cells[i], cells[j] = cells[j], cells[i] })
		for _, c := range cells {
			var err error
			switch c.keyType {
			case keyTypeUint64:
				err = measureLoadCurve(cfg, p, c, makeUint64Key)
			case keyTypeString:
				err = measureLoadCurve(cfg, p, c, makeStringKey)
			case keyTypeStruct:
				err = measureLoadCurve(cfg, p, c, makeTenantKey)
			case keyTypeMixed:
				err = measureLoadCurve(cfg, p, c, makeEventKey)
			}
			if err != nil {
				fmt.Fprintf(os.Stderr, "process %d: load curve %s n=%d: %v\n", p.Index, c.keyType, c.size, err)
			}
		}
		return nil
	}
}

// measureLoadCurve measures one cell's points. Both containers are built anew
// for every point, in the process's build order, so that the map is not always
// the older allocation.
func measureLoadCurve[T comparable](cfg Config, p *multiproc.Process, c loadCurveCell, mk keyMaker[T]) error {
	members := buildKeys(mk, memberDomain, c.size)
	queries := mixedQueries(members, buildKeys(mk, missDomain, c.size), 0.30, queryStreamLen(c.size))
	for _, target := range loadCurveTargets {
		capacity := set3CapacityForSlots(float64(c.size) / target)
		var s *set3.Set3[T]
		var m map[T]struct{}
		inBuildOrder(func() {
			s = set3.EmptyWithCapacity[T](capacity)
			for _, k := range members {
				s.Add(k)
			}
		}, func() {
			m = make(map[T]struct{}, c.size)
			for _, k := range members {
				m[k] = struct{}{}
			}
		})
		report, err := compareLookups(cfg, c.keyType, s, m, queries)
		s, m = nil, nil
		runtime.GC()
		if err != nil {
			return err
		}
		p.Record(loadCurveName(c.keyType, c.size, target), report)
	}
	return nil
}

// compareLookups compares membership queries against s and against m.
func compareLookups[T comparable](cfg Config, keyType string, s *set3.Set3[T], m map[T]struct{}, queries []T) (rtcompare.Report, error) {
	mask := uint64(len(queries) - 1)
	var posSet, posMap uint64
	set3Candidate := rtcompare.Candidate{
		Name: "Set3[" + keyType + "]",
		Batch: func(n uint64) {
			pos, acc := posSet, uint64(0)
			for range n {
				if s.Contains(queries[pos&mask]) {
					acc++
				}
				pos++
			}
			posSet = pos
			sink += acc
		},
	}
	mapCandidate := rtcompare.Candidate{
		Name: "map[" + keyType + "]struct{}",
		Batch: func(n uint64) {
			pos, acc := posMap, uint64(0)
			for range n {
				if _, ok := m[queries[pos&mask]]; ok {
					acc++
				}
				pos++
			}
			posMap = pos
			sink += acc
		},
	}

	// The same options every steady-state workload gets: a three-millisecond
	// batch and no forced collections. See collectOptionsFor.
	opt := rtcompare.CollectOptions{
		Order:                rtcompare.OrderABBA,
		MaxQuantizationError: quantizationTargetFor(targetBatchDuration),
	}
	step, _, _ := planBudget(float64(targetBatchDuration.Nanoseconds()), cfg.Budget, cfg.Resamples)
	opt.Repeats = step.repeats
	report, err := rtcompare.Compare(set3Candidate, mapCandidate, rtcompare.CompareOptions{
		Collect:        opt,
		ValidationRuns: step.validationRuns,
		Level:          cfg.Level,
		Resamples:      cfg.Resamples,
	})
	if err != nil {
		return report, fmt.Errorf("rtcompare: %w", err)
	}
	return report, nil
}

// DescribeLoadCurve returns every point of the pass with its memory figures and
// without timings: per cell the native map's reference point first, then Set3
// at each target. Retained memory is not a noisy quantity, so it is measured
// once, in the parent, after the processes are done. PoolLoadCurve adds the
// timings.
func DescribeLoadCurve(cfg Config) []LoadCurvePoint {
	var out []LoadCurvePoint
	for _, c := range loadCurveCells(cfg) {
		switch c.keyType {
		case keyTypeUint64:
			out = append(out, describeLoadCurve(c, makeUint64Key)...)
		case keyTypeString:
			out = append(out, describeLoadCurve(c, makeStringKey)...)
		case keyTypeStruct:
			out = append(out, describeLoadCurve(c, makeTenantKey)...)
		case keyTypeMixed:
			out = append(out, describeLoadCurve(c, makeEventKey)...)
		}
	}
	return out
}

func describeLoadCurve[T comparable](c loadCurveCell, mk keyMaker[T]) []LoadCurvePoint {
	members := buildKeys(mk, memberDomain, c.size)
	mapBytes, _, _ := measureOnce(func() any {
		m := make(map[T]struct{}, c.size)
		for _, k := range members {
			m[k] = struct{}{}
		}
		return m
	}, members)
	// The reference goes first so the CSV reads as "here is the point, here is
	// the curve against it".
	out := []LoadCurvePoint{{
		KeyType:         c.keyType,
		Size:            c.size,
		Impl:            "map",
		Load:            loadFactor(mapBytes, bytesPerSlotNativeMap[T](), c.size),
		BytesPerElement: mapBytes / float64(c.size),
	}}
	for _, target := range loadCurveTargets {
		capacity := set3CapacityForSlots(float64(c.size) / target)
		set3Bytes, _, _ := measureOnce(func() any {
			fresh := set3.EmptyWithCapacity[T](capacity)
			for _, k := range members {
				fresh.Add(k)
			}
			return fresh
		}, members)
		out = append(out, LoadCurvePoint{
			KeyType:         c.keyType,
			Size:            c.size,
			Impl:            "Set3",
			TargetLoad:      target,
			Load:            loadFactor(set3Bytes, bytesPerSlotSet3[T](), c.size),
			BytesPerElement: set3Bytes / float64(c.size),
		})
	}
	return out
}

// PoolLoadCurve fills the timing columns of the points from the pooled results
// and logs one line per point.
//
// A Set3 point carries the median over processes of its own per-process cost
// and the pooled comparison against the map. The map's reference point carries
// the median of every cost measured for it, across all targets and processes:
// those runs alternated with the Set3 ones on the same machine state, which is
// what makes the two columns of a row comparable.
func PoolLoadCurve(points []LoadCurvePoint, res multiproc.Results, logf func(format string, args ...any)) {
	byName := make(map[string]multiproc.Comparison, len(res.Comparisons))
	for _, c := range res.Comparisons {
		byName[c.Name] = c
	}
	type cellKey struct {
		keyType string
		size    int
	}
	mapCosts := map[cellKey][]float64{}
	for i := range points {
		p := &points[i]
		if p.Impl != "Set3" {
			continue
		}
		c, ok := byName[loadCurveName(p.KeyType, p.Size, p.TargetLoad)]
		if !ok || c.Pooled.Processes == 0 {
			p.Note = joinNotes(p.Note, "fewer than three processes measured this point")
			continue
		}
		var a []float64
		var warnings []string
		for _, r := range c.Reports {
			a = append(a, r.NsPerOpA)
			warnings = append(warnings, r.Warnings...)
			k := cellKey{p.KeyType, p.Size}
			mapCosts[k] = append(mapCosts[k], r.NsPerOpB)
		}
		p.NsPerLookup = rtcompare.Median(a)
		p.DeltaPct, p.CILowPct, p.CIHighPct = c.Pooled.Delta*100, c.Pooled.Low*100, c.Pooled.High*100
		p.NoiseFloorPct = c.Pooled.NoiseFloor * 100
		p.Resolved = c.Pooled.Resolved
		p.Note = joinNotes(p.Note, joinWarnings(append(c.Pooled.Warnings, distinct(warnings)...)))
	}
	for i := range points {
		p := &points[i]
		if p.Impl == "map" {
			costs := mapCosts[cellKey{p.KeyType, p.Size}]
			p.NsPerLookup = median(costs)
			logf("%-11s n=%-9d load %.2f              %7.2f B/elem  %6.2f ns/lookup  (the reference, median of %d interleaved runs)",
				"map", p.Size, p.Load, p.BytesPerElement, p.NsPerLookup, len(costs))
			continue
		}
		logf("%-11s n=%-9d load %.2f (asked %.2f)  %7.2f B/elem  %6.2f ns/lookup  vs map %+6.1f%% [%+.1f,%+.1f] floor %.2f%% %v%s",
			p.KeyType, p.Size, p.Load, p.TargetLoad, p.BytesPerElement, p.NsPerLookup,
			p.DeltaPct, p.CILowPct, p.CIHighPct, p.NoiseFloorPct, p.Resolved, noteSuffix(p.Note))
	}
}

// joinWarnings renders rtcompare's warnings as one field.
func joinWarnings(warnings []string) string {
	out := ""
	for _, w := range warnings {
		out = joinNotes(out, w)
	}
	return out
}

// SummarizeLoadCurve renders the headline the curve exists to produce: where on
// it Set3 overtakes the native map, and what that point costs in memory.
func SummarizeLoadCurve(points []LoadCurvePoint) string {
	type cell struct {
		keyType string
		size    int
	}
	mapPoint := map[cell]LoadCurvePoint{}
	for _, p := range points {
		if p.Impl == "map" {
			mapPoint[cell{p.KeyType, p.Size}] = p
		}
	}

	out := "Set3's space/time curve against the native map's single point:\n"
	for c, m := range mapPoint {
		best := LoadCurvePoint{DeltaPct: math.Inf(-1)}
		var crossover *LoadCurvePoint
		for i, p := range points {
			if p.Impl != "Set3" || p.KeyType != c.keyType || p.Size != c.size {
				continue
			}
			if p.DeltaPct > best.DeltaPct {
				best = p
			}
			// The cheapest point (highest load) that is still faster.
			if p.Resolved && p.DeltaPct > 0 && (crossover == nil || p.BytesPerElement < crossover.BytesPerElement) {
				crossover = &points[i]
			}
		}
		out += fmt.Sprintf("  %s n=%d: map is %.1f B/elem at %.2f ns.\n",
			c.keyType, c.size, m.BytesPerElement, m.NsPerLookup)
		if crossover != nil {
			out += fmt.Sprintf("      Set3 first wins at %.2f load, %.1f B/elem (%.0f%% of the map's) and %+.1f%%.\n",
				crossover.Load, crossover.BytesPerElement, crossover.BytesPerElement/m.BytesPerElement*100, crossover.DeltaPct)
		} else {
			out += "      Set3 did not resolve a win at any occupancy measured.\n"
		}
		if best.Impl != "" {
			out += fmt.Sprintf("      best is %.2f load, %.1f B/elem, %+.1f%%.\n",
				best.Load, best.BytesPerElement, best.DeltaPct)
		}
	}
	return out
}

// loadCurveHeader names the columns of loadcurve.csv.
var loadCurveHeader = []string{
	"keytype", "size", "impl", "target_load", "load", "bytes_per_element", "ns_per_lookup",
	"delta_pct", "ci_low_pct", "ci_high_pct", "noise_floor_pct", "resolved", "note",
}

// loadCurveRecords renders the points for the CSV writer.
func loadCurveRecords(points []LoadCurvePoint) [][]string {
	out := make([][]string, 0, len(points))
	for _, p := range points {
		out = append(out, []string{
			p.KeyType, itoa(p.Size), p.Impl, f(p.TargetLoad, 4), f(p.Load, 4),
			f(p.BytesPerElement, 3), f(p.NsPerLookup, 4),
			f(p.DeltaPct, 3), f(p.CILowPct, 3), f(p.CIHighPct, 3), f(p.NoiseFloorPct, 4),
			b(p.Resolved), clean(p.Note),
		})
	}
	return out
}
