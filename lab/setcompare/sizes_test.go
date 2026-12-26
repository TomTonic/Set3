//go:build set3lab

package setcompare

import (
	"math"
	"math/bits"
	"slices"
	"testing"
)

// TestSizesCoverTheMapsGrowthCycle makes sure the published comparison does not
// favour either container by the choice of set sizes.
//
// Go's map doubles, so how full it is, and with that its memory and its speed,
// depends on where between two doublings a size falls. The suite once measured
// powers of two only, where the map is always sparse, and its memory figures
// flattered Set3.
//
// It requires that no default size is a power of two, that the first four
// runtime sizes fall into four different quarters of a doubling, that weighing
// real maps at them finds both a sparse and a dense one, and that the memory
// sizes start at the tiny sets and cover whole doublings evenly once the elements
// outweigh the fixed parts.
func TestSizesCoverTheMapsGrowthCycle(t *testing.T) {
	cfg, err := LoadConfig(false)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range slices.Concat(cfg.Sizes, cfg.MemorySizes, cfg.LoadCurveSizes) {
		if bits.OnesCount(uint(n)) == 1 { //nolint:gosec
			t.Errorf("%d is a power of two", n)
		}
	}

	if first, last := cfg.MemorySizes[0], cfg.MemorySizes[len(cfg.MemorySizes)-1]; first != SizeTiny || last < SizeRAM/2 {
		t.Errorf("the memory sizes run from %d to %d", first, last)
	}

	tiers := []int{SizeL1, SizeL2, SizeMid, SizeL3}
	quarters := map[int]int{}
	sparsest, densest := 1.0, 0.0
	for _, n := range tiers {
		_, position := math.Modf(math.Log2(float64(n)))
		quarters[int(position*4)]++
		_, load := measureNativeMapSlots(buildKeys(makeUint64Key, memberDomain, n), n)
		sparsest, densest = min(sparsest, load), max(densest, load)
		t.Logf("n=%d: %.2f of the way to the next power of two, the map is %.0f%% full", n, position, 100*load)
	}
	if len(quarters) != len(tiers) {
		t.Errorf("the sizes %v share a quarter of a doubling: %v", tiers, quarters)
	}
	if sparsest > 0.50 || densest < 0.70 {
		t.Errorf("the map's occupancy only ranges from %.2f to %.2f over %v", sparsest, densest, tiers)
	}

	large := slices.DeleteFunc(slices.Clone(cfg.MemorySizes), func(n int) bool { return n < SizeL1 })
	if n := len(large); n%memorySizesPerDoubling != 0 {
		t.Errorf("%d large memory sizes at %d per doubling: their average favours a part of a doubling", n, memorySizesPerDoubling)
	}
}

// TestEqualOccupancyIsRefusedWhereItIsImpossible makes sure a comparison
// labelled "at the same occupancy" really is one.
//
// The -eqload workloads rehash Set3 to the native map's occupancy. At sizes
// where the map is fuller than Set3 ever gets, the set would silently stay at
// its own occupancy.
//
// It builds the workload at SizeMid, where the map is about three quarters full,
// and expects an error, and at SizeL2, where it is sparse, and expects matching
// occupancies.
func TestEqualOccupancyIsRefusedWhereItIsImpossible(t *testing.T) {
	if _, err := newWorkload(scLookupHit30Eq, keyTypeUint64, SizeMid); err == nil {
		t.Error("the workload was built although the map is denser than Set3 can be")
	}
	w, err := newWorkload(scLookupHit30Eq, keyTypeUint64, SizeL2)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Release()
	if rel := math.Abs(w.Set3LoadFactor-w.MapLoadFactor) / w.MapLoadFactor; rel > 0.08 {
		t.Errorf("Set3 is %.3f full and the map %.3f", w.Set3LoadFactor, w.MapLoadFactor)
	}
}
