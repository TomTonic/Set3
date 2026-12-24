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

package setbench

import (
	"math/rand"
	"strconv"
	"testing"

	set3 "github.com/TomTonic/Set3"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"

	"github.com/stretchr/testify/require"
)

// hitPair compares Set3.Contains with a map lookup over the same keys, all of
// them present, in insertion order: the comparison the Go benchmarks here used
// to make with one key type at a time, now made with rtcompare across
// processes. Each side builds its own container from its own copy of keys.
func hitPair[K comparable](name string, keys func() []K) multiproc.Pair {
	return measure.Pair(name+" Set3 vs map",
		func() rtcompare.Candidate {
			k := keys()
			s := set3.EmptyWithCapacity[K](uint32(len(k))) //nolint:gosec
			for _, key := range k {
				s.Add(key)
			}
			mask := uint64(len(k) - 1)
			return rtcompare.Candidate{Name: "Set3", Batch: func(n uint64) {
				var hits uint64
				for i := range n {
					if s.Contains(k[i&mask]) {
						hits++
					}
				}
				rtcompareSetSink += hits
			}}
		},
		func() rtcompare.Candidate {
			k := keys()
			m := make(map[K]struct{}, len(k))
			for _, key := range k {
				m[key] = struct{}{}
			}
			mask := uint64(len(k) - 1)
			return rtcompare.Candidate{Name: "map", Batch: func(n uint64) {
				var hits uint64
				for i := range n {
					if _, ok := m[k[i&mask]]; ok {
						hits++
					}
				}
				rtcompareSetSink += hits
			}}
		})
}

// TestRtcompare_LookupHitsBySize answers how a Set3 lookup that finds its key
// compares with a map lookup as the set grows from sixteen elements to half a
// million, for eight-byte strings and int64 keys.
//
// It is the setbench size sweep, formerly BenchmarkStringSets and
// BenchmarkInt64Sets, measured with rtcompare across processes through
// lab/measure. Sizes are powers of two, so that the key index is a mask.
//
// Every query hits; a positive delta means Set3 is faster.
func TestRtcompare_LookupHitsBySize(t *testing.T) {
	var pairs []multiproc.Pair
	for _, n := range []int{16, 128, 1024, 8192, 131072} {
		pairs = append(pairs, hitPair("string8 n="+strconv.Itoa(n), func() []string { return genStringData(8, n) }))
	}
	for _, n := range []int{16, 128, 1024, 8192, 131072, 524288} {
		pairs = append(pairs, hitPair("int64 n="+strconv.Itoa(n), func() []int64 { return generateInt64Data(n) }))
	}
	measure.Run(t, pairs...)
}

func TestMemoryFootprintSet(t *testing.T) {
	t.Skip("unskip for memory footprint stats - runs 1-2 minutes")
	var samples []float64
	for n := 10; n <= 350_000; n += 20 {
		b1 := testing.Benchmark(func(b *testing.B) {
			// max load factor 6.66666/8
			m := set3.EmptyWithCapacity[int](uint32(n))
			require.NotNil(b, m)
		})
		b2 := testing.Benchmark(func(b *testing.B) {
			// max load factor 6.5/8
			m := make(map[int]struct{}, n)
			require.NotNil(b, m)
		})
		x := float64(b1.MemBytes) / float64(b2.MemBytes)
		samples = append(samples, x)
	}
	t.Logf("mean size ratio: %.3f", mean(samples))
}

// genStringData builds count random strings of the given size from a
// deterministic source, so a benchmark run is reproducible.
func genStringData(size, count int) (keys []string) {
	src := rand.New(rand.NewSource(int64(size * count)))
	letters := []rune("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
	r := make([]rune, size*count)
	for i := range r {
		r[i] = letters[src.Intn(len(letters))]
	}
	keys = make([]string, count)
	for i := range keys {
		keys[i] = string(r[:size])
		r = r[size:]
	}
	return
}

// generateInt64Data builds n distinct, increasing int64 keys from a
// deterministic source, so that both candidates of a comparison get the same.
func generateInt64Data(n int) (data []int64) {
	src := rand.New(rand.NewSource(int64(n)))
	data = make([]int64, n)
	var x int64
	for i := range data {
		x += src.Int63n(128) + 1
		data[i] = x
	}
	return
}

func mean(samples []float64) (m float64) {
	for _, s := range samples {
		m += s
	}
	return m / float64(len(samples))
}
