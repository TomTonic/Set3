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

package hashquality

import (
	"fmt"
	"math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/internal/prime"
	"github.com/TomTonic/rtcompare"
)

// addressPattern produces n distinct addresses as a set of pointers would hold
// them.
type addressPattern struct {
	name string
	gen  func(n int) []uint64
}

// strided imitates objects of one size, one behind the other, from where Go's
// heap starts.
func strided(size uint64) addressPattern {
	return addressPattern{fmt.Sprintf("stride %d", size), func(n int) []uint64 {
		a := make([]uint64, n)
		for i := range a {
			a[i] = 0xc000000000 + uint64(i)*size //nolint:gosec
		}
		return a
	}}
}

// heapPointers takes the addresses of n objects the allocator really placed,
// with garbage between them so that they are not simply consecutive.
func heapPointers[T any](name string) addressPattern {
	return addressPattern{"heap " + name, func(n int) []uint64 {
		a, keep, waste := make([]uint64, n), make([]*T, n), make([][]byte, 64)
		for i := range a {
			keep[i] = new(T)
			waste[i%64] = make([]byte, 1+i%200)
			a[i] = uint64(uintptr(unsafe.Pointer(keep[i]))) //nolint:gosec
		}
		runtime.KeepAlive(keep)
		runtime.KeepAlive(waste)
		return a
	}}
}

// tableStats hashes the addresses as a set at its usual load would and returns
// three figures, each 1 on average for a perfectly random hash and larger for a
// worse one: chi-squared per degree of freedom over the groups and over the H2
// values, and the pairs agreeing in both, which are the false matches a lookup
// has to compare, relative to their expected number.
func tableStats(addrs []uint64, hash func(uint64) uint64) (groups, h2, pairs float64) {
	n := float64(len(addrs))
	g := prime.Next(uint64(math.Ceil(n / 4.8)))
	perGroup, perH2, perBoth := make([]float64, g), make([]float64, 128), make([]float64, g*128)
	for _, a := range addrs {
		h := hash(a)
		gi := getGroupIndex(h, g)
		perGroup[gi]++
		perH2[h&127]++
		perBoth[gi*128+h&127]++
	}
	chi := func(buckets []float64) float64 {
		want, sum := n/float64(len(buckets)), 0.0
		for _, c := range buckets {
			sum += (c - want) * (c - want) / want
		}
		return sum / float64(len(buckets)-1)
	}
	for _, c := range perBoth {
		pairs += c * (c - 1) / 2
	}
	return chi(perGroup), chi(perH2), pairs / (n * (n - 1) / 2 / float64(len(perBoth)))
}

// TestAddressesSpreadLikeRandom makes sure sets of pointers stay as fast as
// other sets although pointers are anything but random: they are multiples of
// eight or more, and close to each other.
//
// It belongs to the choice of hash routine for pointer types. WH64Det is the
// hash Set3 can inline; Splitmix64 is what pointers used before.
//
// For addresses of real and of evenly spaced objects it lays each hash out over
// groups and H2 values as a set would, for many seeds, and compares with a
// random source. It fails if WH64Det is on average more than 5 % worse than
// random in any figure, in any pattern and size.
func TestAddressesSpreadLikeRandom(t *testing.T) {
	seeds, sizes := 300, []int{1000, 16_384, 100_000}
	if testing.Short() {
		seeds, sizes = 30, sizes[:1]
	}
	patterns := []addressPattern{heapPointers[[8]byte]("8"), heapPointers[[24]byte]("24"),
		heapPointers[[48]byte]("48"), heapPointers[[100]byte]("100"), heapPointers[[1000]byte]("1000")}
	for _, size := range []uint64{8, 16, 24, 32, 48, 64, 96, 128, 256, 1024, 4096, 8192, 65536, 1 << 20} {
		patterns = append(patterns, strided(size))
	}
	rng := rtcompare.NewDPRNG(0xadd2e55)
	var seed uint64
	hashes := []struct {
		name string
		hash func(uint64) uint64
	}{
		{"WH64Det", func(a uint64) uint64 { return hashing.WH64Det(a, seed) }},
		{"Splitmix64", func(a uint64) uint64 { return hashing.Splitmix64(a ^ seed) }},
		{"random", func(uint64) uint64 { return rng.Uint64() }},
	}
	for _, n := range sizes {
		for _, p := range patterns {
			addrs := p.gen(n)
			for _, h := range hashes {
				var sum, worst [3]float64
				for range seeds {
					seed = rng.Uint64() | 1
					g, l, b := tableStats(addrs, h.hash)
					for i, v := range []float64{g, l, b} {
						sum[i] += v / float64(seeds)
						worst[i] = max(worst[i], v)
					}
				}
				t.Logf("%6d %-12s %-10s mean: groups %.3f  H2 %.3f  both %.3f   worst: %.2f %.2f %.2f",
					n, p.name, h.name, sum[0], sum[1], sum[2], worst[0], worst[1], worst[2])
				if h.name == "WH64Det" && !testing.Short() && max(sum[0], sum[1], sum[2]) > 1.05 {
					t.Errorf("%s at %d: WH64Det is more than 5 %% worse than random", p.name, n)
				}
			}
		}
	}
}
