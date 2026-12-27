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
	"strings"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/rtcompare"
)

// stringFamily produces the i-th of many distinct strings of one kind.
type stringFamily struct {
	name string
	key  func(i int) string
}

// stringFamilies are keys as programs have them: alike, counted, with the part
// that differs anywhere.
func stringFamilies() []stringFamily {
	fams := []stringFamily{
		{"usr-hex16", func(i int) string { return fmt.Sprintf("usr-%016x", hashing.Splitmix64(uint64(i))) }}, //nolint:gosec
		{"uuid", func(i int) string {
			a, b := hashing.Splitmix64(uint64(i)), hashing.Splitmix64(uint64(i)<<32) //nolint:gosec
			return fmt.Sprintf("%08x-%04x-4%03x-%04x-%012x", a>>32, a>>16&0xffff, a&0xfff, b>>48, b&0xffffffffffff)
		}},
		{"counter", func(i int) string { return fmt.Sprint(i) }},
		{"url", func(i int) string { return fmt.Sprintf("https://example.com/items/%d/details", i) }},
		{"ipv4", func(i int) string { return fmt.Sprintf("10.%d.%d.%d", i>>16, i>>8&255, i&255) }},
		{"date", func(i int) string {
			return fmt.Sprintf("2026-%02d-%02dT%02d:%02d:%02dZ", 1+i/2419200%12, 1+i/86400%28, i/3600%24, i/60%60, i%60)
		}},
		{"zeros", func(i int) string { return strings.Repeat("\x00", i%64) + fmt.Sprint(i/64) + "x" }},
	}
	for _, n := range []int{6, 8, 12, 16, 17, 20, 24, 32, 33, 40, 48, 64, 100, 200} {
		for _, at := range []int{0, n/2 - 3, n - 6} {
			fams = append(fams, stringFamily{fmt.Sprintf("len %d digits at %d", n, at), func(i int) string {
				return strings.Repeat("a", at) + fmt.Sprintf("%06d", i) + strings.Repeat("a", n-6-at)
			}})
		}
	}
	for _, n := range []int{4, 8, 16, 20, 32, 48, 100, 200, 400} { // a binary counter, in the first and the last word
		fams = append(fams,
			stringFamily{fmt.Sprintf("len %d binary first", n), func(i int) string {
				return string([]byte{byte(i), byte(i >> 8), byte(i >> 16)}) + strings.Repeat("\x00", n-3) //nolint:gosec
			}},
			stringFamily{fmt.Sprintf("len %d binary last", n), func(i int) string {
				return strings.Repeat("\x00", n-3) + string([]byte{byte(i >> 16), byte(i >> 8), byte(i)}) //nolint:gosec
			}})
	}
	return fams
}

// TestStringCandidatesSpreadLikeRandom makes sure a faster string hash would
// not pay for its speed with longer searches: sets of strings have to spread
// keys that look alike as evenly as any others.
//
// It belongs to the choice of hash routine for strings, phase 3 of the
// new_hasher plan, and uses the same figures as TestAddressesSpreadLikeRandom.
//
// For each family of keys it lays every candidate and the shipping hash out
// over groups and H2 values for many seeds, and logs the worst figures. It fails
// if one is on average more than 5 % worse than random, except for StringFold,
// which is known to be and was rejected for it, and StringMaphash, whose long
// strings go to the AES hash of Go's maps: strings that differ in a few digits
// share group and H2 up to seven times as often as random ones under it.
func TestStringCandidatesSpreadLikeRandom(t *testing.T) {
	seeds, sizes := 200, []int{1000, 16_384, 100_000}
	if testing.Short() {
		seeds, sizes = 30, sizes[:1]
	}
	rng := rtcompare.NewDPRNG(0x57a1965)
	random := func(unsafe.Pointer, uint64) uint64 { return rng.Uint64() }
	hashes := []struct {
		name string
		hash hashing.HashFunction
	}{{"HashString", hashing.HashString}, {"StringPar", hashalt.StringPar}, {"StringFold", hashalt.StringFold}, {"StringWide", hashalt.StringWide}, {"StringMaphash", hashalt.StringMaphash}, {"random", random}}
	if simd := hashalt.SIMDString(); simd != nil {
		hashes[2].name, hashes[2].hash = "StringSIMD", simd // StringFold's result is known
	}
	for _, n := range sizes {
		for _, h := range hashes {
			var worstMean, worstSeed [3]float64
			var where [3]string
			for _, f := range stringFamilies() {
				keys, ids := make([]string, n), make([]uint64, n)
				for i := range keys {
					keys[i], ids[i] = f.key(i), uint64(i) //nolint:gosec
				}
				var sum [3]float64
				for range seeds {
					seed := rng.Uint64() | 1
					g, l, b := tableStats(ids, func(i uint64) uint64 { return h.hash(unsafe.Pointer(&keys[i]), seed) })
					for i, v := range []float64{g, l, b} {
						sum[i] += v / float64(seeds)
						worstSeed[i] = max(worstSeed[i], v)
					}
				}
				for i, v := range sum {
					if v > worstMean[i] {
						worstMean[i], where[i] = v, f.name
					}
					if v > 1.05 && !testing.Short() && h.name != "random" && h.name != "StringFold" && h.name != "StringMaphash" {
						t.Errorf("%d %s, %s: figure %d is %.3f times that of a random hash", n, h.name, f.name, i, v)
					}
				}
			}
			t.Logf("%6d %-10s worst family: groups %.3f (%s)  H2 %.3f (%s)  both %.3f (%s)   worst seed: %.2f %.2f %.2f",
				n, h.name, worstMean[0], where[0], worstMean[1], where[1], worstMean[2], where[2], worstSeed[0], worstSeed[1], worstSeed[2])
		}
	}
}
