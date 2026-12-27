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

package direct32

import (
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/rtcompare"
)

// TestDirect32HashIsTheProductionHash makes sure the inlining experiment
// compares like with like: a uint32 set built from this package must spread
// its elements exactly as the library does, or a speed difference could come
// from a different hash rather than from how the hash is called.
//
// labHash writes hashing.HashI32WHdet out down to the multiplications so that
// the compiler inlines it; this test holds the two bit-for-bit equal over
// random values and seeds, including the extremes.
func TestDirect32HashIsTheProductionHash(t *testing.T) {
	rng := rtcompare.NewDPRNG(0xd1ec7_32)
	values := []uint32{0, 1, ^uint32(0), 1 << 31}
	for range 10_000 {
		values = append(values, uint32(rng.Uint64()>>32)) //nolint:gosec
	}
	for _, seed := range []uint64{0, 1, ^uint64(0), rng.Uint64(), rng.Uint64()} {
		for _, v := range values {
			want := hashing.HashI32WHdet(unsafe.Pointer(&v), seed) //nolint:gosec
			if got := labHash(seed, nil, v); got != want {
				t.Fatalf("labHash(%#x) under seed %#x = %#x, HashI32WHdet gives %#x", v, seed, got, want)
			}
		}
	}
}
