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

package hashalt

import (
	"math/rand/v2"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
)

// TestStringFlatIsStringChained makes sure the first string candidate is what
// it claims to be, the former hash of the library in another shape, so that a
// difference in speed is one of shape only. It also makes sure that StringPar,
// the candidate the library adopted, still is the hash the library ships, so
// that what was measured and examined here holds for it.
//
// It belongs to the candidates for a faster string hash.
//
// It compares both pairs over random strings of every length up to 200 bytes.
func TestStringFlatIsStringChained(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // reproducible test data
	for n := range 201 {
		for range 50 {
			b := make([]byte, n)
			for i := range b {
				b[i] = byte(rng.Uint32()) //nolint:gosec
			}
			s, seed := string(b), rng.Uint64()
			if got, want := StringFlat(unsafe.Pointer(&s), seed), StringChained(unsafe.Pointer(&s), seed); got != want {
				t.Fatalf("length %d: StringFlat gives %#x, StringChained %#x", n, got, want)
			}
			if got, want := StringPar(unsafe.Pointer(&s), seed), hashing.HashString(unsafe.Pointer(&s), seed); got != want {
				t.Fatalf("length %d: StringPar gives %#x, HashString %#x", n, got, want)
			}
		}
	}
}

// TestStringCandidatesReadExactlyTheString makes sure no candidate overlooks a
// byte of a key or reads past it: a set would mix up strings in the first case
// and crash or lose them in the second.
//
// It belongs to the candidates for a faster string hash, which read strings in
// overlapping words.
//
// For every length up to 400 it changes each byte in turn and requires another
// hash, and changes the bytes around the string and requires the same one.
func TestStringCandidatesReadExactlyTheString(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4)) //nolint:gosec // reproducible test data
	candidates := map[string]hashing.HashFunction{
		"flat": StringFlat, "par": StringPar, "fold": StringFold, "maphash": StringMaphash, "wide": StringWide,
	}
	if simd := SIMDString(); simd != nil {
		candidates["simd"] = simd
	}
	for name, hash := range candidates {
		for n := range 401 {
			buf := make([]byte, n+32)
			for i := range buf {
				buf[i] = byte(rng.Uint32()) //nolint:gosec
			}
			seed := rng.Uint64()
			h := func() uint64 { s := string(buf[16 : 16+n]); return hash(unsafe.Pointer(&s), seed) }
			inPlace := func() uint64 {
				s := unsafe.String((*byte)(unsafe.Pointer(&buf[16])), n)
				return hash(unsafe.Pointer(&s), seed)
			}
			want := h()
			for i := range buf {
				buf[i] ^= 0x41
				if inside, got := i >= 16 && i < 16+n, inPlace(); (got != want) != inside {
					t.Fatalf("%s, length %d: byte %d, inside %v, changes the hash: %v", name, n, i-16, inside, got != want)
				}
				buf[i] ^= 0x41
			}
		}
	}
}

// TestLongStringCandidatesAreParWhenShort makes sure the candidates for long
// strings differ from the library's hash for long strings only, so that a
// difference in speed for short ones is the price of the long path being there.
//
// It belongs to the candidates for a faster hash of long strings.
//
// It compares them over random strings of every length up to 48 bytes.
func TestLongStringCandidatesAreParWhenShort(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6)) //nolint:gosec // reproducible test data
	for n := range 49 {
		s, seed := randomString(rng, n), rng.Uint64()
		want := hashing.HashString(unsafe.Pointer(&s), seed)
		if m, w := StringMaphash(unsafe.Pointer(&s), seed), StringWide(unsafe.Pointer(&s), seed); m != want || w != want {
			t.Fatalf("length %d: StringMaphash %#x, StringWide %#x, HashString %#x", n, m, w, want)
		}
	}
}

// TestStringWideLanesDoNotCancel makes sure nobody can choose long strings that
// collide in every set whatever its seed, as hashing.TestLanesDoNotCancel does
// for the library's hash.
//
// It belongs to StringWide, whose seven lanes are XORed.
//
// For every two sixteen-byte blocks of a string and every two public constants
// it builds strings whose blocks are equal up to the XOR of the constants, in
// this and in exchanged word order, and requires different hashes.
func TestStringWideLanesDoNotCancel(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8)) //nolint:gosec // reproducible test data
	constants := []uint64{0, hashing.P0, hashing.P1, hashing.P2, hashing.P3, hashing.M5, wideC3, wideC4, wideC5, wideC6}
	put := func(b []byte, off int, v uint64) { *(*uint64)(unsafe.Pointer(&b[off])) = v }
	for _, n := range []int{64, 80, 96, 112, 128, 224, 240} {
		for i := 0; i < n; i += 16 {
			for j := 0; j < n; j += 16 {
				for c := range len(constants) * len(constants) * 2 {
					diff := constants[c/2%len(constants)] ^ constants[c/2/len(constants)]
					seed, seen := rng.Uint64(), map[uint64]bool{}
					for range 8 {
						b, x, y := make([]byte, n), rng.Uint64(), rng.Uint64()
						put(b, i, x)
						put(b, i+8, y)
						if c%2 == 1 {
							x, y = y, x
						}
						put(b, j, x^diff)
						put(b, j+8, y)
						s := string(b)
						seen[StringWide(unsafe.Pointer(&s), seed)] = true
					}
					if len(seen) != 8 {
						t.Fatalf("n=%d, blocks at %d and %d, difference %#x: 8 strings have %d hashes", n, i, j, diff, len(seen))
					}
				}
			}
		}
	}
}

// TestChainedBlocksAreStringChained makes sure the former hashes of blocks and
// structs that the struct measurement uses as its baseline are the ones the
// library had.
//
// It belongs to the measurement of what the parallel hash brings to structs.
//
// It compares each with StringChained over the same bytes.
func TestChainedBlocksAreStringChained(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10)) //nolint:gosec // reproducible test data
	for _, c := range []struct {
		n    int
		hash hashing.HashFunction
	}{{24, Chained24}, {40, ChainedAsByteArray[[5]uint64]}, {48, ChainedWords6([6]uintptr{0, 8, 16, 24, 32, 40}, 0)}} {
		for range 100 {
			s, seed := randomString(rng, c.n), rng.Uint64()
			if got, want := c.hash(unsafe.Pointer(unsafe.StringData(s)), seed), StringChained(unsafe.Pointer(&s), seed); got != want {
				t.Fatalf("%d bytes: %#x, StringChained gives %#x", c.n, got, want)
			}
		}
	}
}

func randomString(rng *rand.Rand, n int) string {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(rng.Uint32()) //nolint:gosec
	}
	return string(b)
}
