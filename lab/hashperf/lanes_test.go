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

package hashperf

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
	"github.com/TomTonic/rtcompare/multiproc"
)

// These comparisons hold the shipping byte hash against the serial routine it
// replaced, which lab/hashalt keeps runnable for exactly this purpose. Both
// sides have to stay measurable or the claim in the README stops being
// checkable by anyone who did not take the measurement.

// laneSeed is fixed so that a run is reproducible.
const laneSeed = uint64(0x243f6a8885a308d3)

const (
	laneKeys = 4096
	laneMask = laneKeys - 1
)

var laneSizes = []int{8, 12, 16, 20, 24, 32, 64}

// makeStrings builds count distinct strings of exactly size bytes.
func makeStrings(size, count int) []string {
	const digits = "0123456789abcdefghijklmnopqrstuvwxyz"
	out := make([]string, count)
	for i := range out {
		buf := make([]byte, size)
		v := uint64(i)*0x9e3779b97f4a7c15 + 1 //nolint:gosec
		for j := range buf {
			buf[j] = digits[v%36]
			v = v/36 + uint64(j)
		}
		out[i] = string(buf)
	}
	return out
}

// String kernels. Throughput hashes independent keys back to back; latency
// lets each hash choose the next key, so nothing can overlap.

func strThroughputLanes(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		keys := makeStrings(size, laneKeys)
		return batch("HashString", func(n uint64) (acc uint64) {
			for i := range n {
				s := keys[i&laneMask]
				acc ^= hashing.HashString(unsafe.Pointer(&s), laneSeed)
			}
			return acc
		})
	}
}

func strThroughputSerial(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		keys := makeStrings(size, laneKeys)
		return batch("SerialString", func(n uint64) (acc uint64) {
			for i := range n {
				s := keys[i&laneMask]
				acc ^= hashalt.SerialString(unsafe.Pointer(&s), laneSeed)
			}
			return acc
		})
	}
}

func strLatencyLanes(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		keys := makeStrings(size, laneKeys)
		return batch("HashString", func(n uint64) uint64 {
			h := laneSeed
			for range n {
				s := keys[h&laneMask]
				h = hashing.HashString(unsafe.Pointer(&s), laneSeed)
			}
			return h
		})
	}
}

func strLatencySerial(size int) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		keys := makeStrings(size, laneKeys)
		return batch("SerialString", func(n uint64) uint64 {
			h := laneSeed
			for range n {
				s := keys[h&laneMask]
				h = hashalt.SerialString(unsafe.Pointer(&s), laneSeed)
			}
			return h
		})
	}
}

// TestStringHashThroughput answers how much a set of string keys gains from the
// lane-parallel byte hash when it looks up many unrelated keys.
//
// It compares hashing.HashString, the byte hash Set3 ships, against
// hashalt.SerialString, the one-word-at-a-time routine it replaced, with
// rtcompare across processes through lab/measure.
//
// For each key length, both hash the same 4096 strings in the same order; a
// positive delta means the shipping routine is faster.
func TestStringHashThroughput(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range laneSizes {
		pairs = append(pairs, measure.Pair(fmt.Sprintf("len=%d HashString vs SerialString", size),
			strThroughputLanes(size), strThroughputSerial(size)))
	}
	measure.Run(t, pairs...)
}

// TestStringHashLatency answers the same question for a lookup that cannot
// start probing before its hash is done.
//
// It is the latency counterpart of TestStringHashThroughput, and the
// measurement behind the README's latency figures for string keys.
//
// Each hash selects the next string, so every hash waits for the one before; a
// positive delta means the shipping routine is faster.
func TestStringHashLatency(t *testing.T) {
	var pairs []multiproc.Pair
	for _, size := range laneSizes {
		pairs = append(pairs, measure.Pair(fmt.Sprintf("len=%d HashString vs SerialString", size),
			strLatencyLanes(size), strLatencySerial(size)))
	}
	measure.Run(t, pairs...)
}

// Fixed-block kernels: each chains the hash into its own next seed, so the
// measurement is the routine's latency. One function per routine, because a
// routine passed in as a value would be an indirect call.

func blockCandidate[K any](name string, run func(p unsafe.Pointer, n uint64) uint64) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		k := new(K)
		return batch(name, func(n uint64) uint64 { return run(unsafe.Pointer(k), n) })
	}
}

func lanes16(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashing.HashAsByteArray[[16]byte](p, acc)
	}
	return acc
}

func serial16(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashalt.SerialBlock16(p, acc)
	}
	return acc
}

func lanes24(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashing.HashAsByteArray[[24]byte](p, acc)
	}
	return acc
}

func serial24(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashalt.SerialBlock24(p, acc)
	}
	return acc
}

func lanes32(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashing.HashAsByteArray[[32]byte](p, acc)
	}
	return acc
}

func serial32(p unsafe.Pointer, n uint64) uint64 {
	acc := laneSeed
	for range n {
		acc = hashalt.SerialBlock32(p, acc)
	}
	return acc
}

// TestFixedBlockLatency answers how much faster a struct key of plain integers
// hashes since the fixed-size block routines went lane-parallel.
//
// Such a struct is hashed as one block of memory by hashing.HashAsByteArray;
// the comparison holds it against the unrolled serial helpers in lab/hashalt,
// with rtcompare across processes through lab/measure. The 24-byte case is the
// three-field uint64 struct the set suite measures as struct3x64.
//
// Each routine is chained into its own next seed; a positive delta means the
// shipping routine is faster.
func TestFixedBlockLatency(t *testing.T) {
	measure.Run(t,
		measure.Pair("16 bytes HashAsByteArray vs SerialBlock16",
			blockCandidate[[16]byte]("HashAsByteArray", lanes16), blockCandidate[[16]byte]("SerialBlock16", serial16)),
		measure.Pair("24 bytes HashAsByteArray vs SerialBlock24",
			blockCandidate[[24]byte]("HashAsByteArray", lanes24), blockCandidate[[24]byte]("SerialBlock24", serial24)),
		measure.Pair("32 bytes HashAsByteArray vs SerialBlock32",
			blockCandidate[[32]byte]("HashAsByteArray", lanes32), blockCandidate[[32]byte]("SerialBlock32", serial32)),
	)
}
