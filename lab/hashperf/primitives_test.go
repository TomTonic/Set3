//go:build set3lab

package hashperf

import (
	"testing"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/lab/hashalt"
	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
)

// The primitive-hash comparisons, in the two shapes a set's hash runs in.
//
// Throughput: independent hashes back to back, as a stream of unrelated lookups
// produces them. The processor overlaps one hash with the next, so this is how
// much work a routine is. Latency: each hash's result is the next one's input,
// so nothing overlaps. That bounds a lookup whose probe cannot start before its
// hash is done.
//
// Every kernel calls its hash function directly. Passing the function in as a
// value would compile to an indirect call, which no hash inlines through, and
// inlining is exactly what the hashes are being compared for.
//
// The keys are drawn once per process, outside the measured loop, from a fixed
// seed: the loop is the hash and nothing else, and both candidates hash the same
// keys in the same order. 4096 of them fit in L1.

const (
	primSeed    = uint64(0x1234_5678_9abc_def0)
	primKeys    = 4096
	primKeyMask = primKeys - 1
)

var primSink uint64

func keys64() []uint64 {
	rng := rtcompare.NewDPRNG(0x5eed_0064)
	k := make([]uint64, primKeys)
	for i := range k {
		k[i] = rng.Uint64()
	}
	return k
}

func keys32() []uint32 {
	rng := rtcompare.NewDPRNG(0x5eed_0032)
	k := make([]uint32, primKeys)
	for i := range k {
		k[i] = uint32(rng.Uint64())
	}
	return k
}

// splitmix32 is how the uint32 splitmix route has always been measured here:
// the value broadcast to both halves before mixing.
func splitmix32(u uint32, seed uint64) uint64 {
	return hashing.Splitmix64(0x0000000100000001*uint64(u) ^ seed)
}

func batch(name string, run func(n uint64) uint64) rtcompare.Candidate {
	return rtcompare.Candidate{Name: name, Batch: func(n uint64) { primSink ^= run(n) }}
}

// Throughput kernels: one per routine, each with a direct call.

func tpWH64() rtcompare.Candidate {
	k := keys64()
	return batch("WH64", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= hashalt.WH64(k[i&primKeyMask], primSeed)
		}
		return acc
	})
}

func tpWH64Det() rtcompare.Candidate {
	k := keys64()
	return batch("WH64Det", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= hashing.WH64Det(k[i&primKeyMask], primSeed)
		}
		return acc
	})
}

func tpSM64() rtcompare.Candidate {
	k := keys64()
	return batch("Splitmix64", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= hashing.Splitmix64(k[i&primKeyMask] ^ primSeed)
		}
		return acc
	})
}

func tpWH32() rtcompare.Candidate {
	k := keys32()
	return batch("WH32", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= hashalt.WH32(k[i&primKeyMask], primSeed)
		}
		return acc
	})
}

func tpWH32DetGR() rtcompare.Candidate {
	k := keys32()
	return batch("WH32DetGR", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= hashing.WH32DetGR(k[i&primKeyMask], primSeed)
		}
		return acc
	})
}

func tpSM32() rtcompare.Candidate {
	k := keys32()
	return batch("Splitmix64/32", func(n uint64) (acc uint64) {
		for i := range n {
			acc ^= splitmix32(k[i&primKeyMask], primSeed)
		}
		return acc
	})
}

// Latency kernels: the output feeds the next input, so the chain is the hash's
// own dependency chain. The start value comes from the key table only so that
// the compiler cannot see a constant.

func latWH64() rtcompare.Candidate {
	k := keys64()
	return batch("WH64", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = hashalt.WH64(x, primSeed)
		}
		return x
	})
}

func latWH64Det() rtcompare.Candidate {
	k := keys64()
	return batch("WH64Det", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = hashing.WH64Det(x, primSeed)
		}
		return x
	})
}

func latSM64() rtcompare.Candidate {
	k := keys64()
	return batch("Splitmix64", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = hashing.Splitmix64(x ^ primSeed)
		}
		return x
	})
}

func latWH32() rtcompare.Candidate {
	k := keys32()
	return batch("WH32", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = uint32(hashalt.WH32(x, primSeed))
		}
		return uint64(x)
	})
}

func latWH32DetGR() rtcompare.Candidate {
	k := keys32()
	return batch("WH32DetGR", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = uint32(hashing.WH32DetGR(x, primSeed))
		}
		return uint64(x)
	})
}

func latSM32() rtcompare.Candidate {
	k := keys32()
	return batch("Splitmix64/32", func(n uint64) uint64 {
		x := k[n&primKeyMask]
		for range n {
			x = uint32(splitmix32(x, primSeed))
		}
		return uint64(x)
	})
}

// TestPrimitiveHashThroughput answers which hash makes a set of plain integers
// fastest when it looks up many unrelated keys: the wyhash-derived routines or
// splitmix64.
//
// It is the lab's comparison of the primitive hash routines in package hashing
// and their non-deterministic predecessors in lab/hashalt, each pair measured
// with rtcompare across processes through lab/measure.
//
// Each comparison hashes the same 4096 precomputed keys; a positive delta means
// the first-named routine is faster. It asserts nothing about who wins.
func TestPrimitiveHashThroughput(t *testing.T) {
	measure.Run(t,
		measure.Pair("uint64 WH64Det vs Splitmix64", tpWH64Det, tpSM64),
		measure.Pair("uint64 WH64 vs Splitmix64", tpWH64, tpSM64),
		measure.Pair("uint64 WH64Det vs WH64", tpWH64Det, tpWH64),
		measure.Pair("uint32 WH32DetGR vs Splitmix64/32", tpWH32DetGR, tpSM32),
		measure.Pair("uint32 WH32 vs Splitmix64/32", tpWH32, tpSM32),
		measure.Pair("uint32 WH32DetGR vs WH32", tpWH32DetGR, tpWH32),
	)
}

// TestPrimitiveHashLatency answers the same question for a lookup that has to
// wait for its hash before it can probe: how long one hash takes from input to
// result.
//
// It is the latency counterpart of TestPrimitiveHashThroughput, over the same
// routines and pairs.
//
// Each comparison chains a routine into itself, so that every hash waits for
// the one before; a positive delta means the first-named routine is faster.
func TestPrimitiveHashLatency(t *testing.T) {
	measure.Run(t,
		measure.Pair("uint64 WH64Det vs Splitmix64", latWH64Det, latSM64),
		measure.Pair("uint64 WH64 vs Splitmix64", latWH64, latSM64),
		measure.Pair("uint64 WH64Det vs WH64", latWH64Det, latWH64),
		measure.Pair("uint32 WH32DetGR vs Splitmix64/32", latWH32DetGR, latSM32),
		measure.Pair("uint32 WH32 vs Splitmix64/32", latWH32, latSM32),
		measure.Pair("uint32 WH32DetGR vs WH32", latWH32DetGR, latWH32),
	)
}
