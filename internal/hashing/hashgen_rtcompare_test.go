//go:build set3lab

// Lab code, like wordplan_rtcompare_test.go next to it: it carries the set3lab
// tag and lives in this package only because what it compares is
// package-internal. These comparisons used to be Go benchmarks in the default
// build; the lab measures runtime only through rtcompare across processes, so
// they moved here. Run them with:
//
//	go test -tags set3lab -run TestRtcompare_ -v ./internal/hashing
package hashing

import (
	"reflect"
	"testing"
	"unsafe"

	"github.com/TomTonic/Set3/lab/measure"
	"github.com/TomTonic/rtcompare"
)

const rtSeed = uint64(0x1234)

// The struct shapes the comparisons hash.

// benchPaddingStruct has inter-field padding (uint8 → uint64 alignment).
type benchPaddingStruct struct {
	A uint8
	B uint64
}

// benchFloatStruct has a float64 requiring canonicalization.
type benchFloatStruct struct {
	X int32
	F float64
}

// benchStringStruct contains a string field.
type benchStringStruct struct {
	N int32
	S string
}

// benchMixed has scalar, float, string, and complex fields.
type benchMixed struct {
	A uint64
	B float32
	C string
	D complex64
}

// benchLargeStruct has many fields of mixed types.
type benchLargeStruct struct {
	A int64
	B float64
	C int32
	D float32
	E string
	F uint64
	G complex128
}

// The shapes the closure-builder comparisons run on, shared with hashgen_test.go.
type benchOps4 = genOps4
type benchOps5 = genOps5
type benchOps6 = genOps6
type benchOps7 = genOps7
type benchOps8 = genOps8
type benchRaw12 = rawEligible12
type benchRaw16 = rawEligible16
type benchRaw20 = rawEligible20
type benchRaw24 = rawEligible24
type benchRaw28 = rawEligible28
type benchRaw32 = rawEligible32

// rtValues returns rtWordValues distinct values of K, so that a candidate does
// not hash one value the branch predictor has memorised.
func rtValues[K any]() []K {
	out := make([]K, rtWordValues)
	for i := range out {
		fillForHashing(reflect.ValueOf(&out[i]).Elem(), i)
	}
	return out
}

// rtFunction is a candidate that calls a HashFunction through its value, as
// Set3 does, over its own table of distinct values of K. build runs in the
// candidate's builder, so whatever the function captures is built there too.
func rtFunction[K any](name string, build func() HashFunction) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		fn := build()
		values := rtValues[K]()
		base, size := unsafe.Pointer(&values[0]), unsafe.Sizeof(values[0])
		return rtcompare.Candidate{Name: name, Batch: func(n uint64) {
			var acc uint64
			for i := range n {
				acc ^= fn(unsafe.Add(base, uintptr(i%rtWordValues)*size), rtSeed)
			}
			rtWordSink ^= acc
		}}
	}
}

// rtHasher is a candidate that goes through RuntimeHasher.Hash, the way the
// set reaches its hash, Noescape and all.
func rtHasher[K comparable](name string) func() rtcompare.Candidate {
	return func() rtcompare.Candidate {
		h := MakeRuntimeHasher[K](rtSeed)
		values := rtValues[K]()
		return rtcompare.Candidate{Name: name, Batch: func(n uint64) {
			var acc uint64
			for i := range n {
				acc ^= h.Hash(values[i%rtWordValues])
			}
			rtWordSink ^= acc
		}}
	}
}

func generated[K comparable]() HashFunction { return MakeRuntimeHasher[K](rtSeed).fn }

func fallback[K comparable]() HashFunction { return HashFallbackMaphash[K] }

// TestRtcompare_GeneratedVsFallback answers how much a struct key gains from the
// hash function the generator builds for it, over hashing it through
// hash/maphash.
//
// The generator in package hashing builds a closure per element type; the
// maphash fallback is what every type would cost without it, and what types the
// generator declines still cost. Both are called through their function value,
// as Set3 calls them, with rtcompare across processes through lab/measure.
//
// Each comparison hashes the same 256 distinct values of one struct shape; a
// positive delta means the generated function is faster.
func TestRtcompare_GeneratedVsFallback(t *testing.T) {
	measure.Run(t,
		measure.Pair("padding struct generated vs maphash",
			rtFunction[benchPaddingStruct]("generated", generated[benchPaddingStruct]),
			rtFunction[benchPaddingStruct]("maphash", fallback[benchPaddingStruct])),
		measure.Pair("float struct generated vs maphash",
			rtFunction[benchFloatStruct]("generated", generated[benchFloatStruct]),
			rtFunction[benchFloatStruct]("maphash", fallback[benchFloatStruct])),
		measure.Pair("string struct generated vs maphash",
			rtFunction[benchStringStruct]("generated", generated[benchStringStruct]),
			rtFunction[benchStringStruct]("maphash", fallback[benchStringStruct])),
		measure.Pair("mixed struct generated vs maphash",
			rtFunction[benchMixed]("generated", generated[benchMixed]),
			rtFunction[benchMixed]("maphash", fallback[benchMixed])),
		measure.Pair("large struct generated vs maphash",
			rtFunction[benchLargeStruct]("generated", generated[benchLargeStruct]),
			rtFunction[benchLargeStruct]("maphash", fallback[benchLargeStruct])),
	)
}

// unrolled and loop build the two closure shapes for K's merged ops.
func unrolled[K any]() HashFunction {
	var zero K
	return buildClosureFromOps(mergeByteBlocks(flattenStructOps(reflect.TypeOf(zero), 0)))
}

func loop[K any]() HashFunction {
	var zero K
	return buildLoopClosureFromOpsBaseline(mergeByteBlocks(flattenStructOps(reflect.TypeOf(zero), 0)))
}

// TestRtcompare_UnrolledVsLoop answers whether the generator's unrolled
// closures for structs of four to eight fields are faster than the loop over
// the ops they replaced.
//
// It covers the closure builder in package hashing, measured with rtcompare
// across processes through lab/measure.
//
// Each comparison hashes the same 256 values; a positive delta means the
// unrolled closure is faster.
func TestRtcompare_UnrolledVsLoop(t *testing.T) {
	measure.Run(t,
		measure.Pair("4 ops unrolled vs loop", rtFunction[benchOps4]("unrolled", unrolled[benchOps4]), rtFunction[benchOps4]("loop", loop[benchOps4])),
		measure.Pair("5 ops unrolled vs loop", rtFunction[benchOps5]("unrolled", unrolled[benchOps5]), rtFunction[benchOps5]("loop", loop[benchOps5])),
		measure.Pair("6 ops unrolled vs loop", rtFunction[benchOps6]("unrolled", unrolled[benchOps6]), rtFunction[benchOps6]("loop", loop[benchOps6])),
		measure.Pair("7 ops unrolled vs loop", rtFunction[benchOps7]("unrolled", unrolled[benchOps7]), rtFunction[benchOps7]("loop", loop[benchOps7])),
		measure.Pair("8 ops unrolled vs loop", rtFunction[benchOps8]("unrolled", unrolled[benchOps8]), rtFunction[benchOps8]("loop", loop[benchOps8])),
	)
}

// genericBlock is HashBytesBlock over the first size bytes, the path the
// fixed-size helpers short-cut.
func genericBlock(size int) func() HashFunction {
	return func() HashFunction {
		return func(p unsafe.Pointer, seed uint64) uint64 {
			return HashBytesBlock(seed, unsafe.Slice((*byte)(p), size)) //nolint:gosec
		}
	}
}

func fixed(fn HashFunction) func() HashFunction { return func() HashFunction { return fn } }

// TestRtcompare_FixedBlockVsGeneric answers whether the dedicated helpers for
// 12- to 32-byte blocks pay for themselves against the generic byte-block hash.
//
// They are the entry points a raw-block struct key of those sizes reaches;
// measured with rtcompare across processes through lab/measure.
//
// Each comparison hashes the leading bytes of the same 256 distinct 32-byte
// blocks; a positive delta means the dedicated helper is faster.
func TestRtcompare_FixedBlockVsGeneric(t *testing.T) {
	measure.Run(t,
		measure.Pair("12 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock12)), rtFunction[[32]byte]("generic", genericBlock(12))),
		measure.Pair("16 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock16)), rtFunction[[32]byte]("generic", genericBlock(16))),
		measure.Pair("20 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock20)), rtFunction[[32]byte]("generic", genericBlock(20))),
		measure.Pair("24 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock24)), rtFunction[[32]byte]("generic", genericBlock(24))),
		measure.Pair("28 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock28)), rtFunction[[32]byte]("generic", genericBlock(28))),
		measure.Pair("32 bytes fixed vs generic", rtFunction[[32]byte]("fixed", fixed(hashByteBlock32)), rtFunction[[32]byte]("generic", genericBlock(32))),
	)
}

func specialized[K comparable]() HashFunction { return HashAsByteArray[K] }

func unspecialized[K comparable]() HashFunction { return hashAsByteArrayGeneric[K] }

// TestRtcompare_HashAsByteArrayVsGeneric answers whether HashAsByteArray's
// size dispatch is faster than the generic implementation it replaced, for the
// raw-block struct keys of 12 to 32 bytes.
//
// HashAsByteArray is the hash every raw-block-eligible key type gets; measured
// with rtcompare across processes through lab/measure.
//
// Each comparison hashes the same 256 values of a struct of that size; a
// positive delta means the specialized path is faster.
func TestRtcompare_HashAsByteArrayVsGeneric(t *testing.T) {
	measure.Run(t,
		measure.Pair("raw 12 bytes specialized vs generic", rtFunction[benchRaw12]("specialized", specialized[benchRaw12]), rtFunction[benchRaw12]("generic", unspecialized[benchRaw12])),
		measure.Pair("raw 16 bytes specialized vs generic", rtFunction[benchRaw16]("specialized", specialized[benchRaw16]), rtFunction[benchRaw16]("generic", unspecialized[benchRaw16])),
		measure.Pair("raw 20 bytes specialized vs generic", rtFunction[benchRaw20]("specialized", specialized[benchRaw20]), rtFunction[benchRaw20]("generic", unspecialized[benchRaw20])),
		measure.Pair("raw 24 bytes specialized vs generic", rtFunction[benchRaw24]("specialized", specialized[benchRaw24]), rtFunction[benchRaw24]("generic", unspecialized[benchRaw24])),
		measure.Pair("raw 28 bytes specialized vs generic", rtFunction[benchRaw28]("specialized", specialized[benchRaw28]), rtFunction[benchRaw28]("generic", unspecialized[benchRaw28])),
		measure.Pair("raw 32 bytes specialized vs generic", rtFunction[benchRaw32]("specialized", specialized[benchRaw32]), rtFunction[benchRaw32]("generic", unspecialized[benchRaw32])),
	)
}

// benchFallbackKey is deliberately not handled by any specialized path: the
// interface field forces GenerateHashFunction to bail out, so the maphash
// fallback is used.
type benchFallbackKey struct {
	A uint64
	B any
}

// benchPlainPair is benchFallbackKey with the interface replaced by a word: the
// cost the fallback key would have if the generator could take it.
type benchPlainPair struct {
	A uint64
	B uint64
}

// TestRtcompare_HasherPaths answers what the routes into a hash cost around
// the hash itself: RuntimeHasher.Hash against calling the closure directly,
// a named integer type against the plain one, and the maphash fallback that a
// struct with an interface field is forced onto, against a struct of the same
// size the generator takes.
//
// These cover RuntimeHasher in package hashing, measured with rtcompare across
// processes through lab/measure.
//
// Each comparison hashes the same 256 values on both sides where the types
// allow it; a positive delta means the first-named route is faster.
func TestRtcompare_HasherPaths(t *testing.T) {
	measure.Run(t,
		measure.Pair("float struct direct closure vs RuntimeHasher.Hash",
			rtFunction[benchFloatStruct]("direct", generated[benchFloatStruct]), rtHasher[benchFloatStruct]("Hash")),
		measure.Pair("3xfloat64 direct closure vs RuntimeHasher.Hash",
			rtFunction[wpFloat3]("direct", generated[wpFloat3]), rtHasher[wpFloat3]("Hash")),
		measure.Pair("uint64 plain vs named", rtHasher[uint64]("uint64"), rtHasher[namedU64]("namedU64")),
		measure.Pair("2-word struct generated vs interface-field fallback",
			rtHasher[benchPlainPair]("generated"), rtHasher[benchFallbackKey]("fallback")),
	)
}
