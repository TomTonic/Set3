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

/*
Package set3 implements a set as a flat, open-addressed hash table.

Unlike most set implementations in Go, Set3 does not wrap map[T]struct{}.
It is a Go port of the "Fast, Efficient, Cache-friendly Hash Table" from
Abseil, Google's C++ library, derived from SwissMap. Elements are stored in
groups of eight, each group guarded by a single 64-bit control word that holds
one 7-bit hash fragment per slot, so a whole group is probed with a couple of
integer operations and no SIMD instructions.

In the lab suite it is faster than the map[T]struct{} of Go 1.27 in 182 of 185
cases at twelve elements or more, by a median of 38%, and a large set created at
its final size holds half to two thirds of the map's bytes. For sets that never
exceed eight elements a map is usually the better choice, and the tighter map
layout planned for Go 1.28 takes most of the memory lead away; the README has
the figures.
[Set3.RehashToCapacity] lets a caller trade one against the other explicitly.

Start with [Empty], [EmptyWithCapacity], [From], or [FromArray]; every other
operation is a method on [Set3]. The set operations that combine two sets
([Set3.Unite], [Set3.Intersect], [Set3.Subtract]) return a new set and leave
their operands untouched, while the Add and Remove methods modify the receiver
in place.

The hash function is chosen per element type when the set is created. A Set3 is
not safe for concurrent modification.

Floating-point elements follow set semantics rather than those of ==: every
NaN is the same element, wherever it sits in the element — a bare float, a
complex part, a struct field or an array element. Adding NaN twice leaves one,
and Contains finds it. A map[float64]struct{} instead keeps a separate entry for
every NaN ever added and can never find one. As with ==, -0.0 and +0.0 are the
same element. Interface element types are the exception: their NaNs are hashed
by hash/maphash, which hashes a NaN randomly, so they behave as in a map.
*/
package set3

import (
	"fmt"
	"iter"
	"math"
	"math/bits"
	"math/rand/v2"
	"reflect"
	"strings"
	"unsafe"

	"github.com/TomTonic/Set3/internal/hashing"
	"github.com/TomTonic/Set3/internal/prime"
)

// The two numbers that decide how much memory a set spends per element, and
// the rule that keeps a churning set from drifting away from them.
//
// set3maxAvgGroupLoad is the operating point: a group holds eight slots and the
// table is allowed to fill 4.8 of them on average, so a set runs at up to 60%
// occupancy against a native map's 47%. That is the whole of Set3's memory
// advantage together with the unpadded slot, and it is also what makes its
// probe sequences longer. RehashToCapacity moves the point per set; this is the
// default it starts from.
//
// growthNumerator/growthDenominator is what keeps a set that removes as often
// as it inserts from quietly leaving that operating point.
//
// live counts the elements, dead the tombstones. Remove can
// clear a slot outright only when its group still has an empty slot to
// terminate probes with, and in a full table it usually does not; it leaves a
// tombstone instead. Add reuses a tombstone only when one happens to lie on the
// probe path of the element being inserted. So a window whose element count
// never changes still fills the table up, and a table that grew on that
// pressure has spent memory on nothing.
//
// Whether it drifts depends on where the keys come from, and the difference is
// stark. Measured at 262 144 uint64 keys over twenty window turns, before any
// of this existed: a window cycling a bounded ring of 2n keys held 16.62 bytes
// per element, because a returning key finds the home group it had before and
// lands on its own tombstone. A window over keys the set had never seen grew
// its table 2.25x and settled at 36% occupancy with 43% of its non-empty slots
// tombstones.
//
// Two rules prevent that. Add grows the table only when the live elements reach
// the limit; tombstones do not count. Remove reclaims the tombstones whenever
// they reach an eighth of the limit — see removeLeftTooManyTombstones, which is
// on the removal path because that is where tombstones are made, and only in
// the branch that actually makes one. Together they keep the slots in use,
// tombstones included, at or below 1.125 times the limit: 5.4 of 8 per group,
// so probes always find an empty slot to stop at. The fraction trades the cost of
// reclaiming against the length of the probes in a churning set.
//
// Counting tombstones towards growth, as Set3 once did, made a set created at
// exactly the right capacity grow by half on its first replaced elements.
//
// Reclaiming is compactInPlace, which rearranges the table it already has
// instead of allocating a replacement, the way Abseil does it.
const (
	set3groupSize       = 8
	set3maxAvgGroupLoad = 4.8

	growthNumerator   = 7
	growthDenominator = 8

	// startGroups is the size of the table Empty starts with: three groups, room
	// for 14 elements. Most sets are created without a size and many stay small,
	// so a larger start wastes memory on them. Three groups also grow straight to
	// five; two would grow twice in quick succession, to three and then to five.
	startGroups = 3

	set3loBits uint64 = 0x0101010101010101
	set3hiBits uint64 = 0x8080808080808080

	set3AllEmpty   uint64 = 0x8080808080808080
	set3AllDeleted uint64 = 0xFEFEFEFEFEFEFEFE
	set3Empty      uint64 = 0b0000_1000_0000
	set3Deleted    uint64 = 0b0000_1111_1110
	// set3Sentinel   uint64 = 0b0000_1111_1111
)

// Returns a mask indicating which slots in the control word m match the
// given h2 value. For each matching slot in m, the corresponding byte
// in the result is 0x80; otherwise, it is 0x00.
func set3ctlrMatchH2(m uint64, h uint64) uint64 {
	return set3hasZeroByte(m ^ (set3loBits * h))
}

// Returns a mask indicating which slots in the control word m are empty.
// For each empty slot in m, the corresponding byte in the result is 0x80;
// otherwise, it is 0x00.
func set3ctlrMatchEmpty(m uint64) uint64 {
	return set3hasZeroByte(m ^ set3hiBits)
}

// Returns a mask indicating which slots in the control word m are deleted.
// For each deleted slot in m, the corresponding byte in the result is 0x80;
// otherwise, it is 0x00.
func set3ctlrMatchDeleted(m uint64) uint64 {
	return set3hasZeroByte(m ^ (set3loBits * set3Deleted))
}

// Returns the byte number of the next set bit in b (starting from LSB).
// Designed to be used with the result of set3ctlrMatchH2 or set3ctlrMatchEmpty:
// each byte in b is either 0x00 or 0x80; thus, after matching Empty or the
// H2 value at all positions at once, this function can be used to iterate
// over all matching positions.
// Clears that bit in b before returning, so that repeated calls return
// the next matching position. If no (more) bit is set in b, then this function
// returns 0.
func set3nextMatch(b *uint64) int {
	s := bits.TrailingZeros64(*b) // returns the number of consecutive zero bits starting from the least-significant bit (LSB), e.g., for b=0b0010_1000, it returns 3
	*b &= ^(1 << s)               // clear bit |s|, i.e., the first bit that was set starting from the LSB
	return s >> 3                 // div by 8
}

// Returns a mask indicating which bytes in x are zero.
// For each byte in x that is zero, the corresponding byte in the result
// is 0x80; otherwise, it is 0x00.
func set3hasZeroByte(x uint64) uint64 {
	return ((x - set3loBits) & ^(x)) & set3hiBits
}

// Set3 is a hash set of type K.
type Set3[T comparable] struct {
	// seed and hash are the element hash: hash(&element, seed). Every operation
	// hashes through them, or inline when wordKey or floatKey is set, or
	// through hashing.HashLongString for long strings, with the same few lines
	// written out; see hashWord for why they are not a method.
	seed uint64
	hash hashing.HashFunction
	// nanEqual completes == for element types holding floats, so that a set
	// treats every NaN as one value, as its hash already does. It is nil for
	// every other type, and used only for elements holding a NaN; see holdsNaN.
	nanEqual     hashing.EqualFunction
	groupCtrl    []uint64
	groupSlot    [][set3groupSize]T
	live         uint32
	dead         uint32
	elementLimit uint32
	// wordKey selects hashWord or hashHalfWord, by the size of T, over hash;
	// see hashesAsWord.
	wordKey bool
	// floatKey does the same for floats, whose bits need folding first; see
	// hashesAsFloat. Never set together with wordKey.
	floatKey bool
	// stringKey sends long strings to hashing.HashLongString instead of hash;
	// see isLongString. Set for string and types defined on it.
	stringKey bool
}

// hashesAsWord reports whether elements of this kind are hashed inline by their
// bits, by hashWord and hashHalfWord: the 64-bit and 32-bit integers, pointers and
// channels, and types defined on them. Addresses are close together and multiples
// of eight or more, but hashWord spreads them like random numbers;
// TestAddressesSpreadLikeRandom in lab/hashquality shows it.
//
// Size alone cannot tell, because a float64 is as wide as a uint64 but has to
// hash -0.0 like +0.0 and every NaN alike.
func hashesAsWord(kind reflect.Kind) bool {
	switch kind {
	case reflect.Uint64, reflect.Int64, reflect.Uint32, reflect.Int32, reflect.Uint, reflect.Int,
		reflect.Uintptr, reflect.Pointer, reflect.UnsafePointer, reflect.Chan:
		return true // from reflect.Uint on, the platform decides between the two
	default:
		return false
	}
}

// hashesAsFloat reports whether elements of this kind are hashed inline after
// foldFloat64 or inside hashFloat32: float64, float32 and types defined on them. A struct
// or array around a float is not among them and keeps its generated hash.
func hashesAsFloat(kind reflect.Kind) bool {
	switch kind {
	case reflect.Float64, reflect.Float32:
		return true
	default:
		return false
	}
}

// maxShortString is the length up to which a string is hashed by
// hashing.HashString. In TestRtcompare_LongStrings (lab/inlining) it was as fast
// as hash/maphash at 128 bytes, faster at 100 and slower at 192.
const maxShortString = 128

// isLongString reports whether the string at p goes to hashing.HashLongString.
//
// The set asks and not HashString, because a function that may call another
// sets up a stack frame at its start for every string it gets, long or short.
// That cost short strings 3 to 6 % of a lookup in TestRtcompare_StringFork. The
// set's operations have a frame anyway.
func isLongString(p unsafe.Pointer) bool { return len(*(*string)(p)) > maxShortString }

// hashWord is hashing.WH64Det, repeated here so that it is inlined into Set3's
// operations, which leaves a 64-bit integer element in its register and the
// operation without a call.
//
// The repetition is needed because generic code is compiled in the program that
// uses it, and Go 1.27 inlines the functions it calls only from packages that
// program imports itself: set3, but not hashing. The same holds for noescape.
// Reaching the hash through hashing.RuntimeHasher.Hash cost three nested calls
// there, though not in the tests of this module, which import hashing.
//
// The choice between hashWord and the function value is written out wherever an
// element is hashed. As a method it exceeds the inlining budget and becomes a
// call again. The unsafe.Sizeof in its conditions is a constant, so the compiler
// keeps only the branch for the size at hand, and none for any other size.
//
// Every way takes the address of key, a copy, and never of the element: the
// compiler keeps a variable in memory for the whole function once its address
// is taken anywhere, even in a branch it drops. Assigning key back after the
// call serves the way without one. A call loses all registers, and without the
// assignment all ways would read the element from the stack from there on.
//
// TestHashWordIsTheLibraryHash holds it equal to hashing.WH64Det.
func hashWord(val, seed uint64) uint64 {
	hi, lo := bits.Mul64(val^hashing.P1, bits.RotateLeft64(val, 32)^seed)
	hi, lo = bits.Mul64(hashing.M5^8, hi^lo)
	return hi ^ lo
}

// hashHalfWord is hashing.WH32DetGR, repeated here for the 32-bit integers for
// the reason given on hashWord. TestHashHalfWordIsTheLibraryHash holds the two
// equal.
func hashHalfWord(val uint32, seed uint64) uint64 {
	a := hashing.GoldenRatio32 * uint64(val)
	hi, lo := bits.Mul64(a^hashing.P1, a^seed)
	hi, lo = bits.Mul64(hashing.M5^4, hi^lo)
	return hi ^ lo
}

// foldFloat64 gives float64 bit patterns that a set must not tell apart one
// common pattern: -0.0 becomes +0.0, and every NaN the same NaN. hashWord of the
// result is hashing.HashF64WHdet.
//
// It repeats the test package hashing uses for floats inside structs; see
// canonF64FromBits there for why it looks at the bits and how one comparison
// finds every NaN. TestFloatHashesAreTheLibraryHashes holds the results equal.
func foldFloat64(u uint64) uint64 {
	a := u << 1 // without the sign
	if a == 0 {
		return 0
	}
	if a > 0xffe0000000000000 { // +Inf << 1
		return 0x7ff8000000000000
	}
	return u
}

// hashFloat32 is hashing.HashF32SM on the bits of the element: the folding of
// foldFloat64 for 32 bits, the result doubled up and mixed by splitmix64.
func hashFloat32(u uint32, seed uint64) uint64 {
	a := u << 1
	if a == 0 {
		u = 0
	} else if a > 0xff000000 { // +Inf << 1
		u = 0x7fc00000
	}
	x := (seed ^ 0x0000000100000001*uint64(u)) + 0x9E3779B97F4A7C15
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ^ (x >> 27)) * 0x94D049BB133111EB
	return x ^ (x >> 31)
}

// noescape is hashing.Noescape, repeated here, directives included, so that it
// is inlined; see hashWord. The contract is the original's: what is called with
// the result must not retain it, which hashing.HashFunction demands.
//
//go:nosplit
//go:nocheckptr
func noescape(p unsafe.Pointer) unsafe.Pointer {
	x := uintptr(p)
	return unsafe.Pointer(x ^ 0) //nolint:govet,gosec,staticcheck // the pointer laundering is the whole point
}

/*
Returns a string representation of the elements of thisSet in Roster notation (https://en.wikipedia.org/wiki/Set_(mathematics)#Roster_notation).
The order of the elements in the result is arbitrarily.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	fmt.Println(set) // will print "{2,3,1}" with the numbers in arbitrary order
*/
func (thisSet *Set3[T]) String() string {
	if thisSet == nil {
		return "{nil}"
	}
	var builder strings.Builder
	builder.WriteString("{")
	total := thisSet.Size()
	cnt := uint32(0)
	for e := range thisSet.MutableRange() {
		fmt.Fprintf(&builder, "%v", e)
		if cnt < total-1 {
			builder.WriteString(",")
		}
		cnt++
	}
	builder.WriteString("}")
	return builder.String()
}

/*
Empty creates a new and empty Set3 with room for 14 elements. Choose this constructor if you have no idea on how big your set will be, and [EmptyWithCapacity] if you do: it saves the set from growing while you fill it.
You can add as many elements to this set as you like, the backing data structure will automatically be reorganized to fit your needs.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
*/
func Empty[T comparable]() *Set3[T] {
	// Kept small enough for the compiler to inline, with constant sizes: a set
	// that never leaves the calling function then lives on its stack, first table
	// included, and costs no allocation at all, as a small map does. Creating and
	// filling a set of five uint64 took half the time that way.
	// TestLocalSetNeedsNoAllocation fails when this is lost.
	return (&Set3[T]{groupCtrl: make([]uint64, startGroups), groupSlot: make([][set3groupSize]T, startGroups)}).setUp()
}

/*
EmptyWithCapacity creates a new and empty Set3 with a given initial capacity. Choose this constructor if you have a pretty good idea on how big your set will be.
Nonetheless, you can add as many elements to this set as you like, the backing data structure will automatically be reorganized to fit your needs.

Example:

	set1 := Empty[int]() // you can put 1 mio. ints in set1. set1 will rehash itself several times while adding them
	set2 := EmptyWithCapacity[int](2_000_000) // you can put 1 mio. ints in set2. set2 does not need to rehash itself while adding them
*/
func EmptyWithCapacity[T comparable](initialCapacity uint32) *Set3[T] {
	reqNrOfGroups := calcReqNrOfGroups(initialCapacity)
	nrOfGroups := groupCountFor(reqNrOfGroups)
	return (&Set3[T]{groupCtrl: make([]uint64, nrOfGroups), groupSlot: make([][set3groupSize]T, nrOfGroups)}).setUp()
}

// setUp makes thisSet, which has nothing but its zeroed table yet, an empty set
// ready for use, and returns it. It is separate from the constructors so that
// Empty stays small enough to be inlined.
func (thisSet *Set3[T]) setUp() *Set3[T] {
	kind := reflect.TypeFor[T]().Kind()
	thisSet.seed = randomSeed()
	thisSet.hash = hashing.MakeRuntimeHasher[T](thisSet.seed).Func()
	thisSet.wordKey = hashesAsWord(kind)
	thisSet.floatKey = hashesAsFloat(kind)
	thisSet.stringKey = kind == reflect.String
	thisSet.nanEqual = hashing.MakeNaNEqual[T]()
	thisSet.elementLimit = elementLimitFor(uint32(len(thisSet.groupCtrl))) //nolint:gosec
	for i := range thisSet.groupCtrl {
		thisSet.groupCtrl[i] = set3AllEmpty
	}
	return thisSet
}

// randomSeed returns a random, non-zero hash seed.
//
// Only the lowest bit is forced; all other 63 bits keep the full entropy of
// rand.Uint64. A seed of zero is avoided because hashing.SeedToMaphashSeed
// treats it as "uninitialized" and substitutes a fixed constant, which would
// make the seed non-random for the maphash fallback path.
func randomSeed() uint64 {
	// gosec: this seeds hashing, not cryptography; a CSPRNG would only cost time.
	return rand.Uint64() | 1 //nolint:gosec
}

// groupCountFor returns the number of groups to allocate for reqNrOfGroups:
// the next prime at or above it. A prime group count is what makes the
// modulo-free index reduction in getGroupIndex spread the high hash bits.
//
// gosec: the result always fits in a uint32. reqNrOfGroups is derived from a
// uint32 capacity divided by set3maxAvgGroupLoad, so it never exceeds ~6.6e8,
// and the next prime above that is far below 2^32.
func groupCountFor(reqNrOfGroups uint32) uint32 {
	return uint32(prime.Next(uint64(reqNrOfGroups))) //nolint:gosec
}

// elementLimitFor returns how many elements groups groups take before the table
// grows. The largest tables have room for more than a uint32 counts, so it stops
// at the largest uint32 instead of wrapping around.
func elementLimitFor(groups uint32) uint32 {
	return uint32(min(float64(groups)*set3maxAvgGroupLoad, math.MaxUint32))
}

// calcReqNrOfGroups returns the smallest number of groups whose element limit is
// at least reqCapa, so that a set filled to its capacity does not grow.
func calcReqNrOfGroups(reqCapa uint32) uint32 {
	reqNrOfGroups := uint32(math.Ceil(float64(reqCapa) / set3maxAvgGroupLoad))
	if reqNrOfGroups <= 1 {
		return 1
	}
	return reqNrOfGroups
}

/*
From is a convenience constructor to directly create a Set3 from given arguments. It creates a new Set3 and adds all (unique) elements to this set.

If the arguments contain duplicates, the duplicates are omitted. If no arguments are provided, an empty Set3 is returned.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := From(1, 2, 3) // set1 and set2 are equal
*/
func From[T comparable](args ...T) *Set3[T] {
	if args == nil {
		return Empty[T]()
	}
	result := EmptyWithCapacity[T](uint32(len(args) * 7 / 5)) //nolint:gosec
	for _, e := range args {
		result.Add(e)
	}
	return result
}

/*
FromArray is a convenience constructor to directly create a Set3 from given values. It creates a new Set3 and adds all (unique) elements to this set.

If the array contains duplicates, the duplicates are omitted. If data is nil, an empty Set3 is returned.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := FromArray([]int{1, 2, 3}) // set1 and set2 are equal
*/
func FromArray[T comparable](data []T) *Set3[T] {
	if data == nil {
		return Empty[T]()
	}
	// Half again as much room as the data needs.
	//
	// FromArray is a convenience for starting a set from something you already
	// have and then working with it, and working with a set means inserting
	// into it — removal is the rarer call in practice. So this deliberately does
	// not match EmptyWithCapacity's contract, which is "this is the size I mean"
	// and leaves the table at the default occupancy. Here the caller has said
	// nothing about a size, so the sensible default is room to grow by half
	// before anything has to be rehashed.
	//
	// Computed in uint64 and clamped, because len(data)*3/2 on a very large
	// slice would otherwise wrap the uint32 the constructor takes and ask for a
	// tiny table.
	capacity := uint64(len(data)) * 3 / 2 //nolint:gosec
	if capacity > math.MaxUint32 {
		capacity = math.MaxUint32
	}
	result := EmptyWithCapacity[T](uint32(capacity)) //nolint:gosec
	for _, e := range data {
		result.Add(e)
	}
	return result
}

/*
Clone creates an exact clone of thisSet. You can manipulate both clones independently.

Cloning is 'cheap' in comparison with creating a new set and adding all elements from this set, as only the backing data structures are copied (no rehashing is applied).

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := set1.Clone() // set2 will be an exact but independent clone of set1
*/
func (thisSet *Set3[T]) Clone() *Set3[T] {
	result := &Set3[T]{
		seed:         thisSet.seed,
		hash:         thisSet.hash,
		wordKey:      thisSet.wordKey,
		floatKey:     thisSet.floatKey,
		stringKey:    thisSet.stringKey,
		nanEqual:     thisSet.nanEqual,
		groupCtrl:    make([]uint64, len(thisSet.groupCtrl)),
		groupSlot:    make([][set3groupSize]T, len(thisSet.groupSlot)),
		elementLimit: thisSet.elementLimit,
		live:         thisSet.live,
		dead:         thisSet.dead,
	}
	copy(result.groupCtrl, thisSet.groupCtrl)
	copy(result.groupSlot, thisSet.groupSlot)
	return result
}

/*
Contains returns true if the element is contained in thisSet.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	b1 := set.Contains(2) // b1 will be true
	b2 := set.Contains(4) // b2 will be false
*/
func (thisSet *Set3[T]) Contains(element T) bool {
	var hash uint64
	switch key := element; {
	case unsafe.Sizeof(key) == 8 && thisSet.wordKey:
		hash = hashWord(*(*uint64)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 8 && thisSet.floatKey:
		hash = hashWord(foldFloat64(*(*uint64)(unsafe.Pointer(&key))), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.wordKey:
		hash = hashHalfWord(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.floatKey:
		hash = hashFloat32(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == unsafe.Sizeof("") && thisSet.stringKey && isLongString(unsafe.Pointer(&key)): //nolint:gosec
		hash = hashing.HashLongString(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	default:
		hash = thisSet.hash(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	}
	if thisSet.nanEqual != nil && holdsNaN(element) {
		_, _, found := thisSet.findNaN(element, hash)
		return found
	}
	H2 := (hash & 0x0000_0000_0000_007f)
	groupCtrl := thisSet.groupCtrl
	groupSlot := thisSet.groupSlot
	groupCount := uint64(len(groupCtrl))
	_ = groupSlot[groupCount-1] // bounds-check elimination hint
	currentGroupIndex := getGroupIndex(hash, groupCount)
	for {
		ctrl := groupCtrl[currentGroupIndex]
		H2matches := set3ctlrMatchH2(ctrl, H2)
		if H2matches != 0 {
			slot := &(groupSlot[currentGroupIndex])
			for H2matches != 0 {
				// set s to the next match, i.e. the index of the next matching slot (starting from the LSB)
				s := bits.TrailingZeros64(H2matches) >> 3 // returns the number of consecutive zero bits starting from the least-significant bit (LSB), e.g., for b=0b0010_1000, it returns 3
				// clear the according bit in H2matches
				H2matches &= H2matches - 1
				if element == slot[s] {
					return true
				}
			}
		}
		// |key| is not in group |g|,
		// stop probing if we see an empty slot
		// Fast-path: only groups with at least one high bit can contain
		// Empty/Deleted control bytes. Fully occupied groups can skip
		// the Empty check entirely.
		if ctrl&set3hiBits != 0 && set3ctlrMatchEmpty(ctrl) != 0 {
			// there is an empty slot - the element, if it had been added, hat either
			// been found until now or it had been added in the next empty spot -
			// well, this is the next empty spot...
			return false
		}
		currentGroupIndex++ // carousel through all groups
		if currentGroupIndex == groupCount {
			currentGroupIndex = 0
		}
	}
}

// holdsNaN reports whether x contains a NaN anywhere — as a bare float, a
// complex part, a struct field or an array element. Every other component of
// a comparable value equals itself, so x != x is true exactly then.
//
// It decides which probe an operation takes. A set's equality differs from ==
// only for elements holding a NaN, so every other element is looked up by the
// plain probe loops, unchanged, and only a NaN takes findNaN. Keeping the NaN
// handling out of those loops is deliberate: an equality call inside them,
// even one that never runs, made the compiler spill the loop's registers on
// every H2 match, and rtcompare measured Contains 2.4% slower for uint64 and
// 6.8% slower for float64 that way.
func holdsNaN[T comparable](x T) bool {
	return x != x //nolint:gocritic // the self-comparison is the NaN test
}

// findNaN is the probe for an element that holds a NaN, which == cannot find.
// It walks the same probe sequence as Contains and compares with nanEqual, so
// that every NaN is one element, as the hash already treats it. Callers only
// reach it when nanEqual is non-nil and holdsNaN(element) is true.
//
// Returns the group and slot of the stored element, and whether there is one.
func (thisSet *Set3[T]) findNaN(element T, hash uint64) (group uint64, slot int, found bool) {
	H2 := hash & 0x0000_0000_0000_007f
	groupCtrl := thisSet.groupCtrl
	groupSlot := thisSet.groupSlot
	groupCount := uint64(len(groupCtrl))
	p := hashing.Noescape(unsafe.Pointer(&element)) //nolint:gosec
	g := getGroupIndex(hash, groupCount)
	for {
		ctrl := groupCtrl[g]
		for m := set3ctlrMatchH2(ctrl, H2); m != 0; m &= m - 1 {
			s := bits.TrailingZeros64(m) >> 3
			if thisSet.nanEqual(p, noescape(unsafe.Pointer(&groupSlot[g][s]))) { //nolint:gosec
				return g, s, true
			}
		}
		if set3ctlrMatchEmpty(ctrl) != 0 {
			return 0, 0, false
		}
		g++
		if g == groupCount {
			g = 0
		}
	}
}

func getGroupIndex(hash, groupCount uint64) uint64 {
	// no. 1: Original approach
	// H1 := (hash & 0xffff_ffff_ffff_ff80) >> 7
	// no. 2: adapt constant to use Lemire's fast alternative to the modulo reduction (see https://lemire.me/blog/2016/06/27/a-fast-alternative-to-the-modulo-reduction/)
	// H1 := (hash & 0x0000_007f_ffff_ff80) >> 7
	// no. 3: make sure not to loose entropy from the top 25 bits (in case of weak hash function)
	// H1 := (((hash >> 25) ^ hash) & 0x0000_007f_ffff_ff80) >> 7

	// Original approach (no. 1)
	// return H1 % groupCount

	// Lemire's fast alternative to the modulo reduction (no. 2)
	// return (H1 * groupCount) >> 32

	// no. 3b: same as no. 3

	// a := hash >> 32
	// b := hash >> 7
	// c := a ^ b
	// d := c & 0x0000_0000_ffff_ffff
	// e := d * groupCount
	// f := e >> 32
	// return f

	// in contradiction to the original abseil implementation, we do not mask the lower 7 bits away,
	// to use all entropy from the hash value
	hi, _ := bits.Mul64(hash, groupCount)
	// we only need the high 64 bits, which is equivalent to (hash * groupCount) >> 64
	return hi
}

/*
ContainsAll returns true if thisSet contains all elements from thatSet.

If thatSet is empty, ContainsAll returns true. If thatSet is nil, ContainsAll returns true.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	Empty := Empty[int]()
	b := set.ContainsAll(Empty) // b will be true
*/
func (thisSet *Set3[T]) ContainsAll(thatSet *Set3[T]) bool {
	if thisSet == thatSet {
		return true
	}
	if thatSet == nil {
		// nil is interpreted as empty set
		return true
	}
	if thisSet.Size() < thatSet.Size() {
		return false
	}
	for e := range thatSet.MutableRange() {
		if !thisSet.Contains(e) {
			return false
		}
	}
	return true
}

/*
ContainsAllOf returns true if thisSet contains all of the given argument values.

If the number of arguments is zero, ContainsAllOf returns true.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	b := set.ContainsAllOf(2,3,4) // b will be false
*/
func (thisSet *Set3[T]) ContainsAllOf(args ...T) bool {
	if args == nil {
		// nil is interpreted as empty set
		return true
	}
	for _, e := range args {
		if !thisSet.Contains(e) {
			return false
		}
	}
	return true
}

/*
ContainsAllFromArray returns true if thisSet contains all elements from the given data array.

If the length of data is zero, ContainsAllFromArray returns true. If data is nil, ContainsAllFromArray returns true.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	b := set.ContainsAllFromArray([]int{2,3,4}) // b will be false
*/
func (thisSet *Set3[T]) ContainsAllFromArray(data []T) bool {
	if data == nil {
		// nil is interpreted as empty set
		return true
	}
	for _, e := range data {
		if !thisSet.Contains(e) {
			return false
		}
	}
	return true
}

/*
Equals returns true if thisSet and thatSet have the same size and contain the same elements.

If thatSet is nil, Equals returns true if and only if thisSet is empty.

Example:

	set1 := Empty[int]()
	set2 := Empty[int]()
	b1 := set1.Equals(set2) // b1 will be true
	set1.Add(7)
	set2.Add(31)
	b2 := set1.Equals(set2) // b2 will be false
*/
func (thisSet *Set3[T]) Equals(thatSet *Set3[T]) bool {
	if thisSet == thatSet {
		return true
	}
	if thatSet == nil {
		// nil is interpreted as empty set
		return thisSet.Size() == 0
	}
	if thisSet.Size() != thatSet.Size() {
		return false
	}
	for elem := range thatSet.MutableRange() {
		if !thisSet.Contains(elem) {
			return false
		}
	}
	return true
}

/*
MutableRange iterates over all elements in thisSet.

Caution: Do not add or remove elements while iterating, not even the current one. Unlike a map, thisSet may move its elements when one is added or removed, so the loop can skip elements, repeat them, or yield values that are not in the set. To change thisSet during the iteration, choose [Set3.ImmutableRange].

Example:

	for elem := range set.MutableRange() {
		// do something with elem...
	}
*/
func (thisSet *Set3[T]) MutableRange() iter.Seq[T] {
	return func(yield func(T) bool) {
		for i, ctrl := range thisSet.groupCtrl {
			if ctrl&set3hiBits != set3hiBits { // not all empty or deleted
				slot := &(thisSet.groupSlot[i])
				elemMask := ^ctrl & set3hiBits
				for elemMask != 0 {
					s := bits.TrailingZeros64(elemMask) >> 3
					elemMask &= elemMask - 1
					if !yield(slot[s]) {
						return
					}
				}
			}
		}
	}
}

/*
ImmutableRange iterates over all elements in thisSet.

Makes an internal copy of the stored elements first, so you can add or remove elements to or from thisSet during the itration, for example. To avoid this extra copy, e.g., for performance reasons, choose [MutableRange].

Example:

	for elem := range set.ImmutableRange() {
		// do something with elem...
	}
*/
func (thisSet *Set3[T]) ImmutableRange() iter.Seq[T] {
	localCtrl := make([]uint64, len(thisSet.groupCtrl))
	localSlot := make([][set3groupSize]T, len(thisSet.groupSlot))
	copy(localCtrl, thisSet.groupCtrl)
	copy(localSlot, thisSet.groupSlot)
	return func(yield func(T) bool) {
		for i, ctrl := range localCtrl {
			if ctrl&set3hiBits != set3hiBits { // not all empty or deleted
				slot := &(localSlot[i])
				elemMask := ^ctrl & set3hiBits
				for elemMask != 0 {
					s := bits.TrailingZeros64(elemMask) >> 3
					elemMask &= elemMask - 1
					if !yield(slot[s]) {
						return
					}
				}
			}
		}
	}
}

/*
ToArray allocates an array of type T and adds all elements of thisSet to it. The order of the elements in the resulting array is arbitrary.

Example:

	set := Empty[int]()
	set.Add(7)
	set.Add(31)
	intArray := set.ToArray() // will be an []int of length 2 containing 7 and 31 in arbitrary order
*/
func (thisSet *Set3[T]) ToArray() []T {
	result := make([]T, thisSet.Size())
	i := 0
	for e := range thisSet.MutableRange() {
		result[i] = e
		i++
	}
	return result
}

// grow moves the table to the next size up.
//
// Add calls it when the live elements reach the limit, so the table really is
// out of room. Tombstones never cause growth; Remove keeps them bounded. See the
// note on the constants at the top of this file, and removeLeftTooManyTombstones.
//
// It is not part of Add's body. Add carries the probe loop and is far past the
// inliner's budget either way, but keeping this out of it still measurably
// shrinks it: 454 against 522 with the call written inline.
func (thisSet *Set3[T]) grow() {
	nextGroupCount := calcNextGroupCount(uint32(len(thisSet.groupCtrl))) //nolint:gosec
	thisSet.rehashToNumGroups(nextGroupCount)
}

/*
Add inserts the element into thisSet if it is not yet in thisSet.

Example:

	set := Empty[int]()
	set.Add(7)
*/
func (thisSet *Set3[T]) Add(element T) {
	if thisSet.live >= thisSet.elementLimit {
		thisSet.grow()
	}
	var hash uint64
	switch key := element; {
	case unsafe.Sizeof(key) == 8 && thisSet.wordKey:
		hash = hashWord(*(*uint64)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 8 && thisSet.floatKey:
		hash = hashWord(foldFloat64(*(*uint64)(unsafe.Pointer(&key))), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.wordKey:
		hash = hashHalfWord(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.floatKey:
		hash = hashFloat32(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == unsafe.Sizeof("") && thisSet.stringKey && isLongString(unsafe.Pointer(&key)): //nolint:gosec
		hash = hashing.HashLongString(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	default:
		hash = thisSet.hash(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	}
	if thisSet.nanEqual != nil && holdsNaN(element) {
		if _, _, found := thisSet.findNaN(element, hash); found {
			return
		}
		// Absent: the loop below cannot match an element holding a NaN, so it
		// does exactly what it does for any absent element and inserts it.
	}
	H2 := (hash & 0x0000_0000_0000_007f)
	groupCtrl := thisSet.groupCtrl
	groupSlot := thisSet.groupSlot
	groupCount := uint64(len(groupCtrl))
	_ = groupSlot[groupCount-1] // bounds-check elimination hint
	currentGroupIndex := getGroupIndex(hash, groupCount)
	firstDeletedGroup := uint64(0)
	firstDeletedSlot := 0
	hasFirstDeleted := false
	for {
		ctrl := groupCtrl[currentGroupIndex]
		H2matches := set3ctlrMatchH2(ctrl, H2)
		if H2matches != 0 {
			slot := &(groupSlot[currentGroupIndex])
			for H2matches != 0 {
				// set s to the next match, i.e. the index of the next matching slot (starting from the LSB)
				s := bits.TrailingZeros64(H2matches) >> 3 // returns the number of consecutive zero bits starting from the least-significant bit (LSB), e.g., for b=0b0010_1000, it returns 3
				// clear the according bit in H2matches
				H2matches &= H2matches - 1
				if element == slot[s] {
					// found - element already in thisSet, just return
					return
				}
			}
		}

		if !hasFirstDeleted {
			deletedMatches := set3ctlrMatchDeleted(ctrl)
			if deletedMatches != 0 {
				hasFirstDeleted = true
				firstDeletedGroup = currentGroupIndex
				firstDeletedSlot = bits.TrailingZeros64(deletedMatches) >> 3
			}
		}

		// element is not in group,
		// stop probing if we see an empty slot
		emptyMatches := set3ctlrMatchEmpty(ctrl)

		if emptyMatches != 0 {
			// empty spot -> element can't be in thisSet (see Contains) -> insert
			if hasFirstDeleted {
				ctrlDeleted := groupCtrl[firstDeletedGroup]
				groupCtrl[firstDeletedGroup] = setCTRLat(ctrlDeleted, H2, firstDeletedSlot)
				groupSlot[firstDeletedGroup][firstDeletedSlot] = element
				thisSet.dead--
				thisSet.live++
				return
			}

			// set s to the next match, i.e. the index of the next matching slot (starting from the LSB)
			s := bits.TrailingZeros64(emptyMatches) >> 3 // returns the number of consecutive zero bits starting from the least-significant bit (LSB), e.g., for b=0b0010_1000, it returns 3
			groupCtrl[currentGroupIndex] = setCTRLat(ctrl, H2, s)
			groupSlot[currentGroupIndex][s] = element
			thisSet.live++
			return
		}
		currentGroupIndex++ // carousel through all groups
		if currentGroupIndex == groupCount {
			currentGroupIndex = 0
		}
	}
}

/*
AddAll inserts all elements from thatSet that are not yet in thisSet into thisSet.

If thatSet is nil, nothing is added to thisSet.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set2 := Empty[int]()
	set2.Add(2)
	set2.Add(3)
	set1.AddAll(set2) // set1 will now contain 1, 2, 3
*/
func (thisSet *Set3[T]) AddAll(thatSet *Set3[T]) {
	if thatSet == nil || thatSet == thisSet {
		// Adding a set to itself changes nothing, but a full table would grow on
		// the first Add and pull the slots out from under the loop below.
		return
	}
	for e := range thatSet.MutableRange() {
		thisSet.Add(e)
	}
}

/*
AddAllOf inserts all parameter values that are not yet in thisSet into thisSet.

If the number of parameters is zero, nothing is added to thisSet.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.AddAllOf(2,3) // set will now contain 1, 2, 3
*/
func (thisSet *Set3[T]) AddAllOf(args ...T) {
	if args == nil {
		return
	}
	for _, e := range args {
		thisSet.Add(e)
	}
}

/*
AddAllFromArray inserts all elements from the given data array that are not yet in thisSet into thisSet.

If data is nil, nothing is added to thisSet.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.AddAllFromArray([]int{2,3}]) // set will now contain 1, 2, 3
*/
func (thisSet *Set3[T]) AddAllFromArray(data []T) {
	if data == nil {
		return
	}
	for _, e := range data {
		thisSet.Add(e)
	}
}

/*
Unite creates a new Set3 as a mathematical union of the elements from thisSet and thatSet.

If thatSet is nil, Unite returns a clone of thisSet.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set2 := Empty[int]()
	set2.Add(2)
	set2.Add(3)

	u := set1.Unite(set2) // set1 and set2 remain unchanged, u will contain 1, 2, 3
*/
func (thisSet *Set3[T]) Unite(thatSet *Set3[T]) *Set3[T] {
	if thatSet == nil {
		return thisSet.Clone()
	}
	potentialSize := thisSet.Size() + thatSet.Size()
	result := EmptyWithCapacity[T](potentialSize)
	for e := range thisSet.MutableRange() {
		result.Add(e)
	}
	for e := range thatSet.MutableRange() {
		result.Add(e)
	}
	return result
}

// Sets the byte at position pos in ctrl to val and returns the new ctrl value.
func setCTRLat(ctrl, val uint64, pos int) uint64 {
	shift := pos << 3                // *8
	ctrl &= ^(uint64(0xFF) << shift) // clear byte
	ctrl |= val << shift             // set byte to given value
	return ctrl
}

/*
Remove removes the given element from thisSet if it is in thisSet, returns whether or not the element was in thisSet.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Remove(2)	// nothing happens to set
	set.Remove(1)	// set will be empty
	set.Remove(0)	// set will still be empty
*/
func (thisSet *Set3[T]) Remove(element T) bool {
	var hash uint64
	switch key := element; {
	case unsafe.Sizeof(key) == 8 && thisSet.wordKey:
		hash = hashWord(*(*uint64)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 8 && thisSet.floatKey:
		hash = hashWord(foldFloat64(*(*uint64)(unsafe.Pointer(&key))), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.wordKey:
		hash = hashHalfWord(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == 4 && thisSet.floatKey:
		hash = hashFloat32(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
	case unsafe.Sizeof(key) == unsafe.Sizeof("") && thisSet.stringKey && isLongString(unsafe.Pointer(&key)): //nolint:gosec
		hash = hashing.HashLongString(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	default:
		hash = thisSet.hash(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
		element = key
	}
	if thisSet.nanEqual != nil && holdsNaN(element) {
		g, s, found := thisSet.findNaN(element, hash)
		if found {
			thisSet.removeAt(g, s)
		}
		return found
	}
	H2 := (hash & 0x0000_0000_0000_007f)
	groupCtrl := thisSet.groupCtrl
	groupSlot := thisSet.groupSlot
	groupCount := uint64(len(groupCtrl))
	_ = groupSlot[groupCount-1] // bounds-check elimination hint
	currentGroupIndex := getGroupIndex(hash, groupCount)
	for {
		ctrl := groupCtrl[currentGroupIndex]
		emptyMatches := set3ctlrMatchEmpty(ctrl)
		H2matches := set3ctlrMatchH2(ctrl, H2)
		if H2matches != 0 {
			slot := &(groupSlot[currentGroupIndex])
			for H2matches != 0 {
				// set s to the next match, i.e. the index of the next matching slot (starting from the LSB)
				s := bits.TrailingZeros64(H2matches) >> 3 // returns the number of consecutive zero bits starting from the least-significant bit (LSB), e.g., for b=0b0010_1000, it returns 3
				// clear the according bit in H2matches
				H2matches &= H2matches - 1
				if element == slot[s] {
					// Found. This is removeAt written out on purpose: as a call
					// here it cost Remove+Add 6.7% for uint64 (rtcompare), so
					// the plain probe keeps its own copy and only the NaN probe
					// calls removeAt. Change both or neither;
					// TestRemoveAtMatchesTheInlineRemoval holds them equal.
					//
					// optimization: if |m.ctrl[g]| contains any empty
					// metadata byte, we can actually delete |element|
					// rather than placing a tombstone.
					// Any probes into group |g| would already be terminated
					// by the existing empty slot. Therefore, reclaiming slot
					// |s| will not cause premature termination of probes into |g|.
					if emptyMatches != 0 {
						groupCtrl[currentGroupIndex] = setCTRLat(ctrl, set3Empty, s)
						thisSet.live--
					} else {
						groupCtrl[currentGroupIndex] = setCTRLat(ctrl, set3Deleted, s)
						thisSet.dead++
						thisSet.live--
						/*
							// unfortunately, the following would be an invalid optimization. The algorithm might stop searching for elements too early.
							// In cases where the elements with a matching H2 spill over in the next group, we need the tombstones.
							if group.ctrl == set3AllDeleted {
								group.ctrl = set3AllEmpty
								thisSet.dead -= set3groupSize
							}
						*/
					}
					var k T
					groupSlot[currentGroupIndex][s] = k
					if thisSet.removeLeftTooManyTombstones() {
						thisSet.compactInPlace()
					}
					return true
				}
			}
		}

		// |element| is not in group |g|,
		// stop probing if we see an empty slot
		if emptyMatches != 0 {
			// |element| absent
			return false
		}
		currentGroupIndex++ // linear probing
		if currentGroupIndex == groupCount {
			currentGroupIndex = 0
		}
	}
}

// removeAt clears the element in slot s of group g, which the caller has found
// to be the one to remove. Only the NaN probe in Remove calls it; the plain
// probe carries the same steps written out, because a call on that path cost
// Remove+Add 6.7% for uint64. TestRemoveAtMatchesTheInlineRemoval holds the
// two equal.
func (thisSet *Set3[T]) removeAt(g uint64, s int) {
	ctrl := thisSet.groupCtrl[g]
	// optimization: if the group contains any empty metadata byte, we can
	// actually delete the element rather than placing a tombstone. Any probes
	// into this group would already be terminated by the existing empty slot.
	// Therefore, reclaiming slot s will not cause premature termination of
	// probes into it.
	if set3ctlrMatchEmpty(ctrl) != 0 {
		thisSet.groupCtrl[g] = setCTRLat(ctrl, set3Empty, s)
		thisSet.live--
	} else {
		thisSet.groupCtrl[g] = setCTRLat(ctrl, set3Deleted, s)
		thisSet.dead++
		thisSet.live--
		/*
			// unfortunately, the following would be an invalid optimization. The algorithm might stop searching for elements too early.
			// In cases where the elements with a matching H2 spill over in the next group, we need the tombstones.
			if group.ctrl == set3AllDeleted {
				group.ctrl = set3AllEmpty
				thisSet.dead -= set3groupSize
			}
		*/
	}
	var k T
	thisSet.groupSlot[g][s] = k
	if thisSet.removeLeftTooManyTombstones() {
		thisSet.compactInPlace()
	}
}

// removeLeftTooManyTombstones reports whether the table now holds enough
// tombstones to be worth reclaiming.
//
// The check lives on the removal path rather than the insert path, and only in
// the branch that actually creates a tombstone. That is where the cost belongs:
// insertion is the common call, removal is rarer, and a removal that finds an
// empty slot in its group clears the slot outright and never gets here at all.
//
// Keeping tombstones under an eighth of the limit is also what lets Add ignore
// them when it decides whether to grow: live elements and tombstones together
// never use more than 1.125 times the limit, which leaves about a third of all
// slots empty.
func (thisSet *Set3[T]) removeLeftTooManyTombstones() bool {
	return uint64(thisSet.dead)*growthDenominator >= uint64(thisSet.elementLimit)*(growthDenominator-growthNumerator)
}

/*
RemoveAll removes all elements from thisSet that are in thatSet.

If thatSet is nil, nothing happens.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := Empty[int]()
	set2.Add(3)
	set2.Add(4)
	set1.RemoveAll(set2) // set1 will now contain 1, 2
*/
func (thisSet *Set3[T]) RemoveAll(thatSet *Set3[T]) {
	if thatSet == nil {
		return
	}
	if thatSet == thisSet {
		// Remove may move elements to reclaim tombstones, and the loop below
		// would then miss some of them.
		thisSet.Clear()
		return
	}
	for e := range thatSet.MutableRange() {
		thisSet.Remove(e)
	}
}

/*
RemoveAllOf removes all elements from thisSet that are passed as arguments.

If no arguments are passed, nothing happens.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	set.RemoveAllOf(3,4) // set will now contain 1, 2
*/
func (thisSet *Set3[T]) RemoveAllOf(args ...T) {
	if args == nil {
		return
	}
	for _, e := range args {
		thisSet.Remove(e)
	}
}

/*
RemoveAllFromArray removes all elements from thisSet that are in the data array.

If data is nil, nothing happens.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	set.RemoveAllFromArray([]int{3,4}]) // set will now contain 1, 2
*/
func (thisSet *Set3[T]) RemoveAllFromArray(data []T) {
	if data == nil {
		return
	}
	for _, e := range data {
		thisSet.Remove(e)
	}
}

/*
Subtract creates a new Set3 as a mathematical difference between thisSet and thatSet. The result is a new Set3 that contains elements that are in thisSet but not in thatSet.

If thatSet is nil, Subtract returns a clone of thisSet.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := Empty[int]()
	set2.Add(3)
	set2.Add(4)
	d := set1.Subtract(set2) // set1 and set2 are not altered, d will contain 1, 2
*/
func (thisSet *Set3[T]) Subtract(thatSet *Set3[T]) *Set3[T] {
	if thatSet == nil {
		return thisSet.Clone()
	}
	potentialSize := thisSet.Size()
	result := EmptyWithCapacity[T](potentialSize)
	for e := range thisSet.MutableRange() {
		if !thatSet.Contains(e) {
			result.Add(e)
		}
	}
	return result
}

/*
Clear removes all elements from thisSet. Please note that the backing data structure is not resized,
so after Clear no memory is freed. If you want to free memory, create a new Set3 via [Empty] or
[EmptyWithCapacity].

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Clear()  // set will be empty, Count() will return 0
*/
func (thisSet *Set3[T]) Clear() {
	var k T
	for grpidx := range len(thisSet.groupCtrl) {
		thisSet.groupCtrl[grpidx] = set3AllEmpty
		// make sure to clear all slots to avoid memory leaks in case T contains pointers
		for j := range set3groupSize {
			thisSet.groupSlot[grpidx][j] = k
		}
	}
	thisSet.live, thisSet.dead = 0, 0
}

/*
Intersect creates a new Set3 as a mathematical intersection between this and that. The result is a new Set3 that contains elements that are in both sets.

If thatSet is nil, Intersect returns an empty Set3.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := Empty[int]()
	set2.Add(3)
	set2.Add(4)
	intersect := set1.Intersect(set2) // set1 and set2 are not altered, intersect will contain 3
*/
func (thisSet *Set3[T]) Intersect(thatSet *Set3[T]) *Set3[T] {
	if thatSet == nil {
		return Empty[T]()
	}

	var smallerSet *Set3[T]
	var biggerSet *Set3[T]

	if thisSet.Size() < thatSet.Size() {
		smallerSet = thisSet
		biggerSet = thatSet
	} else {
		smallerSet = thatSet
		biggerSet = thisSet
	}

	potentialSize := smallerSet.Size()
	result := EmptyWithCapacity[T](potentialSize)
	for e := range smallerSet.ImmutableRange() {
		if biggerSet.Contains(e) {
			result.Add(e)
		}
	}
	return result
}

/*
IntersectWithArray creates a new Set3 as a mathematical intersection between thisSet and the elements of the data array. The result is a new Set3.

If data is nil, IntersectWithArray returns an empty Set3.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	intersect := set.IntersectWithArray([]int{3,4}]) // set1 and set2 are not altered, intersect will contain 3
*/
func (thisSet *Set3[T]) IntersectWithArray(data []T) *Set3[T] {
	if data == nil {
		return Empty[T]()
	}

	var potentialSize uint32

	if thisSet.Size() < uint32(len(data)) { //nolint:gosec
		potentialSize = thisSet.Size()
	} else {
		potentialSize = uint32(len(data)) //nolint:gosec
	}

	result := EmptyWithCapacity[T](potentialSize)
	for _, e := range data {
		if thisSet.Contains(e) {
			result.Add(e)
		}
	}
	return result
}

/*
ContainsAny checks if thisSet contains any element that is also present in thatSet. This function also provides a quick way to check if two Set3 are disjoint (i.e. !ContainsAny).

Returns false if thatSet is nil.

Example:

	set1 := Empty[int]()
	set1.Add(1)
	set1.Add(2)
	set1.Add(3)
	set2 := Empty[int]()
	set2.Add(0)
	set2.Add(1)
	b := set1.ContainsAny(set2) // b will be true
*/
func (thisSet *Set3[T]) ContainsAny(thatSet *Set3[T]) bool {
	if thatSet == nil {
		return false
	}

	var smallerSet *Set3[T]
	var biggerSet *Set3[T]

	if thisSet.Size() < thatSet.Size() {
		smallerSet = thisSet
		biggerSet = thatSet
	} else {
		smallerSet = thatSet
		biggerSet = thisSet
	}

	for e := range smallerSet.ImmutableRange() {
		if biggerSet.Contains(e) {
			return true
		}
	}
	return false
}

/*
ContainsAnyOf checks if thisSet contains any of the given argument values.

Returns false if the number of arguments is zero.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	b := set1.ContainsAnyOf(4, 5, 6) // b will be false
*/
func (thisSet *Set3[T]) ContainsAnyOf(args ...T) bool {
	if args == nil {
		return false
	}
	for _, d := range args {
		if thisSet.Contains(d) {
			return true
		}
	}
	return false
}

/*
ContainsAnyFromArray checks if thisSet contains any element from the given data array.

Returns false if data is nil.

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	b := set1.ContainsAnyFromArray([]int{4, 5, 6}) // b will be false
*/
func (thisSet *Set3[T]) ContainsAnyFromArray(data []T) bool {
	if data == nil {
		return false
	}
	for _, d := range data {
		if thisSet.Contains(d) {
			return true
		}
	}
	return false
}

/*
Size returns the number of elements in thisSet.

Example:

	set := Empty[int]()
	set.Add(7)
	set.Add(8)
	set.Add(9)
	c := set.Size()   // c will be 3
*/
func (thisSet *Set3[T]) Size() uint32 {
	return thisSet.live
}

func calcNextGroupCount(currentGroupCount uint32) uint32 {
	n := uint32(max(math.Ceil(float64(currentGroupCount)*3.0/2.0), 2))
	return groupCountFor(n)
}

/*
Rehash reorganizes the backend of thisSet for optimal space efficiency: This call rehashes thisSet to a size matching its current element count.

Example:

	set := Empty[int](1_000_000) // allocates a big hashset
	set.Add(1)
	set.Add(2)
	set.Add(3)
	set.Rehash() // saves memory consumed by set
*/
func (thisSet *Set3[T]) Rehash() {
	thisSet.rehashToNumGroups(groupCountFor(calcReqNrOfGroups(thisSet.Size())))
}

/*
RehashToCapacity reorganizes the backend of thisSet: RehashToCapacity redistributes the elements of thisSet onto a new hashset in its backend, e.g., to ensure faster element access.

If newSize is smaller than the current number of elements in thisSet, this function does nothing. If newSize is equal to the current number of elements in thisSet, this function does the same as [Rehash].

Example:

	set := Empty[int]()
	set.Add(1)
	set.Add(2)
	set.Add(3)
	set.RehashToCapacity(1000) // ensures that you can add at least 997 more elements to set without rehashing
*/
func (thisSet *Set3[T]) RehashToCapacity(newCapacity uint32) {
	if newCapacity < thisSet.Size() {
		return
	}
	thisSet.rehashToNumGroups(groupCountFor(calcReqNrOfGroups(newCapacity)))
}

func (thisSet *Set3[T]) rehashToNumGroups(newNumGroups uint32) {
	oldNumGroups := len(thisSet.groupCtrl)
	oldGroupCtrl := thisSet.groupCtrl
	oldGroupSlot := thisSet.groupSlot

	thisSet.seed = randomSeed() // new seed to break up the collision pattern that triggered this rehash
	thisSet.groupCtrl = make([]uint64, newNumGroups)
	thisSet.groupSlot = make([][set3groupSize]T, newNumGroups)
	thisSet.elementLimit = elementLimitFor(newNumGroups)
	thisSet.live, thisSet.dead = 0, 0
	for i := range newNumGroups {
		thisSet.groupCtrl[i] = set3AllEmpty
	}
	grpCnt := uint64(newNumGroups)
	newGroupCtrl := thisSet.groupCtrl
	newGroupSlot := thisSet.groupSlot
	for oldGroupIndex := 0; oldGroupIndex < oldNumGroups; oldGroupIndex++ {
		ctrl := oldGroupCtrl[oldGroupIndex]
		if ctrl&set3hiBits == set3hiBits { // all positions empty or deleted
			continue
		}
		elemMask := ^ctrl & set3hiBits
		for elemMask != 0 {
			s := bits.TrailingZeros64(elemMask) >> 3
			elemMask &= elemMask - 1
			elementToAdd := oldGroupSlot[oldGroupIndex][s]

			// inlined and optimized Add implementation instead of Set3.Add(oldGroup.slot[s])
			var hash uint64
			switch key := elementToAdd; {
			case unsafe.Sizeof(key) == 8 && thisSet.wordKey:
				hash = hashWord(*(*uint64)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
			case unsafe.Sizeof(key) == 8 && thisSet.floatKey:
				hash = hashWord(foldFloat64(*(*uint64)(unsafe.Pointer(&key))), thisSet.seed) //nolint:gosec
			case unsafe.Sizeof(key) == 4 && thisSet.wordKey:
				hash = hashHalfWord(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
			case unsafe.Sizeof(key) == 4 && thisSet.floatKey:
				hash = hashFloat32(*(*uint32)(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
			case unsafe.Sizeof(key) == unsafe.Sizeof("") && thisSet.stringKey && isLongString(unsafe.Pointer(&key)): //nolint:gosec
				hash = hashing.HashLongString(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
				elementToAdd = key
			default:
				hash = thisSet.hash(noescape(unsafe.Pointer(&key)), thisSet.seed) //nolint:gosec
				elementToAdd = key
			}
			H2 := (hash & 0x0000_0000_0000_007f)
			grpIdx := getGroupIndex(hash, uint64(newNumGroups))
			for {
				// optimization: as the element comes from a set, we know it cannot already be
				// in thisSet, so skip searching for the hashcode and start searching for
				// an empty slot immediately
				matches := set3ctlrMatchEmpty(newGroupCtrl[grpIdx])
				if matches != 0 {
					// empty spot -> element can't be in Set3 (see Contains) -> insert
					slot := bits.TrailingZeros64(matches) >> 3
					newGroupCtrl[grpIdx] = setCTRLat(newGroupCtrl[grpIdx], H2, slot)
					newGroupSlot[grpIdx][slot] = elementToAdd
					thisSet.live++
					break
				}
				grpIdx++ // carousel through all groups
				if grpIdx == grpCnt {
					grpIdx = 0
				}
			}
		}
	}
}
