package hashing

import (
	"hash/maphash"
	"unsafe"
)

// HashBytesBlock hashes a byte slice.
//
// It is the variable-length entry point into [wyBlock], the wyhash-derived body
// ported from the Go runtime's own map hasher. See wybytes.go for the
// provenance and for what was specialized.
//
// The hash depends on the platform's endianness — it is a hash table's hash,
// not a wire format — and it is deterministic: the same bytes and the same seed
// always give the same value.
func HashBytesBlock(seed uint64, b []byte) uint64 {
	if len(b) == 0 {
		return wyBlock(nil, 0, seed)
	}
	return wyBlock(unsafe.Pointer(&b[0]), len(b), seed) //nolint:gosec
}

// HashAsByteArray handles fixed-size raw-byte-eligible values (for example
// [N]byte or structs with byte-stable equality semantics) by viewing their
// memory as a []byte slice and hashing it directly. Hot fixed sizes are
// dispatched to straight-line helpers; all other sizes fall back to the
// generic byte-block hasher. It works for N==0 as unsafe.Slice with length 0
// is valid.
func HashAsByteArray[K comparable](p unsafe.Pointer, seed uint64) uint64 {
	// Safely view the array memory as a byte slice using unsafe.Slice.
	// The size in bytes of array type K equals the number of uint8 elements
	// since element size is 1. Audited: size calculation is safe.
	size := int(unsafe.Sizeof(*(*K)(p))) //nolint:gosec
	if specialized := fixedSizeByteBlockHasher(size); specialized != nil {
		return specialized(p, seed)
	}
	// Straight into the shared body rather than through HashBytesBlock, which
	// would take a slice header apart again to recover the pointer this
	// function already holds. It is one step fewer, not a speed-up: measured on
	// a nine-byte struct the difference was 6.13 ns against 6.25, inside the
	// noise, in a single-process measurement. What that size actually pays for is an extra layer of indirect
	// call, because a type that is not raw-block eligible goes through the
	// generated closure as well.
	return wyBlock(p, size, seed)
}

// HashString hashes a Go string by reading its bytes directly through pointer
// arithmetic, avoiding slice creation.
//
// A string and a byte slice holding the same bytes hash to the same value: the
// body is that of wyBlock, where it is explained, repeated here because a set
// of strings reaches this function through a pointer and a second call would cost
// it 8 % of a lookup. Change both or neither; TestStringAndByteSliceAgree fails
// otherwise.
func HashString(p unsafe.Pointer, seed uint64) uint64 {
	str := *(*string)(p)
	s := len(str)
	p = unsafe.Pointer(unsafe.StringData(str)) //nolint:gosec
	k0, k1 := seed^P0, seed^P1
	if s <= 16 {
		var a, b uint64
		switch {
		case s >= 8:
			a, b = read8(p, 0), read8(p, s-8)
		case s >= 4:
			a, b = read4(p, 0), read4(p, s-4)
		case s > 0:
			a = read3(p, s)
		default:
			return k0
		}
		return wyFinal(a, b, s, k1, k0)
	}
	if s <= 48 {
		h := Mix(read8(p, 0)^k1, read8(p, 8)^k0) ^ Mix(read8(p, s-16)^laneKey2(seed), read8(p, s-8)^k0)
		if s > 32 {
			h ^= Mix(read8(p, 16)^laneKey3(seed), read8(p, 24)^k0)
		}
		return Mix(M5^uint64(s), h) //nolint:gosec
	}
	l, s1, s2 := s, k0, k0
	for ; l > 48; l -= 48 {
		k0 = Mix(read8(p, 0)^k1, read8(p, 8)^k0)
		s1 = Mix(read8(p, 16)^laneKey2(seed), read8(p, 24)^s1)
		s2 = Mix(read8(p, 32)^laneKey3(seed), read8(p, 40)^s2)
		p = unsafe.Add(p, 48) //nolint:gosec
	}
	k0 ^= s1 ^ s2
	for ; l > 16; l -= 16 {
		k0 = Mix(read8(p, 0)^k1, read8(p, 8)^k0)
		p = unsafe.Add(p, 16) //nolint:gosec
	}
	return wyFinal(read8(p, l-16), read8(p, l-8), s, k1, k0)
}

// HashLongString hashes a Go string with hash/maphash, which uses the AES
// instructions of the processor where there are any.
//
// p must point to a string; seed selects the hash as for every [HashFunction].
//
// Returns a hash that differs from [HashString]'s for the same string and
// seed, and that changes from one start of the program to the next. There is no
// error case.
//
// Use it for strings longer than about 128 bytes, where it overtakes
// HashString: by about a quarter of a lookup at 256 bytes on an Apple M1 Pro. A
// caller that uses both must decide by the length alone, so that equal strings
// get equal hashes. Decide before the call, as package set3 does: were
// HashString to call this function, every short string would pay for it.
func HashLongString(p unsafe.Pointer, seed uint64) uint64 {
	// maphash.String would cut the string into pieces of 128 bytes, which is
	// slower than HashString; Comparable hands it over whole.
	return maphash.Comparable(SeedToMaphashSeed(seed), *(*string)(p))
}

// HashFallbackMaphash is the generic fallback hasher which uses stdlib
// `hash/maphash` to hash arbitrary comparable types by calling
// `maphash.Comparable`. This is slower than the specialized routines but
// works for any K, including interface types whose dynamic type is only
// known per value.
//
// It panics if K is an interface type holding a value that is not
// comparable, which mirrors the behaviour of == on such a value.
func HashFallbackMaphash[K comparable](p unsafe.Pointer, seed uint64) uint64 {
	// Safely dereference the comparable type K from the pointer.
	// Audited: p points to a valid K instance.
	k := *(*K)(p) //nolint:gosec
	return maphash.Comparable(SeedToMaphashSeed(seed), k)
}

// SeedToMaphashSeed derives a deterministic maphash.Seed from a
// uint64 seed. This performs an unsafe copy of the 8 bytes into the
// maphash.Seed value; that relies on the concrete layout of Seed and
// is pragmatic but not guaranteed by the language spec.
func SeedToMaphashSeed(seed uint64) maphash.Seed {
	// Derive maphash.Seed deterministically from the provided uint64 seed
	// by copying the 8 bytes into the Seed value. We avoid calling
	// maphash.MakeSeed() here so that a seed value of 0 remains
	// deterministic (useful for reproducible tests and deterministic
	// behavior across runs).
	// Ensure we never produce the all-zero Seed value, which the
	// stdlib treats as uninitialized. For a uint64 input of 0 we map it
	// to a fixed non-zero constant so behavior remains deterministic.
	if seed == 0 {
		seed = 0x9E3779B97F4A7C15
	}
	// Copy 8 bytes from the uint64 seed into maphash.Seed.
	// Audited: seed and Seed layout are well-understood; unsafe copy is safe.
	var sd maphash.Seed
	p := unsafe.Pointer(&sd)                   //nolint:gosec
	buf := (*[8]byte)(p)                       //nolint:gosec
	*(*uint64)(unsafe.Pointer(&buf[0])) = seed //nolint:gosec // for a hashset the byte order does not matter
	return sd
}
