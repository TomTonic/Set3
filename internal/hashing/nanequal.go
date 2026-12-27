package hashing

import (
	"reflect"
	"sync"
	"unsafe"
)

// EqualFunction reports whether the values at a and b are equal. Like a
// [HashFunction] it treats the memory at both pointers as values of one
// concrete type, and it must not retain either pointer.
type EqualFunction func(a, b unsafe.Pointer) bool

// nanEqualCache caches GenerateNaNEqualFunction results by reflect.Type, nil
// included: most types have no float in them, and that answer is worth keeping
// as much as a generated function is.
var nanEqualCache sync.Map // map[reflect.Type]EqualFunction

// MakeNaNEqual returns the equality a set needs on top of == for element type K,
// or nil when == is already enough.
//
// Go's == says NaN != NaN, so a set relying on it alone could never find a NaN
// it holds: every Add(NaN) would store another copy, and since every NaN hashes
// alike all of them would pile into one probe chain. The hashers in this package
// already treat all NaNs as one value — they canonicalize NaN, and -0 with +0,
// before mixing. The function returned here completes that on the equality
// side: it reports two values equal when == does, or when they differ only in
// float components that are both NaN, wherever those floats sit in the value.
//
// K is the element type. The result is nil for every type without a float or
// complex component, and also for interface types and types the hash generator
// does not handle (structs with interface fields): those are hashed by
// [HashFallbackMaphash], which hashes a NaN randomly, so equality alone could
// not make such a NaN findable.
//
// Use it next to [MakeRuntimeHasher] when building a set, and call it only
// after == has failed. That keeps it off the path of every successful lookup;
// it runs on a false H2 match or on a NaN, nothing else.
func MakeNaNEqual[K comparable]() EqualFunction {
	var zero K
	t := reflect.TypeOf(zero)
	if t == nil {
		return nil
	}
	return GenerateNaNEqualFunction(t)
}

// GenerateNaNEqualFunction returns a NaN-aware equality for values of type t,
// or nil when t holds no float or complex component or cannot be analysed.
//
// t is any comparable type; nil yields nil. The analysis is the hash
// generator's own: t is flattened into the same leaf operations that hashing
// it uses, so padding and blank fields are ignored by both alike, and every
// float the hash canonicalizes is compared NaN-aware here.
//
// Returns a function reporting a == b under the rule that two NaNs are equal;
// all other comparisons, -0 == +0 included, are exactly Go's. Results are
// cached per type, so calling this again for the same type is cheap.
//
// [MakeNaNEqual] is the typed entry point and the one a set should use; this
// one exists for callers that hold a reflect.Type, such as tests walking many
// types.
func GenerateNaNEqualFunction(t reflect.Type) EqualFunction {
	if t == nil {
		return nil
	}
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.String, reflect.Pointer, reflect.UnsafePointer, reflect.Chan:
		return nil // no float in there; every new set asks, and this is quicker than the cache
	}
	if v, ok := nanEqualCache.Load(t); ok {
		return v.(EqualFunction)
	}
	fn := buildNaNEqual(t)
	nanEqualCache.Store(t, fn)
	return fn
}

// buildNaNEqual is the uncached core of GenerateNaNEqualFunction.
func buildNaNEqual(t reflect.Type) EqualFunction {
	ops := flattenTypeOps(t, 0)
	if ops == nil || !hasFloatOp(ops) {
		return nil
	}
	ops = mergeByteBlocks(ops)
	if len(ops) == 1 {
		// A bare float or complex, or a struct holding just one. The common
		// case gets a function without a loop.
		return singleNaNEqual(ops[0])
	}
	return func(a, b unsafe.Pointer) bool {
		for _, op := range ops {
			if !opEqual(op, a, b) {
				return false
			}
		}
		return true
	}
}

// hasFloatOp reports whether any op is a float or complex component, i.e.
// whether == alone can disagree with the hash about equality.
func hasFloatOp(ops []microOp) bool {
	for _, op := range ops {
		switch op.kind {
		case opFloat32, opFloat64, opComplex64, opComplex128:
			return true
		}
	}
	return false
}

// singleNaNEqual specializes a one-op plan, so that a set of float64 does not
// pay for the generic loop.
func singleNaNEqual(op microOp) EqualFunction {
	off := op.offset
	switch op.kind {
	case opFloat32:
		return func(a, b unsafe.Pointer) bool {
			return eqF32(*(*float32)(unsafe.Add(a, off)), *(*float32)(unsafe.Add(b, off))) //nolint:gosec
		}
	case opFloat64:
		return func(a, b unsafe.Pointer) bool {
			return eqF64(*(*float64)(unsafe.Add(a, off)), *(*float64)(unsafe.Add(b, off))) //nolint:gosec
		}
	case opComplex64:
		return func(a, b unsafe.Pointer) bool {
			x, y := *(*complex64)(unsafe.Add(a, off)), *(*complex64)(unsafe.Add(b, off)) //nolint:gosec
			return eqF32(real(x), real(y)) && eqF32(imag(x), imag(y))
		}
	default: // opComplex128; hasFloatOp guarantees one of the four
		return func(a, b unsafe.Pointer) bool {
			x, y := *(*complex128)(unsafe.Add(a, off)), *(*complex128)(unsafe.Add(b, off)) //nolint:gosec
			return eqF64(real(x), real(y)) && eqF64(imag(x), imag(y))
		}
	}
}

// opEqual compares one leaf operation's part of two values. Byte blocks hold
// only fields whose equality is bit equality — integers, bools, pointers —
// and never padding, because the flattening never emits it.
func opEqual(op microOp, a, b unsafe.Pointer) bool {
	pa, pb := unsafe.Add(a, op.offset), unsafe.Add(b, op.offset) //nolint:gosec
	switch op.kind {
	case opFloat32:
		return eqF32(*(*float32)(pa), *(*float32)(pb))
	case opFloat64:
		return eqF64(*(*float64)(pa), *(*float64)(pb))
	case opComplex64:
		x, y := *(*complex64)(pa), *(*complex64)(pb)
		return eqF32(real(x), real(y)) && eqF32(imag(x), imag(y))
	case opComplex128:
		x, y := *(*complex128)(pa), *(*complex128)(pb)
		return eqF64(real(x), real(y)) && eqF64(imag(x), imag(y))
	case opString:
		return *(*string)(pa) == *(*string)(pb)
	default: // opByteBlock
		return unsafe.String((*byte)(pa), op.size) == unsafe.String((*byte)(pb), op.size) //nolint:gosec
	}
}

// eqF32 and eqF64 are == with NaN equal to NaN.
func eqF32(x, y float32) bool { return x == y || (x != x && y != y) }

func eqF64(x, y float64) bool { return x == y || (x != x && y != y) }
