//go:build set3lab

// Package setbench holds the older measurements of Set3 against Go's native
// map[T]struct{}: lookup and insert/delete comparisons over five key routes
// and a lookup sweep over sizes, all measured with rtcompare across processes
// through lab/measure; the historical fill and lookup series behind the older
// charts (see setvsmap_test.go for why they are not comparisons); the memory
// footprint survey; and a randomised operation mix used for CPU profiling.
//
// Runtimes are measured in minutes, so most entry points skip themselves
// unless explicitly unskipped or run without -short. nativemap.go exists only
// to give the native map the same call shape as Set3, so both sides of a
// comparison pay for one non-inlined call.
//
// This package is behind the set3lab build tag; see lab/README.md.
package setbench
