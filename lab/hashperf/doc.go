//go:build set3lab

// Package hashperf compares hash function implementations by runtime.
//
// Every comparison goes through lab/measure: rtcompare's Compare, repeated in
// several processes by its multiproc package and pooled, so that a difference
// has to survive a fresh heap layout before it counts. primitives_test.go
// holds the integer hashes, in throughput and in latency; lanes_test.go the
// byte hashes for strings and fixed-size blocks against the serial routines
// they replaced. Like everything that measures, they skip themselves under
// coverage instrumentation, whose counters in the hot loops can invert the
// small differences being measured.
//
// This package is behind the set3lab build tag; see lab/README.md.
package hashperf
