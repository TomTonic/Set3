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

// Package setcompare compares Set3[T] against Go's native map[T]struct{} on
// runtime and on memory, and writes the result as CSV for the charts in the
// top-level README.
//
// # What makes this different from setbench
//
// [setbench] began by measuring each implementation on its own and printing the
// numbers; its historical series still do. This package asks the harder question — is the difference real on this
// machine, right now — and answers it with the full rtcompare protocol
// (see https://github.com/TomTonic/rtcompare/blob/main/HOWTO.md):
//
//  1. Batches are sized so the system clock contributes at most a fixed share
//     of error, and that size is then held fixed for everything that follows.
//  2. Each candidate is run against *itself*, repeatedly, to find out what this
//     machine reports as a difference when there provably is none. That is the
//     noise floor, and every result is read against it.
//  3. The two candidates are measured interleaved (ABBA), never one after the
//     other.
//  4. Each series is tested for a trend across the run, which the bootstrap
//     cannot see because it discards the order the samples arrived in.
//  5. Correlated samples are resampled in blocks instead of one at a time.
//  6. The reported difference carries a confidence interval, and a result that
//     does not clear both zero and the noise floor is reported as unresolved.
//  7. All of that happens in several processes, each with a fresh heap layout,
//     its own shuffled cell order and an alternating build order, and the
//     processes are pooled. One process is one observation of where its memory
//     happened to lie, and its interval is several times too narrow for the
//     tens of megabytes the large cells hold; only the scatter between
//     processes shows how much of a difference survives a fresh start. See
//     [RuntimeSuite] and [PoolRuntime].
//
// A number from here therefore comes with the evidence for it. "Set3 is 12%
// faster" is written down as "12%, 95% CI [9%, 15%], noise floor 0.4%,
// resolved", and when the machine misbehaved the row says so instead of
// quietly reporting the noise.
//
// # What is measured
//
// Fourteen workloads, weighted by what programs do with sets. The five common
// uses — probing a set built from the smaller side of a join, deduplicating a
// stream, filling a set to hand it on, and two membership filters — run for
// integers, strings and structs alike at nine sizes from five elements to two
// million (the join up to a third of a million). The others isolate one cost or
// stand for a rarer use and run at a few sizes; the three that keep replacing
// elements are the edge case and run at two. The sizes are chosen so that they do
// not all meet the native map at the same point of its growth cycle. See
// [Workloads] for the list and the reasons.
//
// Memory is a separate pass: the retained heap of a populated container, measured
// after a full collection, across four fill histories.
//
// # Running it
//
//	go test -tags set3lab -run TestCompareSuite -timeout 0 ./lab/setcompare
//
// The default run, six processes one after another, takes several hours —
// see lab/README.md — and writes
// lab/results/setcompare/*.csv. Everything is configurable through SET3_CMP_*
// environment variables, see [Config]. Feed the CSVs to lab/cmd/setchart to
// get the SVGs the README embeds.
//
// This package is behind the set3lab build tag; see lab/README.md.
package setcompare
