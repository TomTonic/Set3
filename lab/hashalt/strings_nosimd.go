//go:build set3lab && !(goexperiment.simd && arm64)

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

import "github.com/TomTonic/Set3/internal/hashing"

// SIMDString returns nil: StringSIMD needs a build with GOEXPERIMENT=simd for
// arm64.
func SIMDString() hashing.HashFunction { return nil }
