// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef __HIP_DEVICE_H__
#define __HIP_DEVICE_H__

#include <vx_spawn2.h>

template <typename T>
__attribute__((always_inline))
inline T atomicAdd(T* address, T val) {
  return __atomic_fetch_add(address, val, __ATOMIC_SEQ_CST);
}

#endif // __HIP_DEVICE_H__
