# Sim

Sim runs batches of 3D material worlds in C++20 and CUDA.
An agent reads the current state and chooses [physical actions](docs/reference/agent-interface.md).
Sim applies the actions, advances the world, and writes only the new state.

## Build and test

Use CMake 3.24 or later and a C++20 compiler. The CPU build uses OpenMP when available.

```bash
scripts/build_cpp.sh
scripts/check_install.sh cpp
```

The second command installs Sim in `build/cpp/install` and tests a separate C++ application.

## Run a world

This C++ example runs four agents in each of two worlds.
Each living agent moves forward while it has energy.
Replace that rule with any controller that reads the state and writes commands.

Save this program as `main.cpp`.

```cpp
#include <iostream>
#include <utility>
#include <vector>

#include "agents/environment.h"

int main() {
  const sim::Environment env{sim::make_grid(32, 16, 32, 2), 4};
  std::vector<std::byte> a(sim::state_bytes(env)), b(a.size());
  std::vector<std::byte> work(sim::environment_bytes(env));
  auto current = sim::bind_state(env, a);
  auto next = sim::bind_state(env, b);
  const size_t count = static_cast<size_t>(env.grid.worlds) * env.agents;
  std::vector<float> motion(count * sim::kMotionWidth);
  std::vector<uint8_t> interaction(count, static_cast<uint8_t>(sim::Interaction::None));
  std::vector<float> signal(count * env.body.signal_width());
  const sim::Actions actions{motion, interaction, signal};

  sim::reset(env, current, {.first_seed = 42}, work);
  for (int turn = 0; turn < 16; ++turn) {
    const auto state = current.read();
    for (size_t i = 0; i < count; ++i) {
      const bool move = state.bodies.alive[i] && state.bodies.energy[i] > 0.f;
      motion[i * sim::kMotionWidth + sim::kForward] = move ? 1.f : 0.f;
    }
    sim::step(env, state, actions, next, 4, work);
    std::swap(current, next);
  }
  std::cout << current.tick[0] << " " << current.bodies.energy[0] << '\n';
}
```

Use this `CMakeLists.txt` in the application directory.

```cmake
cmake_minimum_required(VERSION 3.24)
project(agents LANGUAGES CXX)
find_package(sim CONFIG REQUIRED)
add_executable(agents main.cpp)
target_link_libraries(agents PRIVATE sim::sim)
```

Set `CMAKE_PREFIX_PATH` to the install directory when you configure the application.

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/sim/build/cpp/install
cmake --build build
./build/agents
```

You can also use `add_subdirectory(path/to/sim)` in place of `find_package`.
For physics without agents, use [worlds and schedules](docs/reference/material-physics.md).

## Generate terrain

Use the same `CMakeLists.txt` with this `main.cpp` to generate the default `ecosystem` on the CPU.
The program prints one possible starting position in `x y z` order.

```cpp
#include <iostream>
#include <span>

#include "worlds/generation.h"

int main() {
  const auto grid = sim::make_grid(32, 16, 32);
  sim::Worlds host(grid, 42);
  sim::generate_world(grid, host.cells(), 42);
  const auto sites = sim::safe_spawn_spots(grid, std::span(host.cells().material, grid.n));
  const auto [x, y, z] = sim::choose_spawns(sites, 1).front();
  std::cout << x << ' ' << y << ' ' << z << '\n';
}
```

To grow food near shallow pools, pass `{.preset = "groves"}` as the fourth argument to `sim::generate_world`.
Use `"valleys"` or `"washes"` to compare different soils on the same terrain.
Use `sim::sample_spawns(sites, 2, 42)` for two distinct random starts from the same list.
For a larger world with [seasonal daylight](docs/reference/material-physics.md#seasonal-daylight),
use `sim::Environment env{.grid = sim::make_grid(64, 16, 64), .agents = 2, .season_ticks = 960};`.
This gives one year every 960 physics ticks. The default of zero keeps daylight constant.

For custom terrain, replace the lines from `sim::generate_world` through `sim::choose_spawns` with this code.
The `blank` preset gives you air inside a bedrock shell.
The callback adds a rock at `y = 1` and sets the starting position at `y = 2`.

```cpp
  const auto build = [](sim::WorldCanvas world, sim::WorldLayout& layout) {
    world.set(8, 1, 8, sim::material_id("rock"));
    layout.spawn = {{8, 2, 8}};
  };
  const auto layout = sim::generate_world(grid, host.cells(), 42, {.preset = "blank"}, sim::default_catalog(), build);
  const auto [x, y, z] = layout.spawn.front();
```

For fluids, call `host.enable_flow()` after generation.
For CUDA, include `"worlds/device_worlds.cuh"` and link to `sim::cuda`.
Upload the finished host state with `sim::DeviceWorlds device(host, stream)`.
See [world generation](docs/reference/material-physics.md#world-generation) for presets, options, and batch use.

## CUDA

Use an NVIDIA GPU with a compatible driver.
On Linux x86-64, `scripts/setup_cuda.sh` installs CUDA 12.9.1 tools under `vendor/`.

It needs `curl`, `sha256sum`, `tar`, and `xz`. The script leaves the system toolkit and driver unchanged.
Skip setup if you already have the CUDA toolkit.

```bash
scripts/setup_cuda.sh
scripts/build_cuda.sh --fresh -DSIM_CUDA_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Release
scripts/check_install.sh cuda
```

Set `CMAKE_PREFIX_PATH` to `/path/to/sim/build/cuda/install` and `CUDAToolkit_ROOT` to the toolkit directory.
Link the application to `sim::cuda` and include `"agents/environment.cuh"`.
Allocate the two states, workspace, and commands on the GPU.
Allocate `sim::device_catalog_bytes(env)` bytes on the GPU for the tables.
Use `sim::upload_catalog(env, storage, stream)` once to get the device configuration.

Use `sim::reset_cuda` and `sim::step_cuda` with the device configuration and arrays.
Pass the same stream to the controller and Sim, or use events to order the work.
The [CUDA example](tests/agents/environment_test.cu) checks the results of two steps and a selective reset.
See [CUDA memory and safety](docs/reference/cuda-memory-and-safety.md).

## Agent integration

Native clients can link to Sim directly.
[bruh](https://github.com/SlyDucc/bruh) supplies its own sensors, controllers, and training code.
Use the [agent interface](docs/reference/agent-interface.md) for tensor shapes, action indices, and lifetimes.

## Verification

The [native workflow](.github/workflows/native.yml) runs CPU tests, Z3, Lean, and ESBMC on GitHub.
Set the repository variable `CUDA_RUNNER` to the label of an NVIDIA runner to add GPU checks.

See the [physics invariants](docs/reference/physics-verification.md) for the scope of each check.
Check [physical behavior and replay](docs/reference/determinism-and-parity.md) on the CPU and GPU.
For example, adding other worlds to a batch must leave the first world unchanged.
The native tests run without JAX.
See [performance and benchmarking](docs/reference/performance-and-benchmarking.md) for paired timings.

For the optional [index and bound checks](tests/agents/contract_proofs.cpp), install the Z3 C++ headers and library.
Then run `scripts/build_cpp.sh -DSIM_VERIFY_CONTRACTS=ON`.

On Linux x86-64, run the [physics proofs](docs/reference/physics-verification.md#proof-coverage) separately.

```bash
scripts/setup_proofs.sh
scripts/check_proofs.sh
```

Setup checks both downloads and installs the tools in `vendor/proofs/`.
Sim builds and runs without the proof tools.

Lean also checks [CUDA kernel entries](docs/reference/physics-verification.md#cuda-kernel-entries),
the [body update](docs/reference/physics-verification.md#cuda-body-update)
and [charge diffusion](docs/reference/physics-verification.md#cuda-charge-diffusion).
Run these commands after proof setup. These checks need the CUDA compiler. They can run without a GPU.

```bash
scripts/setup_cuda.sh
scripts/check_cuda_proofs.sh
```

## Contributing

Use a [pull request](AGENTS.md#pull-requests) for every change to `main`.

## Check style

Follow the [C++ and CUDA style guide](docs/reference/cuda-style-guide.md).
Run these checks after the CPU build.

```bash
clang-format --dry-run --Werror src/*/*.{h,cpp,cu,cuh} tests/*/*.{h,cpp,cu}
clang-tidy -p build/cpp src/*/*.cpp
vale README.md AGENTS.md docs
```
