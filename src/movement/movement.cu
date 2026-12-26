#include "movement/movement.cuh"
#include "simulation/error.cuh"

namespace sim {
namespace {

using movement::PlaneTiles;

__global__ void __launch_bounds__(1024) downhill_kernel(Pass p, uint8_t* masks, PlaneTiles tiles) {
  const auto g = p.grid;
  const int plane = blockIdx.x / tiles.count();
  const int w = plane / g.ny;
  if (!p.active(w)) return;
  const int tile = blockIdx.x % tiles.count();
  const int x = tiles.x(tile / tiles.tiles_z);
  const int z = tiles.z(tile % tiles.tiles_z);
  const int y = plane % g.ny;
  const bool valid = x >= 0 && x < g.nx && z >= 0 && z < g.nz;
  const int index = valid ? w * g.n + g.index(x, y, z) : 0;
  const auto* rank = p.coefficients.downhill_rank;
  const auto* mat = p.cells.material;
  const int id = valid ? p.chem.id(mat[index]) : 0;
  // Only a liquid that stayed in its original cell can read a downhill mask.
  if (!__syncthreads_or(valid && tiles.owns() && p.chem.state[id] == kLiquid)) return;
  const int weight = valid ? rank[id] : movement::kBlocked;
  const int barrier = valid && y > 0 ? rank[p.chem.id(mat[index - g.nz])] : movement::kBlocked;
  const auto mask = movement::downhill_mask(weight, barrier, x, z, p.phase(w), movement::kDropReach);
  if (valid && tiles.owns()) masks[index] = mask;
}

// One thread packs a column, then reads only shared reachability words.
// Overlapping tiles defer material writes until every block has read the original grid.
__global__ void __launch_bounds__(1024) support_kernel(Pass p, PlaneTiles tiles, uint32_t* deferred) {
  const auto g = p.grid;
  const int w = blockIdx.x / tiles.count();
  if (!p.active(w)) return;
  const int tile = blockIdx.x % tiles.count();
  const int x = tiles.x(tile / tiles.tiles_z);
  const int z = tiles.z(tile % tiles.tiles_z);
  const bool valid = x >= 0 && x < g.nx && z >= 0 && z < g.nz;
  const bool wall = x == 0 || x + 1 == g.nx || z == 0 || z + 1 == g.nz;
  const auto c = p.cells.world(g, w);
  const auto col = valid ? movement::pack(c, p.chem, g.index(x, 0, z), g.nz, g.ny) : movement::Column{};
  const uint32_t unsupported = movement::unsupported_rows(col, wall);
  if (!valid || !tiles.owns()) return;
  if (deferred) {
    deferred[(w * g.nx + x) * g.nz + z] = unsupported;
  } else {
    movement::apply(c, p.chem, g.index(x, 0, z), g.nz, 0, g.ny, unsupported, -1);
  }
}

__global__ void support_apply_kernel(Pass p, const uint32_t* deferred, int columns) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned>(columns)) return;
  const auto g = p.grid;
  const int w = index / (g.nx * g.nz);
  if (!p.active(w) || !deferred[index]) return;
  const int x = (index / g.nz) % g.nx;
  const int z = index % g.nz;
  movement::apply(p.cells.world(g, w), p.chem, g.index(x, 0, z), g.nz, 0, g.ny, deferred[index], -1);
}

}  // namespace

void cuda_downhill(cudaStream_t stream, Pass p, uint8_t* masks) {
  const auto g = p.grid;
  if (!g.worlds) return;
  const PlaneTiles tiles(g.nx, g.nz, movement::kDropReach);
  downhill_kernel<<<g.worlds * g.ny * tiles.count(), tiles.threads(), tiles.buffer_bytes(), stream>>>(p, masks, tiles);
  check_cuda(cudaGetLastError(), "downhill");
}

void cuda_support(cudaStream_t stream, Pass p) {
  const auto g = p.grid;
  if (!g.worlds) return;
  const PlaneTiles tiles(g.nx, g.nz, movement::kSupportReach);
  auto* deferred = tiles.count() == 1 ? nullptr : p.scratch.get<uint32_t>(0);
  support_kernel<<<g.worlds * tiles.count(), tiles.threads(), 0, stream>>>(p, tiles, deferred);
  check_cuda(cudaGetLastError(), "support");
  if (!deferred) return;
  constexpr int kThreads = 128;
  const int columns = g.worlds * g.nx * g.nz;
  support_apply_kernel<<<1 + (columns - 1) / kThreads, kThreads, 0, stream>>>(p, deferred, columns);
  check_cuda(cudaGetLastError(), "support apply");
}

}  // namespace sim
