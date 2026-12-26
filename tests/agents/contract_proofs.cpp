#include <z3++.h>

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "agents/types.h"

namespace {

void prove(const char* name, const z3::expr& domain, const z3::expr& claim) {
  z3::solver solver(domain.ctx());
  solver.set("timeout", 15000U);
  solver.add(domain);
  if (solver.check() != z3::sat) throw std::runtime_error(std::string(name) + " has no confirmed inputs");
  solver.add(!claim);
  const auto result = solver.check();
  if (result == z3::sat) std::cerr << solver.get_model() << '\n';
  if (result == z3::unknown) std::cerr << solver.reason_unknown() << '\n';
  if (result != z3::unsat) throw std::runtime_error(std::string(name) + " failed");
  std::cout << name << " proved\n";
}

z3::expr inside(const z3::expr& index, const z3::expr& size) { return index >= 0 && index < size; }

void reset(z3::context& ctx) {
  const auto air = ctx.int_const("air"), shell = ctx.int_const("shell"), kinds = ctx.int_const("kinds");
  const auto interior = ctx.bool_const("interior");
  const auto material = z3::ite(interior, air, shell);
  prove("reset material identifier", kinds <= 256 && inside(air, kinds) && inside(shell, kinds),
        inside(material, kinds) && material <= 255);

  // Integer division of a*(sites-1) by agents-1. The numerator stays below 2^62.
  const auto a = ctx.int_const("agent"), last = ctx.int_const("last"), d = ctx.int_const("divisor");
  const auto q = ctx.int_const("quotient"), r = ctx.int_const("remainder");
  const auto valid = d >= 1 && d <= last && 0 <= a && a <= d && last <= std::numeric_limits<int>::max() &&
                     a * last == q * d + r && inside(r, d);
  const auto up = 2 * r > d || (2 * r == d && q % 2 == 1);
  const auto rank = z3::ite(up, q + 1, q);
  prove("evenly spaced floor ranks", valid, rank >= 0 && rank <= last && a * last < ctx.int_val("4611686018427387904"));
  prove("single agent floor rank", last > 0, inside(last / 2, last));

  const auto w = ctx.int_const("world"), v = ctx.int_const("other_world");
  const auto i = ctx.int_const("field_index"), count = ctx.int_const("field_length");
  const auto j = w * count + i;
  prove("selected world writes stay in their slice", w >= 0 && v >= 0 && w != v && inside(i, count),
        j < v * count || j >= (v + 1) * count);
}

void transport(z3::context& ctx) {
  // Each axis of a phase-shifted block wraps by at most one cell. Recover its unique owner.
  const auto length = ctx.int_const("half_extent"), block = ctx.int_const("block");
  const auto corner = ctx.int_const("corner"), phase = ctx.int_const("phase");
  const auto raw = 2 * block + corner + phase;
  const auto site = z3::ite(raw == 2 * length, ctx.int_val(0), raw);
  const auto unshifted = z3::ite(site < phase, 2 * length - 1, site - phase);
  prove("disjoint two-cell blocks on each axis",
        length >= 2 && inside(block, length) && corner >= 0 && corner < 2 && phase >= 0 && phase < 2,
        inside(site, 2 * length) && unshifted / 2 == block && unshifted % 2 == corner);

  // An accepted pair names each endpoint as the other's source. Unmoved parcels name themselves.
  const auto source = ctx.function("source", ctx.int_sort(), ctx.int_sort());
  auto paired = ctx.bool_val(true);
  for (int i = 0; i < 8; ++i) {
    const auto from = source(ctx.int_val(i));
    paired = paired && from >= 0 && from < 8 && source(from) == i;
  }
  const auto x = ctx.int_const("x"), y = ctx.int_const("y");
  const auto in_block = x >= 0 && x < 8 && y >= 0 && y < 8;
  // Each corner starts at its own index. Corner::take can only link two free corners.
  const auto vacant = source(x) == x && source(y) == y && x != y;
  const auto after = [&](const z3::expr& i) { return z3::ite(i == x, y, z3::ite(i == y, x, source(i))); };
  const auto i = ctx.int_const("position");
  prove("each accepted exchange preserves disjoint pairs", paired && in_block && vacant && i >= 0 && i < 8,
        after(i) >= 0 && after(i) < 8 && after(after(i)) == i);
  prove("paired motion is a permutation of the eight parcels", paired && in_block,
        source(source(x)) == x && (source(x) != source(y) || x == y));
}

void step(z3::context& ctx) {
  const auto axis = ctx.int_const("axis"), coordinate = ctx.int_const("coordinate");
  const auto clipped = z3::ite(coordinate < 0, ctx.int_val(0), z3::ite(coordinate < axis, coordinate, axis - 1));
  prove("clamped grid coordinates", axis >= 4, inside(clipped, axis));

  // This lemma composes for (world, x, y, z), coarse grids, faces, inventories and agent tensors.
  const auto i = ctx.int_const("i"), n = ctx.int_const("n"), j = ctx.int_const("j"), width = ctx.int_const("width");
  prove("row-major offset", inside(i, n) && inside(j, width), inside(i * width + j, n * width));

  const auto limit = ctx.int_val(std::numeric_limits<int>::max());
  const auto positions = n > 0 && n <= limit / 3 && inside(i, n);
  prove("position loop upper bound", positions, 3 * i >= 0 && 3 * (i + 1) <= limit);
  const auto channels = ctx.int_const("signal_channels");
  const auto signals = z3::ite(channels > 0, channels, ctx.int_val(1));
  prove("signal width and loop upper bound", positions && channels >= 0 && channels * n <= limit,
        signals >= 1 && (i + 1) * signals <= limit);
  prove("inventory loop upper bound", positions && width > 0 && width * n <= limit, (i + 1) * width <= limit);
  const auto column = ctx.int_const("motion_column");
  prove("motion command offset", inside(i, n) && column >= sim::kTurn && column <= sim::kYaw,
        inside(i * sim::kMotionWidth + column, n * sim::kMotionWidth));

  const auto raw = ctx.real_const("raw"), cap = ctx.real_const("cap");
  const auto settled = z3::ite(raw <= 0, ctx.real_val(0), z3::ite(raw > cap, cap, raw));
  prove("finite energy, health and oxygen clipping", cap > 0, settled >= 0 && settled <= cap);
}

}  // namespace

int main() {
  try {
    z3::context ctx;
    reset(ctx);
    transport(ctx);
    step(ctx);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
