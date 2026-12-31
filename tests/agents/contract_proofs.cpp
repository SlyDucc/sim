#include <z3++.h>

#include <cstdint>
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

void wind(z3::context& ctx) {
  const auto direct = ctx.real_const("direct"), left = ctx.real_const("left"), right = ctx.real_const("right");
  const auto above = ctx.real_const("above"), roof = ctx.real_const("roof");
  const auto unit = [](const z3::expr& x) { return x >= 0 && x <= 1; };
  const auto valid = unit(direct) && unit(left) && unit(right) && unit(above) && unit(roof);
  const auto lee = direct * (4 + left + right + above + roof) / 8;
  prove("wind shelter bounded by the direct shadow", valid, lee >= 0 && lee <= direct);
  prove("open paths retain wind", valid && left + right + above + roof < 4, lee < 1);
  prove("isolated barrier halves the direct shadow", valid && left + right + above + roof == 0, 2 * lee == direct);

  const auto speed = ctx.real_const("local_wind");
  const auto renewal = z3::ite(speed < 9, speed / 12, ctx.real_val("3/4"));
  prove("a draft replaces at most three quarters of the air", speed > 0, renewal > 0 && 4 * renewal <= 3);
  prove("still air has no forced renewal", speed == 0, renewal == 0);
  const auto local = ctx.real_const("local_air"), outdoor = ctx.real_const("outdoor");
  const auto mixed = local + renewal * (outdoor - local);
  prove("ventilation cannot overshoot outdoor temperature", speed >= 0, (mixed - local) * (outdoor - mixed) >= 0);
}

// The signed exchange uses a body-to-cell capacity ratio and a bounded conductance per action.
// These real-valued identities exclude binary32 arithmetic and rounding the cell to bfloat16.
void exchange(z3::context& ctx) {
  const auto core = ctx.real_const("core"), cell = ctx.real_const("cell"), ratio = ctx.real_const("ratio");
  const auto conductance = ctx.real_const("conductance"), generated = ctx.real_const("generated");
  const auto warm = core + generated;
  const auto valid = ratio > 0 && conductance >= 0 && conductance * (1 + ratio) <= 1;
  const auto loss = conductance * (warm - cell);
  const auto body_after = warm - loss, cell_after = cell + ratio * loss;
  prove("heat balance with metabolic source", valid, ratio * body_after + cell_after == ratio * warm + cell);
  prove("signed flux cannot cross equilibrium", valid,
        z3::ite(warm >= cell, cell <= cell_after && cell_after <= body_after && body_after <= warm,
                warm <= body_after && body_after <= cell_after && cell_after <= cell));
  const auto film = ctx.real_const("film"), a = ctx.real_const("a"), b = ctx.real_const("b");
  const auto insulated = [&](const z3::expr& f) { return film * (1 - f) / (1 - f + 50 * f * film); };
  prove("insulation reduces exchange", film > 0 && 0 <= a && a <= b && b <= 1,
        0 <= insulated(b) && insulated(b) <= insulated(a) && insulated(a) <= film);
  const auto cold = ctx.real_const("cold"), cap = ctx.real_const("cap"), base = ctx.real_const("base");
  const auto request = [&](const z3::expr& transfer) {
    const auto deficit = transfer * cold - base;
    return z3::ite(deficit <= 0, ctx.real_val(0), z3::ite(deficit >= cap * 5, cap, deficit / 5));
  };
  prove("lower heat transfer cannot increase the heating request in cold air", cold >= 0 && cap >= 0 && a <= b,
        0 <= request(a) && request(a) <= request(b) && request(b) <= cap);
  const auto reserve = ctx.real_const("reserve"), demand = ctx.real_const("demand");
  const auto available = z3::ite(reserve < 0, ctx.real_val(0), reserve);
  const auto paid = z3::ite(available < demand, available, demand);
  prove("shivering spends only available energy", demand >= 0, 0 <= paid && paid <= demand && paid <= available);
  const auto effort = ctx.real_const("effort"), limit = ctx.real_const("limit");
  const auto wanted = effort * limit, left = available - paid;
  const auto active = z3::ite(left < wanted, left, wanted);
  const auto funded = demand >= 0 && 0 <= effort && effort <= 1 && limit >= 0;
  prove("voluntary heating consumes only remaining fuel", funded,
        0 <= active && active <= limit && active + paid <= available);
  prove("zero heating effort leaves the passive budget unchanged", funded && effort == 0, active == 0);
}

// Each occupant sees the same fluid temperature. The group mean includes metabolic heat before transfer.
void shared_exchange(z3::context& ctx) {
  const auto n = ctx.real_const("occupants"), ratio = ctx.real_const("body_to_cell");
  const auto mean = ctx.real_const("mean"), cell = ctx.real_const("cell"), rate = ctx.real_const("rate");
  const auto domain = n >= 1 && ratio > 0 && rate >= 0 && rate * (1 + n * ratio) <= 1;
  const auto net = n * rate * (mean - cell);
  const auto cell_after = cell + ratio * net;
  const auto mean_after = mean - rate * (mean - cell);
  prove("shared heat balance", domain, n * ratio * mean_after + cell_after == n * ratio * mean + cell);
  prove("cell and group mean cannot cross", domain, (mean_after - cell_after) * (mean - cell) >= 0);
}

// Compare identical initial cores and paid metabolic heat, with and without an incident solar load.
void solar_exchange(z3::context& ctx) {
  const auto solar = ctx.real_const("solar"), light = ctx.real_const("light"), warm = ctx.real_const("warm");
  const auto cell = ctx.real_const("cell"), ratio = ctx.real_const("capacity"), rate = ctx.real_const("transfer");
  const auto valid = solar >= 0 && light >= 0 && light <= 1 && ratio > 0 && rate >= 0 && rate * (1 + ratio) <= 1;
  const auto gain = solar * light;
  const auto flux = rate * (warm + gain - cell);
  const auto body_after = warm + gain - flux, cell_after = cell + ratio * flux;
  prove("solar absorption is bounded by incident light", valid, gain >= 0 && gain <= solar);
  prove("shared medium receives only sensible heat", valid,
        ratio * body_after + cell_after == ratio * (warm + gain) + cell);
  const auto without = warm - rate * (warm - cell);
  prove("a fraction of the solar heat stays in the body", valid, body_after - without == (1 - rate) * gain);
}

void batch_offsets(z3::context& ctx) {
  const auto limit = ctx.int_val(std::numeric_limits<int>::max());
  const auto worlds = ctx.int_const("worlds"), w = ctx.int_const("world");
  const auto agents = ctx.int_const("agents"), a = ctx.int_const("agent");
  const auto width = ctx.int_const("width"), channel = ctx.int_const("channel");
  const auto length = agents * width;
  const auto offset = (w * agents + a) * width + channel;
  // make_grid allows at most INT_MAX cells and at least 64 per world. Motion uses size_t within each world.
  const auto valid = inside(w, worlds) && worlds <= limit / 64 && inside(a, agents) && agents <= limit / 3 &&
                     inside(channel, width) && (length <= limit || width == sim::kMotionWidth);
  prove("action and body indices stay in the world", valid, w * length <= offset && offset < (w + 1) * length);
  prove("action and body tensor bytes fit in signed 64 bits", valid,
        (offset + 1) * 4 <= worlds * length * 4 &&
            worlds * length * 4 <= ctx.int_val(std::numeric_limits<int64_t>::max()));
}

void signal_windows(z3::context& ctx) {
  const auto limit = ctx.int_val(std::numeric_limits<int>::max());
  const auto n = ctx.int_const("channels"), w = ctx.int_const("window");
  const auto single = ctx.bool_const("single");
  const auto windows = (n - 1) / 32 + 1;
  const auto pad = ((32 - n % 32) % 32) / 2;
  const auto first = z3::ite(w == 0, ctx.int_val(0), w * 32 - pad);
  const auto last = z3::ite(w == windows - 1, n, (w + 1) * 32 - pad);
  const auto split = z3::ite(!single && n % 32 == 31, first + 24, last);
  const auto valid = n > 32 && n <= limit && inside(w, windows);
  prove("wide signal windows fit signed indices", valid,
        w * 32 <= limit && (w == windows - 1 || (w + 1) * 32 <= limit) && first >= 0 && first < last &&
            last - first <= 32 && first <= split && split <= last && last <= n);
  // volume stores each partial sum at w after it reads the window. Earlier writes must precede the next read.
  prove("signal partial sums preserve unread channels and shrink the row", valid, w <= first && windows < n);
}

}  // namespace

int main() {
  try {
    z3::context ctx;
    reset(ctx);
    transport(ctx);
    step(ctx);
    wind(ctx);
    exchange(ctx);
    shared_exchange(ctx);
    solar_exchange(ctx);
    batch_offsets(ctx);
    signal_windows(ctx);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
