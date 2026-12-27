// Translate only the straight-line thermal updates in NVCC's step_batch kernel.
// Input and output addresses are assumptions. Lean checks the expressions between them.
#include <algorithm>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "agents/environment.h"

namespace {

using std::string;
using Instruction = std::vector<string>;
using Program = std::vector<Instruction>;

void require(bool condition, const string& reason) {
  if (!condition) throw std::runtime_error(reason);
}

Program read_kernel() {
  Program code;
  bool inside = false;
  for (string line; std::getline(std::cin, line);) {
    if (line.starts_with(".visible .entry ")) {
      inside = line.find("apply_pass") != string::npos && line.find("agents10step_batch") != string::npos;
      require(!inside || code.empty(), "duplicate body kernel");
    }
    if (!inside) continue;
    if (line == "}") {
      inside = false;
      continue;
    }
    if (const size_t end = line.find(';'); end != string::npos) {
      require(line.find_first_not_of(" \t\r", end + 1) == string::npos, "multiple instructions on a PTX line");
      line.resize(end);
    }
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream stream(line);
    Instruction words;
    for (string word; stream >> word;) words.push_back(word);
    if (!words.empty()) code.push_back(words);
  }
  require(!inside && !code.empty(), "missing or incomplete body kernel");
  return code;
}

std::vector<size_t> find_all(const Program& code, const string& op) {
  std::vector<size_t> found;
  for (size_t i = 0; i < code.size(); ++i) {
    if (code[i][0] == op) found.push_back(i);
  }
  return found;
}

struct Block {
  std::map<string, string> reg, memory, param;

  explicit Block(const string& base) {
#define SIM_BODY_OPTION(type, name, value)                                                                             \
  param["[" + base + "+" + std::to_string(offsetof(sim::Environment, body) + offsetof(sim::BodyConfig, name)) + "]"] = \
      "x." #name;
#include "agents/body_config.inc"
#undef SIM_BODY_OPTION
  }

  string read(const string& name) const {
    if (name == "0f00000000") return "(f.bits 0)";
    if (name == "0f3F59999A") return "(f.bits 0x3f59999a)";
    if (name == "0f3E19999A") return "(f.bits 0x3e19999a)";
    if (name == "0f3F000000") return "(f.bits 0x3f000000)";
    require(reg.contains(name), "unknown input " + name);
    return reg.at(name);
  }

  string expression(const Instruction& inst) const {
    const auto& op = inst[0];
    const auto& a = inst.at(2);
    if (inst.size() == 3) {
      if (op == "ld.global.f32") return memory.at(a);
      if (op == "ld.global.u16") return "x.cell.toNat";
      if (op == "ld.param.f32") return param.at(a);
      if (op == "mov.b32") return "f.bits " + read(a);
    }
    if (inst.size() == 4) {
      const auto& b = inst[3];
      if (op == "shl.b32" && b == "16") return read(a) + " * 65536";
      if (op == "setp.nan.f32" && a == b) return "f.nan " + read(a);
      static const std::map<string, string> ops{{"mul.rn.f32", "f.mul"}, {"add.rn.f32", "f.add"},
                                                {"sub.rn.f32", "f.sub"}, {"setp.gt.f32", "f.gt"},
                                                {"setp.eq.f32", "f.eq"}, {"setp.le.f32", "f.le"}};
      if (op == "setp.gtu.f32") return "!(f.le " + read(a) + " " + read(b) + ")";
      if (ops.contains(op)) return ops.at(op) + " " + read(a) + " " + read(b);
    }
    if (inst.size() == 5) {
      if (op == "selp.f32") return "if " + read(inst[4]) + " then " + read(a) + " else " + read(inst[3]);
      if (op == "selp.u16" && a == "1" && inst[3] == "0") return read(inst[4]);
    }
    throw std::runtime_error("unsupported instruction " + op);
  }
};

void translate(const Program& code, size_t path) {
  // Each path stores scratch damage, grounding, oxygen, temperature, health, energy and survival.
  const auto stores = find_all(code, "st.global.f32");
  const auto flags = find_all(code, "st.global.u8");
  require(stores.size() == 10 && flags.size() == 4, "unexpected settlement stores");
  const size_t begin = stores[5 * path + 1], end = flags[2 * path + 1];
  require(begin < end && end > stores[5 * path + 4], "invalid thermal block");
  const auto& temp = code[stores[5 * path + 2]].at(1);
  const auto& health = code[stores[5 * path + 3]].at(1);
  const auto& energy = code[stores[5 * path + 4]].at(1);
  const auto base = find_all(code, "mov.b64");
  require(!base.empty() && code[base.front()].at(2).ends_with("_param_0"), "unknown parameter base");
  Block block(code[base.front()].at(1));
  block.memory = {{temp, "x.body"}, {health, "x.health"}, {energy, "x.energy"}};
  require(block.memory.size() == 3, "aliased outputs");
  for (size_t i = begin + 1; i < end; ++i) {
    require(!code[i][0].starts_with("fma."), "fused thermal operation");
  }
  const auto adds = find_all(code, "add.rn.f32");
  const auto last = std::lower_bound(adds.begin(), adds.end(), begin);
  require(last - adds.begin() >= 2 && code.at(begin - 6)[0] == "selp.f32", "unknown contact or immersion");
  block.reg[code[*(last - 2)].at(1)] = "x.contact";
  block.reg[code[begin - 6].at(4)] = "x.submerged";
  block.reg[code[begin].at(2)] = "x.oxygen";
  for (size_t i = path == 0 ? 0 : flags[1] + 1; i < begin; ++i) {
    const auto& inst = code[i];
    if (inst[0] == "ld.param.f32" && block.param.at(inst.at(2)) == "x.max_energy") {
      block.reg[inst.at(1)] = "x.max_energy";
    }
  }
  require(block.reg.size() == 4, "unknown live inputs");

  std::cout << "def path" << path << " (f : Arithmetic α) (x : Inputs α) :=\n";
  for (size_t i = begin + 1; i <= end; ++i) {
    const auto& inst = code[i];
    const auto& dst = inst.at(1);
    if (inst[0] == "add.s64" && dst.starts_with("%rd") && inst.size() == 4) continue;
    if (inst[0] == "st.global.f32") {
      require(inst.size() == 3, "invalid float store");
      block.memory.at(dst) = block.read(inst.at(2));
    } else if (inst[0] == "st.global.u8") {
      require(i == end && inst.size() == 3, "unexpected byte store");
      std::cout << "  (" << block.memory.at(temp) << ", " << block.memory.at(health) << ", " << block.memory.at(energy)
                << ", " << block.read(inst.at(2)) << ")\n\n";
    } else {
      const string name = "v" + std::to_string(i - begin);
      std::cout << "  let " << name << " := " << block.expression(inst) << "\n";
      block.reg[dst] = name;
    }
  }
  std::cout << "theorem checked" << path << " (f : Arithmetic α) (x : Inputs α) :\n"
            << "    path" << path << " f x = settle f x := by rfl\n\n";
}

}  // namespace

int main() {
  try {
    const auto code = read_kernel();
    std::cout << "import Thermal\nopen Sim.Thermal\nvariable {α : Type}\n\n";
    translate(code, 0);
    translate(code, 1);
  } catch (const std::exception& e) {
    std::cerr << "Cannot verify CUDA body update: " << e.what() << '\n';
    return 1;
  }
}
