// Runs a frugl step in the simulator of the Coral NPU: runner CODE MEMORY RESULT.
// CODE is raw machine code at address 0, MEMORY goes to 0x20000000.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "sim/coralnpu_simulator.h"
#include "sim/coralnpu_v2_state.h"
#include "absl/log/initialize.h"
#include "absl/status/status.h"

using coralnpu::sim::MemoryPermission;

static std::vector<char> Read(const char* p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::cerr << "cannot read " << p << "\n"; std::exit(1); }
  return {std::istreambuf_iterator<char>(f), {}};
}

int main(int argc, char** argv) {
  absl::InitializeLog();
  if (argc != 4) { std::cerr << "usage: runner CODE MEMORY RESULT\n"; return 1; }
  auto code = Read(argv[1]), mem = Read(argv[2]);
  constexpr uint32_t kItcm = 0x100000, kExt = 0x400000, kExtAt = 0x20000000;
  if (code.size() > kItcm) {
    std::cerr << "the code has " << code.size() << " bytes, ITCM holds " << kItcm << "\n";
    return 1;
  }
  if (mem.size() > kExt) {
    std::cerr << "the memory has " << mem.size() << " bytes, EXTMEM holds " << kExt << "\n";
    return 1;
  }
  coralnpu::sim::CoralNPUSimulatorOptions o;
  o.architecture = coralnpu::sim::Architecture::kM3;  // FPU and vectors of f32
  o.skip_default_handlers = true;
  o.memory_regions = {
      {.start_address = 0, .length = kItcm, .permissions = MemoryPermission::kReadExecute},
      {.start_address = 0x100000, .length = 0x100000, .permissions = MemoryPermission::kReadWrite},
      {.start_address = kExtAt, .length = kExt, .permissions = MemoryPermission::kReadWrite}};
  coralnpu::sim::CoralNPUSimulator sim(o);
  bool paused = false;
  using mpact::sim::generic::Instruction;
  sim.state()->AddMpauseHandler([&](const Instruction* i) {
    paused = true;
    sim.top()->RequestHalt(mpact::sim::riscv::RiscVTop::HaltReason::kUserRequest, i);
    return true;
  });
  uint64_t trap_pc = 0;
  std::string trap;
  sim.state()->set_on_trap([&](bool, uint64_t value, uint64_t cause, uint64_t epc, const Instruction* i) {
    trap = "trap: cause " + std::to_string(cause) + ", value " + std::to_string(value);
    trap_pc = epc;
    sim.top()->RequestHalt(mpact::sim::riscv::RiscVTop::HaltReason::kUserRequest, i);
    return true;
  });
  auto ok = [](const absl::Status& s) {
    if (!s.ok()) { std::cerr << s.message() << "\n"; std::exit(1); }
  };
  ok(sim.WriteMemory(0, code.data(), code.size()).status());
  ok(sim.WriteMemory(kExtAt, mem.data(), mem.size()).status());
  ok(sim.WriteRegister("pc", 0));
  ok(sim.Run());
  ok(sim.Wait());
  if (!trap.empty() || !paused) {
    std::cerr << "chip stopped: " << (trap.empty() ? "no mpause" : trap) << ", pc " << trap_pc << "\n";
    return 1;
  }
  ok(sim.ReadMemory(kExtAt, mem.data(), mem.size()).status());
  std::ofstream f(argv[3], std::ios::binary);
  f.write(mem.data(), mem.size());
  std::cout << sim.GetCycleCount() << " instructions\n";
  return f ? 0 : 1;
}
