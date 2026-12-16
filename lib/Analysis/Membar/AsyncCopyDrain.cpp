#include "triton/Analysis/Membar/AsyncCopyDrain.h"

#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"

#include <map>

namespace mlir::triton::membar {
namespace {

namespace ttg = triton::gpu;

class InFlightCopyDrain {
public:
  InFlightCopyDrain(Allocation *allocation, const AsyncCopyHooks &hooks)
      : allocation(allocation), hooks(hooks) {}

  void run(FunctionOpInterface func) {
    Region &body = func.getFunctionBody();
    if (body.empty())
      return;
    // Forward dataflow over the CFG. The last visit of each block starts from
    // its final entry state, so `drains` holds the fixpoint's drains.
    DenseMap<Block *, InFlightCopies> blockEntry{{&body.front(), {}}};
    SmallVector<Block *> worklist{&body.front()};
    while (!worklist.empty()) {
      Block *block = worklist.pop_back_val();
      InFlightCopies state = blockEntry[block];
      for (Operation &op : *block)
        transfer(&op, state);
      for (Block *successor : block->getSuccessors()) {
        auto [it, inserted] = blockEntry.try_emplace(successor, state);
        if (inserted || join(it->second, state))
          worklist.push_back(successor);
      }
    }
    for (auto [op, commitFirst] : drains) {
      OpBuilder builder(op);
      // A wait completes only committed copies.
      if (commitFirst)
        ttg::AsyncCommitGroupOp::create(builder, op->getLoc(), ValueRange{});
      ttg::AsyncWaitOp::create(builder, op->getLoc(), ValueRange{}, 0);
    }
  }

private:
  // For each buffer an async copy may still be writing: the fewest commit
  // groups closed after the latest copy into it on any path (0: uncommitted).
  using InFlightCopies = std::map<Allocation::BufferId, unsigned>;

  std::optional<Value> getAsyncCopyDest(Operation *op) const {
    if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op))
      return copy.getResult();
    return hooks.getCopyDest ? hooks.getCopyDest(op) : std::nullopt;
  }

  // Returns true if `into` changed.
  static bool join(InFlightCopies &into, const InFlightCopies &other) {
    bool changed = false;
    for (auto [id, closedGroups] : other) {
      auto [it, inserted] = into.try_emplace(id, closedGroups);
      if (!inserted && closedGroups < it->second) {
        it->second = closedGroups;
        changed = true;
      }
      changed |= inserted;
    }
    return changed;
  }

  // Distinct buffers with overlapping intervals have disjoint lifetimes, so a
  // copy still in flight into one outlived it.
  bool conflicts(Operation *op, const InFlightCopies &state) const {
    if (state.empty())
      return false;
    SmallVector<Allocation::BufferId> accessed;
    for (const auto &access : triton::getMemoryAccesses(op))
      if (access.isShared())
        llvm::append_range(
            accessed, allocation->getAllBufferIdsWithAliases(access.value));
    // A call's scratch belongs to the callee.
    if (!isa<CallOpInterface>(op)) {
      auto scratch = allocation->getBufferId(op);
      if (scratch != Allocation::InvalidBufferId &&
          !allocation->isVirtualBuffer(scratch))
        accessed.push_back(scratch);
    }
    for (Allocation::BufferId id : accessed) {
      auto interval = allocation->getAllocatedInterval(id);
      for (auto [copied, closedGroups] : state)
        if (copied != id &&
            interval.intersects(allocation->getAllocatedInterval(copied)))
          return true;
    }
    return false;
  }

  void transfer(Operation *op, InFlightCopies &state) {
    // Drain before a region op rather than inside it: a region may be
    // divergent, where a rendezvous would hang.
    bool conflict = false;
    op->walk([&](Operation *nested) { conflict |= conflicts(nested, state); });
    if (conflict) {
      drains[op] = llvm::any_of(
          state, [](const auto &entry) { return entry.second == 0; });
      state.clear();
    } else {
      drains.erase(op);
    }
    if (isa<ttg::AsyncCommitGroupOp>(op)) {
      for (auto &entry : state)
        ++entry.second;
    } else if (auto wait = dyn_cast<ttg::AsyncWaitOp>(op)) {
      // wait(N) leaves at most the N most recent groups outstanding.
      unsigned outstanding = wait.getNum();
      std::erase_if(
          state, [&](const auto &entry) { return entry.second > outstanding; });
    } else if (hooks.completesAllCopies && hooks.completesAllCopies(op)) {
      state.clear();
    }
    // Control flow inside region ops is not modeled: assume every nested copy
    // is in flight and uncommitted afterwards, and that nested waits completed
    // nothing.
    op->walk([&](Operation *nested) {
      if (std::optional<Value> dest = getAsyncCopyDest(nested))
        for (auto id : allocation->getAllBufferIdsWithAliases(*dest))
          state[id] = 0;
    });
  }

  Allocation *allocation;
  const AsyncCopyHooks &hooks;
  // Ops to drain before, and whether uncommitted copies need a commit first.
  llvm::MapVector<Operation *, bool> drains;
};

} // namespace

void drainInFlightCopiesBeforeReuse(ModuleOp mod, ModuleAllocation &allocation,
                                    const AsyncCopyHooks &hooks) {
  mod.walk([&](FunctionOpInterface func) {
    if (Allocation *funcAllocation = allocation.getFuncData(func))
      InFlightCopyDrain(funcAllocation, hooks).run(func);
  });
}

} // namespace mlir::triton::membar
