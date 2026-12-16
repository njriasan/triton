#ifndef TRITON_ANALYSIS_MEMBAR_ASYNCCOPYDRAIN_H
#define TRITON_ANALYSIS_MEMBAR_ASYNCCOPYDRAIN_H

#include "mlir/IR/BuiltinOps.h"
#include "triton/Analysis/Allocation.h"

#include <functional>
#include <optional>

namespace mlir::triton::membar {

/// Target-specific async copies and waits, in addition to
/// `ttg.async_copy_global_to_local` and `ttg.async_wait`.
struct AsyncCopyHooks {
  /// The shared-memory destination of a copy that only an async wait
  /// completes.
  std::function<std::optional<Value>(Operation *)> getCopyDest;
  /// Whether the operation completes every outstanding copy.
  std::function<bool(Operation *)> completesAllCopies;
};

/// For targets where only an async wait completes an async copy and a
/// workgroup barrier does not. When the allocator reassigns a dead buffer's
/// bytes to another buffer or to scratch, a copy into the dead buffer can
/// still be in flight. Inserts `ttg.async_wait {num = 0}` before the first
/// access to those bytes, committing outstanding copies first if needed.
/// Barrier placement then adds the barrier that publishes the wait. Run after
/// shared-memory allocation and before barrier placement.
void drainInFlightCopiesBeforeReuse(ModuleOp mod, ModuleAllocation &allocation,
                                    const AsyncCopyHooks &hooks = {});

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_ASYNCCOPYDRAIN_H
