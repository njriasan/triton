#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Membar/SmemModel.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::AMD {

bool membarFilter(const membar::SMemAccess &source,
                  const membar::SMemAccess &sink, Allocation &allocation) {
  // A workgroup barrier between async copies cannot order their completion.
  bool copy = source.issuer->hasTrait<OpTrait::GlobalToLocalCopyTrait>();
  if (copy && sink.issuer->hasTrait<OpTrait::GlobalToLocalCopyTrait>())
    return true;

  // A copy carrying an mbarrier arrives on it once complete, so the mbarrier
  // already orders it workgroup-wide. Copies without one are ordered by an
  // async wait, whose counter is per wave.
  auto usesCounter = [](Operation *op) {
    auto counter = dyn_cast<gpu::MBarrierOpInterface>(op);
    return counter && counter.getBarrier();
  };
  if (usesCounter(source.issuer) && usesCounter(sink.issuer))
    return true;

  // Filter only the RAW direction. A later refill of the same buffer
  // must still wait for the load to finish (WAR).
  auto load = dyn_cast<gpu::LocalLoadOp>(sink.issuer);
  if (!copy || !load)
    return false;

  // A fused copy's token covers every destination. Look up both sets of
  // aliases in the same allocation frame, including for call summaries.
  auto sources = allocation.getAllBufferIdsWithAliases(load.getSrc());
  for (const auto &payload :
       getMemoryAccesses(source.issuer, gpu::SharedKind::Generic))
    for (auto id : allocation.getAllBufferIdsWithAliases(payload.value))
      if (sources.contains(id))
        return isSyncedViaAsyncWait(load);
  return false;
}

MembarFilterFn getMembarFilter(bool useAsyncMarks) {
  if (!useAsyncMarks)
    return membarFilter;
  return [](const membar::SMemAccess &source, const membar::SMemAccess &sink,
            Allocation &allocation) {
    if (membarFilter(source, sink, allocation))
      return true;
    // With async marks, only an async wait completes an async copy's write,
    // so a barrier between the copy and a read orders nothing. The barrier
    // after the wait comes from the wait's completion instead.
    return source.exit == membar::SMemAccess::Write &&
           sink.entry == membar::SMemAccess::Read &&
           isa<amdgpu::BufferLoadToLocalOp, gpu::AsyncCopyGlobalToLocalOp>(
               source.issuer);
  };
}

} // namespace mlir::triton::AMD
