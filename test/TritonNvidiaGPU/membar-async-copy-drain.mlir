// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=80' | FileCheck %s

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
// A cp.async can still be writing a buffer after the buffer dies. A barrier
// does not complete it, so another buffer reusing those bytes first waits for
// every copy.
// CHECK-LABEL: in_flight_copy_before_buffer_reuse
tt.func @in_flight_copy_before_buffer_reuse(%ptrs: tensor<128x32x!tt.ptr<f16>, #AL>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %copy = ttg.async_copy_global_to_local %ptrs, %alloc1 : tensor<128x32x!tt.ptr<f16>, #AL> -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit = ttg.async_commit_group tokens %copy
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A copy completed by an async wait needs only the barrier.
// CHECK-LABEL: drained_copy_before_buffer_reuse
tt.func @drained_copy_before_buffer_reuse(%ptrs: tensor<128x32x!tt.ptr<f16>, #AL>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %copy = ttg.async_copy_global_to_local %ptrs, %alloc1 : tensor<128x32x!tt.ptr<f16>, #AL> -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit = ttg.async_commit_group tokens %copy
  %wait = ttg.async_wait %commit {num = 0 : i32}
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A wait completes only committed copies, so an uncommitted one is committed
// first.
// CHECK-LABEL: uncommitted_copy_before_buffer_reuse
tt.func @uncommitted_copy_before_buffer_reuse(%ptrs: tensor<128x32x!tt.ptr<f16>, #AL>) {
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %copy = ttg.async_copy_global_to_local %ptrs, %alloc1 : tensor<128x32x!tt.ptr<f16>, #AL> -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_commit_group
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}
}
