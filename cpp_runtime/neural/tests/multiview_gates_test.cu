// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// nvcc -std=c++17 -I runtime/include runtime/tests/multiview_gates_test.cu -o /tmp/multiview_gates_test
#include "../src/multiview.cu"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

template<class T> T* zeros(size_t n) {
  T* p;
  if (cudaMallocManaged(&p,n*sizeof(T)) != cudaSuccess) std::abort();
  std::fill(p,p+n,T{});
  return p;
}

int main() {
  using namespace neural_perception::runtime;
  const int K=kDetectionCapacity, Q=kQuarterPixels, P=2*K*K;
  auto boxes=zeros<float>(2*K*4), scores=zeros<float>(2*K);
  auto valid=zeros<int>(2*K), classes=zeros<int>(2*K), pv=zeros<int>(2*K);
  auto masks=zeros<float>(2*K*kMaskRoiSize*kMaskRoiSize);
  auto desc=zeros<float>(2*K*kDescriptorElements);
  auto projected=zeros<float>(2*K*Q), pb=zeros<float>(2*K*4), support=zeros<float>(2*K);
  auto iou=zeros<float>(P), similarity=zeros<float>(P), association=zeros<float>(P);
  auto indices=zeros<int>(2*K);
  for(int slot: {0,K}) {
    boxes[slot*4+2]=boxes[slot*4+3]=1;
    valid[slot]=1; scores[slot]=1;
  }
  pb[2]=pb[3]=1; pv[0]=1;
  std::fill(masks,masks+2*K*kMaskRoiSize*kMaskRoiSize,10.f);
  auto run=[&](float overlap,float appearance) {
    const int count=int(overlap*Q);
    std::fill(projected,projected+Q,0.f);
    std::fill(projected,projected+count,1.f);
    support[0]=float(count)/Q;
    desc[0]=1; desc[K*kDescriptorElements]=appearance;
    desc[K*kDescriptorElements+1]=sqrtf(1-appearance*appearance);
    compute_cross_view_pair_scores_kernel<<<P,kThreads>>>(boxes,scores,valid,classes,
        masks,desc,projected,pb,support,pv,iou,similarity,association);
    if(cudaDeviceSynchronize()!=cudaSuccess) std::abort();
    return association[0]>=0;
  };
  assert(run(.12f,.2f));    // Partial geometry alone, previously below 18% gate.
  assert(run(.015f,.66f));  // Weaker overlap with supporting appearance.
  assert(!run(0.f,.99f));   // No box-only or appearance-only merging.
  assert(!run(.005f,.99f));
  classes[K]=1; assert(!run(.5f,.99f)); classes[K]=0;
  pv[0]=0; assert(!run(.5f,.99f)); pv[0]=1;
  std::fill(association,association+P,-1.f);
  association[0]=2; association[K]=1;
  associate_cross_view_pairs_kernel<<<1,1>>>(association,indices);
  if(cudaDeviceSynchronize()!=cudaSuccess) std::abort();
  assert(indices[0]==0 && indices[K]==0 && indices[1]==-1);
  puts("PASS: relaxed overlap gates, no unsupported/class-mismatched pairs, one-to-one assignment");
}
