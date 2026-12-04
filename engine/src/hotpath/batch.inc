// Included inside Native. All scratch is allocated at construction. Host route
// boundaries remain explicit; no expert/table owner is duplicated here.
void bgate(size_t offset,const void *source,size_t bytes,int rows) {
  if(!config.hotpath_gate) return;
  constexpr size_t pitch=hotpath::GateLayout::row_bytes;
  if(offset+bytes>pitch) throw std::logic_error("gate capture extent");
  CK(cudaMemcpy2DAsync(gate_slab.as<char>(offset),pitch,source,bytes,
                      bytes,rows,cudaMemcpyDeviceToDevice,stream));
}
void btrace(int64_t pos,int m,int layer,const char *tag,const Device &data,int stride) {
  if(config.trace_dir.empty()) return;
  for(int r=0;r<m;++r) {
    auto dir=std::filesystem::path(config.trace_dir)/("pos"+std::to_string(pos+r))/("layer"+std::to_string(layer));
    std::filesystem::create_directories(dir);
    std::vector<uint16_t> raw(stride);
    CK(cudaMemcpyAsync(raw.data(),data.as<char>(size_t(r)*stride*2),stride*2,cudaMemcpyDeviceToHost,stream));
    CK(cudaStreamSynchronize(stream));
    std::ofstream f(dir/(std::string(tag)+".bf16"),std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()),stride*2);
    if(!f) throw std::runtime_error("batched trace write");
  }
}
void blinear(const std::string &prefix, const void *in, void *out,
             int n, int k, int m, bool quant_ready=false) {
  LoraAfter lora_after{this, prefix, in, out, m};
  if (dense_linear(prefix, in, out, m)) return;   // s0ma change 34: Sero's EXL3 tensor
  auto &weight = w(prefix + ".weight");
  if(weight.shape != std::vector<uint64_t>({uint64_t(n),uint64_t(k)}))
    throw std::runtime_error("linear shape: "+prefix);
  if (weight.dtype == "F8_E4M3" || weight.dtype == "F8_E4M3FN") {
    // s0ma change 34: an EXL3 projection in between did not quantize this input into aq/as: quantize it here
    if(!quant_ready || dense_since_quant) CK(ds41_dense_quant(in, aq.p, as.p, m, k, stream));
    dense_since_quant = false;
    // s0ma: ds41d's own per-shape table (-1), as the drafter uses, unless DS41_FP8_VARIANT2=1. Every variant keeps
    // each k32 dot and adds them in ascending K from zero, so only the tiling changes, never a sum.
    static const int variant = [] { const char *v = std::getenv("DS41_FP8_VARIANT2"); return v && v[0] == '1' ? 2 : -1; }();
    CK(ds41_dense_fp8(aq.p, as.p, weight.data.p, w(prefix + ".scale").data.p,
                      out, m, n, k, variant, stream));
  } else {
    // Keep the accepted M1 cuBLAS geometry. Batch-dependent reductions must
    // pass class N gates before a different geometry can replace these calls.
    const size_t element = weight.dtype == "F32" ? 4 : 2;
    // s0ma change 10: only with 256-byte aligned activations, as the load check ran (cuBLAS picks kernels by alignment)
    if (rows_dense && m > 1 && rows_ok(n, k, weight.dtype == "F32", m) && aligned256(in) && aligned256(out)) {
      CK(ds41_dense_cublas_rows(blas, in, weight.data.p, out, m, n, k, weight.dtype == "F32", stream));
      if (rows_verify) rows_verify_call(in, weight.data.p, out, n, k, weight.dtype == "F32", m);
      return;
    }
    for (int r = 0; r < m; ++r)
      CK(ds41_dense_cublas(blas, static_cast<const char *>(in) + r*k*element,
          weight.data.p, static_cast<char *>(out) + r*n*element, 1, n, k,
          weight.dtype == "F32", 1, stream));
  }
}
void bnorm(const std::string &name, const void *in, void *out, int k, int m) {
  hotpath::rms_decode(in,w(name+".weight").data.p,out,m,k,stream);
}
void bhc(const std::string &p, const char *kind, Device &target_pre, int m) {
  if (rows_hc && m > 1) {
    const bool gemv = rows_dense && rows_ok(24, 4 * H, true, m) && aligned256(f32.p) && aligned256(mixes.p);
    CK(ds41_dense_hc_mixes_rows(blas, h.p, w(p + ".hc_" + kind + "_fn").data.as<float>(),
        w(p + ".hc_" + kind + "_scale").data.as<float>(), w(p + ".hc_" + kind + "_base").data.as<float>(),
        target_pre.as<float>(), post.as<float>(), comb.as<float>(), f32.as<float>(), mixes.as<float>(),
        rstd.as<float>(), m, H, 1e-20f, 1e-6f, int(gemv), stream));
    if (gemv && rows_verify)
      rows_verify_call(f32.p, w(p + ".hc_" + kind + "_fn").data.p, mixes.p, 24, 4 * H, true, m);
    return;
  }
  for (int r = 0; r < m; ++r)
    CK(ds41_dense_hc_mixes(blas, h.as<char>(r*HC*H*2),
        w(p + ".hc_" + kind + "_fn").data.as<float>(),
        w(p + ".hc_" + kind + "_scale").data.as<float>(),
        w(p + ".hc_" + kind + "_base").data.as<float>(),
        target_pre.as<float>(r*4*4), post.as<float>(r*4*4),
        comb.as<float>(r*16*4), f32.as<float>(r*HC*H*4),
        mixes.as<float>(r*24*4), rstd.as<float>(r*4),
        1, H, 1e-20f, 1e-6f, stream));
}
// s0ma change 128 (DS41_HC_FUSED=1, rows 1..8): bhc, ds41_dense_hc_pre, the norm and (f32_out) bf16_float in two
// launches. The coefficients' long sums in another order (rounding only); the mix, norm and copy bit for bit.
bool hc_fused_ok(int m) const { return hc_fused && m>=1 && m<=8; }
void hc_site(const std::string &p,const char *kind,Device &target_pre,const Device &incoming,const std::string &norm,
             int m,bool f32_out) {
  const int i=lane_b_active?1:0;
  CK(ds41_dense_hc_fused_mixes(h.p,w(p+".hc_"+kind+"_fn").data.as<float>(),w(p+".hc_"+kind+"_scale").data.as<float>(),
      w(p+".hc_"+kind+"_base").data.as<float>(),target_pre.as<float>(),post.as<float>(),comb.as<float>(),
      hc_part[i].as<float>(),hc_count[i].as<unsigned>(),m,H,1e-20f,1e-6f,stream));
  CK(ds41_dense_hc_pre_norm(h.p,incoming.as<float>(),w(norm+".weight").data.p,x.p,f32_out?f32.as<float>():nullptr,m,H,stream));
}
void bfused_prepare(const std::string &p,const char *kind,Device &new_pre,
                    Device &incoming,const std::string &norm,int m,bool quant) {
  CK(fused->prepare(blas,h.p,w(p+".hc_"+kind+"_fn").data.as<float>(),
      w(p+".hc_"+kind+"_scale").data.as<float>(),w(p+".hc_"+kind+"_base").data.as<float>(),
      incoming.as<float>(),w(norm+".weight").data.p,new_pre.as<float>(),post.as<float>(),
      comb.as<float>(),f32.as<float>(),mixes.as<float>(),rstd.as<float>(),x.p,
      quant?nullptr:f32.as<float>(),quant?aq.p:nullptr,quant?as.p:nullptr,
      m,H,1e-20f,1e-6f,stream));
}
void brope(Device &data, int heads, int dim, int l, int64_t pos, int m,
           bool inverse = false) {
  CK(ds41_dense_rope(data.p, batch_frequencies.as<float>((l>=2?6:0)*64*4),
      m, heads, dim, 64, inverse, stream));
}
// s0ma change 91: the attention core (RoPE, KV ring and global stores, indexer, gather, sparse attention) and the
// output projection apart, so a multi-conversation step runs the core per conversation and the projection once
void battention(int l, int64_t pos, int m) {
  battention_core(l,pos,m,lane_b_active?1:0);
  battention_output(l,m);
}
void battention_output(int l,int m) {
  std::string p = "layers." + std::to_string(l) + ".attn";
  bgraph(p+".output",m,[&]{
    if(dense_wo_a(p,o.p,wo.p,m)) {}   // s0ma change 34: Sero's wo_a slices when loaded
    else if(config.compact_woa)
      CK(ds41_dense_wo_a_compact(o.p,w(p+".wo_a.weight").data.p,w(p+".wo_a.scale").data.p,wo.p,m,1024,4096,8,stream));
    else {
      const void *woa=woa_weight(p+".wo_a");
      for(int r=0;r<m;++r) CK(ds41_dense_cublas(blas,o.as<char>(r*32768*2),
          woa,wo.as<char>(r*8192*2),1,1024,4096,0,8,stream));
    }
    blinear(p+".wo_b",wo.p,y.p,H,8192,m);
  });
}
void battention_core(int l, int64_t pos, int m, int dfly_r0 = 0) {
  std::string p = "layers." + std::to_string(l) + ".attn";
  brope(q,64,512,l,pos,m);
  if(fused) CK(fused->rms_rope(kv.p,w(p+".kv_norm.weight").data.p,kv.p,
      batch_frequencies.as<float>((l>=2?6:0)*64*4),m,512,64,1e-20f,0,stream));
  else brope(kv,1,512,l,pos,m);
  if(fused_pack_ring_on()) {
    CK(ds41_attn_pack_ring_f8_at(kv.p,windows[l].p,position_device.as<int64_t>(),m,RING,stream));
  } else {
    CK(ds41_attn_pack(kv.p,packed.p,m,DS41_SWA_FP8,stream));
    CK(ds41_attn_ring_write_at(packed.p,windows[l].p,528,position_device.as<int64_t>(),m,RING,stream));
  }
  int owner=l<2?-1:l<8?2:l<14?8:l<20?14:20;
  int ratio=l<20?2:1;
  std::array<int32_t,6> lengths{}, block_lengths{};
  for(int r=0;r<m;++r) {
    lengths[r]=owner<0?0:int((pos+r+1)/ratio);
    block_lengths[r]=(lengths[r]+7)/8;
  }
  int n=lengths[m-1], k=std::min(512,n);
  if(globals.count(l)) {
    auto &g=*globals.at(l);
    if(ratio==1) blinear(p+".compressor.wkv",x.p,latent.p,512,H,m);
    else {
      bf16_float(x.p,f32.as<float>(),m*H,stream);
      blinear(p+".compressor.wkv",f32.p,braw_kv.p,512,H,m);
      blinear(p+".compressor.wgate",f32.p,braw_score.p,512,H,m);
      CK(ds41_attn_ring_write_at(braw_kv.p,g.raw_kv.p,512*4,position_device.as<int64_t>(),m,8,stream));
      CK(ds41_attn_ring_write_at(braw_score.p,g.raw_score.p,512*4,position_device.as<int64_t>(),m,8,stream));
      CK(ds41_attn_pool2(g.raw_kv.as<float>(),g.raw_score.as<float>(),
                         latent.p,pos<8?pos:pos%8,m,8,stream));
    }
    bnorm(p+".compressor.norm",latent.p,latent.p,512,m);
    blinear(p+".indexer.wk",latent.p,ik.p,128,512,m);
    if(!fused) bnorm(p+".indexer.k_norm",ik.p,ik.p,128,m);
    const float *cf=ratio==1?batch_frequencies.as<float>(6*64*4):compressed_frequencies.as<float>();
    if(fused) CK(fused->rms_rope(ik.p,w(p+".indexer.k_norm.weight").data.p,ik.p,cf,m,128,64,1e-20f,0,stream));
    else CK(ds41_dense_rope(ik.p,cf,m,1,128,64,0,stream));
    CK(ds41_attn_pack(ik.p,packed_keys.p,m,DS41_INDEX_FP4,stream));
    hotpath::store_groups(packed_keys.p,g.key.p,position_device.as<int64_t>(),m,68,ratio,stream);
    CK(ds41_dense_rope(latent.p,cf,m,1,512,64,0,stream));
    CK(ds41_attn_pack(latent.p,packed_globals.p,m,DS41_GLOBAL_FP4,stream));
    hotpath::store_groups(packed_globals.p,g.kv.p,position_device.as<int64_t>(),m,288,ratio,stream);
  }

  bool index=l==2 || l==8 || l==14 || l==20 || l==24 || l==28 || l==32 || l==36;
  if(index && n) {
    auto &g=*globals.at(owner);
    blinear(p+".indexer.wq_b",qa.p,iq.p,4096,1280,m);
    brope(iq,32,128,l,pos,m);
    CK(ds41_attn_roundtrip(iq.p,m*32,128,DS41_INDEX_FP4,stream));
    blinear(p+".indexer.weights_proj",x.p,iw.p,32,H,m);
    scale_bf16(iw.p,m*32,1.f/64,stream);
    zc(visible.p,ratio==1?lengths1.p:lengths2.p,m*4);
    int scan=l>20?candidate_count:(n>=512?std::min(globals.at(owner)->capacity,(n+255)/256*256):n);
    if(l<=20 && lengths[0]<=1 && n>1) {
      // N=1 has a distinct reference head-sum geometry. Keep that geometry
      // for an early row even when later rows in this verify have N>1.
      for(int r=0;r<m;++r) if(lengths[r])
        CK(ds41_attn_index_scores(iq.as<char>(r*4096*2),g.key.p,iw.as<char>(r*32*2),
            nullptr,visible.as<int32_t>(r*4),scores.as<char>(size_t(r)*scan*2),
            1,lengths[r],stream));
    } else CK(ds41_attn_index_scores(iq.p,g.key.p,iw.p,
        l>20?candidate_ids.as<int32_t>():nullptr,visible.as<int32_t>(),
        scores.p,m,scan,stream));
    if(l==20) {
      int nb=(scan+7)/8, kb=std::min(2048,nb);
      CK(ds41_attn_block_scores(scores.p,visible.as<int32_t>(),blocks.p,m,scan,stream));
      hotpath::lengths_aux(visible.as<int>(),block_visible.as<int>(),m,8,-1,stream);
      CK(ds41_attn_topk(blocks.p,block_visible.as<int32_t>(),
          chosen_blocks.as<int32_t>(),m,nb,kb,top_scratch.p,stream));
      CK(ds41_attn_expand_blocks(chosen_blocks.as<int32_t>(),
          candidate_ids.as<int32_t>(),m,kb,scan,stream));
      candidate_count=kb*8;
    }
    if(l>20) {
      hotpath::lengths_aux(nullptr,block_visible.as<int>(),m,1,scan,stream);
      CK(ds41_attn_topk(scores.p,block_visible.as<int32_t>(),
          candidate_top.as<int32_t>(),m,scan,k,top_scratch.p,stream));
      CK(ds41_attn_remap_topk(candidate_top.as<int32_t>(),candidate_ids.as<int32_t>(),
          top.as<int32_t>(),m,k,scan,stream));
    } else {
      CK(ds41_attn_topk(scores.p,visible.as<int32_t>(),top.as<int32_t>(),
          m,scan,k,top_scratch.p,stream));
    }
    if(dfly2_enabled && (l==28 || l==32 || l==36)) {
      const int s=(l-28)/4;
      char *dst=dfly_pending_top.as<char>((size_t(s)*6+size_t(dfly_r0))*512*4);
      if(k==512) {
        CK(cudaMemcpyAsync(dst,top.p,size_t(m)*512*4,cudaMemcpyDeviceToDevice,stream));
      } else {
        CK(cudaMemsetAsync(dst,0xff,size_t(m)*512*4,stream));
        if(k>0) CK(cudaMemcpy2DAsync(dst,512*4,top.p,size_t(k)*4,size_t(k)*4,size_t(m),cudaMemcpyDeviceToDevice,stream));
      }
    }
  }
  Global *g=owner<0?nullptr:globals.at(owner).get();
  // Until a trailing-padding proof covers every sparse width, early rows use
  // their own exact extent. Once all rows have k=512 the M1..6 kernel runs once.
  bool uniform=pos>0 && std::min(512,int((pos+1)/ratio))==k;
  if(owner<0) uniform=pos>0;
  if(uniform && k && decode_fused_gather_on()) {
    ds41_attn_kv_source src{windows[l].p, RING, g ? g->kv.p : nullptr, g ? g->capacity : 0,
        top.as<int32_t>(), k, 0, position_device.as<int64_t>(), ratio, 128, 0};
    CK(ds41_attn_sparse_qkpv_direct(q.p, &src, w(p+".attn_sink").data.as<float>(),
        o.p, sparse_scores.as<float>(), attn_counts.as<unsigned>(), m, 128+k, 16, stream));
  } else {
    CK(ds41_attn_gather_at(windows[l].p,RING,g?g->kv.p:nullptr,g?g->capacity:0,
        k?top.as<int32_t>():nullptr,k,position_device.as<int64_t>(),m,ratio,
        gather.p,local_idx.as<int32_t>(),stream));
    if(uniform) {
      if(k&&qkpv_on()) CK(ds41_attn_sparse_qkpv(q.p,gather.p,w(p+".attn_sink").data.as<float>(),   // s0ma change 152
          local_idx.as<int32_t>(),o.p,sparse_scores.as<float>(),attn_counts.as<unsigned>(),m,128+k,16,stream));
      else if(k) CK(ds41_attn_sparse_split(q.p,gather.p,w(p+".attn_sink").data.as<float>(),
          local_idx.as<int32_t>(),o.p,sparse_scores.as<float>(),m,128+k,16,stream));
      else CK(ds41_attn_sparse(q.p,gather.p,w(p+".attn_sink").data.as<float>(),
          local_idx.as<int32_t>(),o.p,m,128,16,stream));
    } else for(int r=0;r<m;++r) {
      int kr=owner<0?0:std::min(512,int((pos+r+1)/ratio));
      void *gr=gather.as<char>(size_t(r)*(128+k)*512*2);
      auto *ix=local_idx.as<int32_t>(size_t(r)*(128+k)*4);
      int width=128+kr;
      if(pos+r==0) {
        // Single-token official prefill at position zero, decode layout later.
        CK(ds41_attn_gather_prefill_at(windows[l].p,RING,g?g->kv.p:nullptr,
            g?g->capacity:0,kr?top.as<int32_t>():nullptr,kr,
            position_device.as<int64_t>(),1,ratio,1,gr,ix,stream));
        width=1+kr;
      }
      CK(ds41_attn_sparse(q.as<char>(r*64*512*2),gr,w(p+".attn_sink").data.as<float>(),
          ix,o.as<char>(r*64*512*2),1,width,16,stream));
    }
  }
  if(fused_rope_rt_on()) {
    CK(ds41_attn_inv_rope_roundtrip_f8(o.p,batch_frequencies.as<float>((l>=2?6:0)*64*4),m,stream));
  } else {
    brope(o,64,512,l,pos,m,true);
    CK(ds41_attn_roundtrip(o.p,m,32768,DS41_SWA_FP8,stream));
  }
}
// s0ma change 91: a multi-conversation step's attention at layer l. Each group's core runs on its own rows of the
// step's q, kv, x, qa and o (row views), with its slot's rings and global arenas and its own positions, lengths,
// RoPE rows and layer-20 candidates swapped in; the output projection then runs once over every row.
void battention_multi(int l) {
  for(size_t g=0;g<multi.groups.size();++g) {
    const int r0=multi.row0[g], m=int(multi.groups[g].tokens.size());
    RowView vq(q,size_t(r0)*64*512*2), vkv(kv,size_t(r0)*512*2), vx(x,size_t(r0)*H*2),
        vqa(qa,size_t(r0)*1280*2), vo(o,size_t(r0)*64*512*2);
    multi_set(g,[&]{ with_slot(multi.groups[g].slot,[&]{ battention_core(l,multi.pos[g],m,r0); }); });
  }
  battention_output(l,multi.rows);
}
// Route scores land in a per-lane slice of the pinned step buffer: lane A at 0, lane B below the
// 4 MiB upload staging (lane A's logits copy may run while lane B still routes).
float *lane_scores() const {
  return reinterpret_cast<float *>(static_cast<char *>(host->data())+(lane_b_active?(size_t(3)<<20)+(size_t(1)<<19):0));
}
// s0ma change 18: what layer t's router would read if this layer's routed experts and the attention of the layers up
// to t added nothing. DeepSeek V4 keeps four residual streams; a sublayer reads them mixed with weights the sublayer
// before it computed (bhc's target_pre), then its norm. Layer t's FFN mix comes from layer t's attention mixes, here
// run on the current streams (h, after this layer's attention), then layer t's ffn_norm. Without DS41_LOOKAHEAD_HC
// the lookahead reads this layer's own FFN input (f32: this layer's mix and norm), as published.
const void *lookahead_input(int t,int m) {
  if(!lookahead_hc || t<lookahead_hc) return f32.p;
  const std::string p="layers."+std::to_string(t);
  for(int r=0;r<m;++r)
    CK(ds41_dense_hc_mixes(blas,h.as<char>(size_t(r)*HC*H*2),w(p+".hc_attn_fn").data.as<float>(),
        w(p+".hc_attn_scale").data.as<float>(),w(p+".hc_attn_base").data.as<float>(),
        la_pre.as<float>(r*4*4),la_post.as<float>(r*4*4),la_comb.as<float>(r*16*4),
        la_promoted.as<float>(size_t(r)*HC*H*4),la_mixes.as<float>(r*24*4),la_rstd.as<float>(r*4),
        1,H,1e-20f,1e-6f,stream));
  CK(ds41_dense_hc_pre(h.p,la_pre.as<float>(),la_x.p,m,H,stream));
  bnorm(p+".ffn_norm",la_x.p,la_x.p,H,m);
  bf16_float(la_x.p,la_in.as<float>(),m*H,stream);
  return la_in.p;
}
// s0ma change 83 (profile, lane A): the layer's route gap opens when its route event is recorded
void route_gap_open(int l) {
  if(!config.hotpath_profile || lane_b_active || l<0 || l>=40) return;
  CK(cudaEventRecord(route_gap[l]->start,stream));
  route_gap_first[l]=-1;
}
// Front half of the MoE block: queue the route-score copy (and lookahead) behind the router.
void bmoe_scores(int l,int m) {
  // s0ma change 83: with DS41_GPU_ROUTE the GPU picks the routes, plans them, weighs and gathers the rows here, behind
  // the router; the host's wait (bmoe) is only for the ids it needs for the store demand.
  bool &routed=gpu_routed[lane_b_active];
  routed=gpu_route && exl3 && config.streamed_experts && !lane_b_active && !h1_config().on && m>=1 && m<=6;
  if(routed) {
    hotpath::route_plan(biased.as<float>(),m,ids_device.as<int>(),route_source.as<int>(),route_slots.as<int>(),
        static_cast<int *>(host_alias(lane_scores())),stream);
    if(gpu_route==2) zc(host_alias(lane_scores()+1024),biased.p,m*384*4);   // the scores too, for the check
    CK(cudaEventRecord(route_events[lane_b_active],stream));
    route_gap_open(l);
    if(rows_route && m>1) route_weights_rows(unbiased.as<float>(),ids_device.as<int>(),route.as<float>(),6,m,384,stream);
    else for(int r=0;r<m;++r) route_weights(unbiased.as<float>(r*384*4),
        ids_device.as<int>(r*6*4),route.as<float>(r*6*4),6,stream);
    hotpath::gather_routes_bf16(x.p,route.as<float>(),route_source.as<int>(),
        route_slots.as<int>(),bxh.p,broute.as<float>(),m*6,stream);
  } else {
    zc(host_alias(lane_scores()),biased.p,m*384*4);
    CK(cudaEventRecord(route_events[lane_b_active],stream));
    route_gap_open(l);
  }
  if(lookahead_sync && l+1<40 && !lane_b_active && (m==1 || !lookahead_audit.is_open())) {
    // Score layer l+1's router on this layer's FFN input (f32, every verify row) behind the route
    // copy. The host waits only for the route copy; the prediction is read after this layer's demand.
    CK(cudaEventRecord(lookahead_sync->start,stream));
    const int depth=lookahead_audit.is_open()?3:1;
    for(int d=1;d<=depth && l+d<40;++d) {
      const std::string next="layers."+std::to_string(l+d)+".ffn";
      bgraph(next+".lookahead",m,[&]{
        blinear(next+".gate",lookahead_input(l+d,m),lookahead_router.p,384,H,m);
        CK(ds41_dense_router_scores(lookahead_router.as<float>(),w(next+".gate.bias").data.as<float>(),
            lookahead_unbiased.as<float>(),lookahead_biased.as<float>(),m,384,stream));
      });
      zc(static_cast<float *>(lookahead_host->device_data())+(d-1)*384,lookahead_biased.p,m*384*4);
    }
    const int far_layer=l+lookahead_far_depth;
    if(lookahead_far_depth && far_layer<40 && !lookahead_audit.is_open()) {
      // s0ma change 11: the same graph as layer far_layer-1's own lookahead (same input, same scratch), for the read-ahead
      const std::string next="layers."+std::to_string(far_layer)+".ffn";
      bgraph(next+".lookahead",m,[&]{
        blinear(next+".gate",lookahead_input(far_layer,m),lookahead_router.p,384,H,m);
        CK(ds41_dense_router_scores(lookahead_router.as<float>(),w(next+".gate.bias").data.as<float>(),
            lookahead_unbiased.as<float>(),lookahead_biased.as<float>(),m,384,stream));
      });
      zc(lookahead_far_host->device_data(),lookahead_biased.p,m*384*4);
      lookahead_far_layer=far_layer;
    }
    CK(cudaEventRecord(lookahead_sync->end,stream));
    lookahead_layer=l+1; lookahead_m=m;
  }
}
// s0ma change 47 (H1): verify rows cut mid-forward when their own expert loads cost more than they are worth.
// DS41_H1=1. At layer l, row i's private cost is the price of its experts no row < i uses, by each expert's tier when
// the step began (a snapshot taken before any of this step's demands: VRAM 0, RAM DS41_H1_RAM_MS, NVMe
// DS41_H1_NVME_MS). Rows i.. are cut when row i's cost so far, extrapolated over the layers left and the rows from i
// on, exceeds DS41_H1_THETA x their worth: sum over j >= i of a^j tokens (a = DS41_H1_ACCEPT) at DS41_H1_MS_TOKEN.
// The decision for row i reads rows 0..i only (their inputs are the last token and d_1..d_i), so whether d_(i+1) is
// verified is a stopping time of the drafted prefix: speculative sampling stays exact (novel doc, H1). Row i-1 still
// verifies d_i; if every kept draft passes, the step emits them without a bonus token.
struct H1Config { bool on=false; double theta=2.5, accept=0.73, ms_token=24.0, nvme_ms=1.76, ram_ms=0.32; };
static const H1Config &h1_config() {
  static const H1Config c=[]{
    H1Config h; const char *v=std::getenv("DS41_H1"); h.on=v&&std::string(v)=="1";
    auto num=[](const char *name,double &out){ if(const char *x=std::getenv(name); x&&*x) out=std::stod(x); };
    num("DS41_H1_THETA",h.theta); num("DS41_H1_ACCEPT",h.accept); num("DS41_H1_MS_TOKEN",h.ms_token);
    num("DS41_H1_NVME_MS",h.nvme_ms); num("DS41_H1_RAM_MS",h.ram_ms);
    return h;
  }();
  return c;
}
int h1_cut(int l,int m,const int *selected) {
  const auto &h=h1_config();
  if(!h.on || lane_b_active || m<2 || l>=40 || h1_snap.empty()) return m;
  const double left=40.0/(l+1)-1.0;
  for(int i=1;i<m;++i) {
    double cost=0;
    for(int j=0;j<6;++j) {
      const int e=selected[i*6+j];
      bool shared=false;
      for(int k=0;k<i*6 && !shared;++k) shared=selected[k]==e;
      for(int k=i*6;k<i*6+j && !shared;++k) shared=selected[k]==e;   // a row's six are distinct; kept for safety
      if(shared) continue;
      const uint8_t b=h1_snap[size_t(l)*384+e];
      cost+=(b&1)?0.0:(b&2)?h.ram_ms:h.nvme_ms;
    }
    h1_spent[i]+=cost;
    if(h1_spent[i]<=0) continue;
    double worth=0,a=1;
    for(int j=0;j<m;++j){ if(j>=i) worth+=a; a*=h.accept; }
    if(h1_spent[i]*left*(m-i)>h.theta*worth*h.ms_token) { ++h1_cuts; h1_rows_cut+=m-i; h1_last_m=i; return i; }
  }
  return m;
}
void bmoe(int l,int m) {
  std::string p="layers."+std::to_string(l)+".ffn";
  double t=clock_ms();
  auto *score_host=lane_scores();
  // s0ma change 62: the shared expert needs no routing; queue it before waiting for the route scores, so the GPU has
  // it to run while the host picks and plans this layer's experts (bmoe_streamed then skips it)
  if(config.streamed_experts) bgraph(p+".shared",m,[&]{bshared(p,m);});
  // s0ma change 83: the GPU work queued ahead of the host's plan ends here (profile)
  if(config.hotpath_profile && !lane_b_active && route_gap_first[l]==-1) CK(cudaEventRecord(route_gap[l]->end,stream));
  CK(cudaEventSynchronize(route_events[lane_b_active]));
  route_ms+=clock_ms()-t;
  check_moe_retirement(false);
  double plan_start=clock_ms();
  std::array<int,36> selected{};
  auto host_top6=[&](const float *scores,int *out){
    for(int r=0;r<m;++r) {
      std::array<int,384> order{};
      std::iota(order.begin(),order.end(),0);
      std::partial_sort(order.begin(),order.begin()+6,order.end(),[&](int a,int b){
        return scores[r*384+a]==scores[r*384+b]?a<b:
               scores[r*384+a]>scores[r*384+b];
      });
      std::copy_n(order.begin(),6,out+r*6);
    }
  };
  const bool routed_on_gpu=gpu_routed[lane_b_active];   // s0ma change 83
  const int *gpu_out=reinterpret_cast<const int *>(score_host);
  if(routed_on_gpu) { std::copy_n(gpu_out,m*6,selected.begin()); ++gpu_route_layers; }
  else host_top6(score_host,selected.data());
  if(const int cut=h1_cut(l,m,selected.data()); cut<m) m=cut;   // s0ma change 47 (H1): rows cut..m-1 end here
  auto plan=hotpath::plan_routes(selected.data(),m,l);
  if(routed_on_gpu && gpu_route==2) {   // s0ma change 83: the host's own pick and plan against the GPU's
    std::array<int,36> mine{};
    host_top6(score_host+1024,mine.data());
    bool same=std::equal(mine.begin(),mine.begin()+m*6,selected.begin());
    for(int i=0;i<plan.count;++i) same=same && gpu_out[36+i]==plan.source[i] && gpu_out[72+i]==plan.destination[i];
    if(!same) ++gpu_route_mismatches;
  }
  if(lookahead_audit.is_open() && m==1) {
    auto snap=experts->residency_snapshot();
    lookahead_audit<<audit_pos<<' '<<l;
    for(int j=0;j<6;++j) {
      int e=selected[j]; uint8_t b=snap[size_t(l)*384+e];
      lookahead_audit<<' '<<e<<':'<<((b&1)?0:(b&2)?1:2);
      for(auto &v:audit_pred[l]) {
        auto it=std::find(v.begin(),v.end(),e);
        lookahead_audit<<':'<<(v.empty()?-2:it==v.end()?-1:int(it-v.begin()));
      }
    }
    for(auto &v:audit_pred[l]) {
      lookahead_audit<<" p";
      for(size_t i=0;i<v.size() && i<16;++i) {
        uint8_t b=snap[size_t(l)*384+v[i]];
        lookahead_audit<<((b&1)?0:(b&2)?1:2);
      }
    }
    if(l==0 && audit_pos%32==0) {
      size_t vram=0,ram=0,both=0;
      for(auto b:snap){vram+=b==1;ram+=b==2;both+=b==3;}
      lookahead_audit<<" tiers "<<vram<<' '<<ram<<' '<<both;
    }
    lookahead_audit<<'\n';
    for(auto &v:audit_pred[l]) v.clear();
  }
  if(config.hotpath_profile) step_demands.push_back({
      {"layer",l},{"logical_ids",plan.ids},{"consumer_backend","gpu"}});
  // s0ma change 42: DS41_PROFILE_ROWS=1 adds each row's six experts and their tier at demand (0 VRAM, 1 RAM, 2 NVMe
  // only), for the probe's replay of cutting expensive verify rows (H1). A residency snapshot a layer: profile only.
  static const bool profile_rows=[]{const char*v=std::getenv("DS41_PROFILE_ROWS");return v&&v[0]=='1';}();
  if(config.hotpath_profile && profile_rows) {
    auto snap=experts->residency_snapshot();
    std::vector<int> rows(selected.begin(),selected.begin()+m*6), tiers;
    for(int j=0;j<m*6;++j){uint8_t b=snap[size_t(l)*384+selected[j]];tiers.push_back((b&1)?0:(b&2)?1:2);}
    step_demands.back()["rows"]=rows;
    step_demands.back()["tiers"]=tiers;
  }

  std::vector<ds41::GemmJob> gj,uj,dj;
  for(const auto &e:plan.experts) {
    // EXL3: gathered BF16 rows in, BF16 activations (act) into the down projection.
    if(exl3) gj.push_back({e.id,e.count,bxh.as<uint8_t>(e.begin*H*2),nullptr,gate.as<Bf16>(e.begin*I*2)});
    else gj.push_back({e.id,e.count,bx.as<uint8_t>(e.begin*H),
        bxs.as<uint8_t>(e.begin*H/32),gate.as<Bf16>(e.begin*I*2)});
    uj.push_back(gj.back()); uj.back().output=up.as<Bf16>(e.begin*I*2);
    if(exl3) dj.push_back({e.id,e.count,act.as<uint8_t>(e.begin*I*2),nullptr,compact_down.as<Bf16>(e.begin*H*2)});
    else dj.push_back({e.id,e.count,eq.as<uint8_t>(e.begin*I),
        es.as<uint8_t>(e.begin*I/32),compact_down.as<Bf16>(e.begin*H*2)});
  }
  if(!routed_on_gpu) {   // s0ma change 83: bmoe_scores already did all of this on the GPU
  zc_begin();
  upload(ids_device,selected.data(),m*6*4);
  upload(route_source,plan.source.data(),plan.count*4);
  upload(route_slots,plan.destination.data(),plan.count*4);
  upload(jobs,gj.data(),gj.size()*sizeof(ds41::GemmJob));
  upload(up_jobs,uj.data(),uj.size()*sizeof(ds41::GemmJob));
  upload(down_jobs,dj.data(),dj.size()*sizeof(ds41::GemmJob));
  zc_end();
  if(rows_route && m>1) route_weights_rows(unbiased.as<float>(),ids_device.as<int>(),route.as<float>(),6,m,384,stream);
  else for(int r=0;r<m;++r) route_weights(unbiased.as<float>(r*384*4),
      ids_device.as<int>(r*6*4),route.as<float>(r*6*4),6,stream);
  }
  if(routed_on_gpu) {}
  else if(exl3) hotpath::gather_routes_bf16(x.p,route.as<float>(),route_source.as<int>(),
      route_slots.as<int>(),bxh.p,broute.as<float>(),plan.count,stream);
  else {
    CK(ds41::quantize_mxfp8(x.as<Bf16>(),aq.as<uint8_t>(),as.as<uint8_t>(),m,H,stream));
    hotpath::gather_routes(aq.as<uint8_t>(),as.as<uint8_t>(),route.as<float>(),
        route_source.as<int>(),route_slots.as<int>(),bx.as<uint8_t>(),
        bxs.as<uint8_t>(),broute.as<float>(),plan.count,stream);
  }
  bgate(size_t(l)*hotpath::GateLayout::LayerBytes+hotpath::GateLayout::RouteIds,
        ids_device.p,6*4,m);
  bgate(size_t(l)*hotpath::GateLayout::LayerBytes+hotpath::GateLayout::RouteWeights,
        route.p,6*4,m);
  host_plan_ms+=clock_ms()-plan_start;
  if(config.streamed_experts) {
    bmoe_streamed(p,m,plan,gj,uj,dj);
    return;
  }
  t=clock_ms();
  auto lease=experts->need_now(plan.ids,stream);
  io_ms+=clock_ms()-t;
  try {
    bgraph(p+".experts."+std::to_string(plan.ids.size()),m,[&]{
      CK(expert_gemm_gate_up(jobs.as<ds41::GemmJob>(),up_jobs.as<ds41::GemmJob>(),int(gj.size()),stream,l,m));   // s0ma changes 122, 136
      CK(ds41::swiglu(gate.as<Bf16>(),up.as<Bf16>(),broute.as<float>(),
          act.as<Bf16>(),plan.count,I,10,stream));
      if(!exl3) CK(ds41::quantize_mxfp8(act.as<Bf16>(),eq.as<uint8_t>(),es.as<uint8_t>(),
          plan.count,I,stream));
      CK(expert_gemm(down_jobs.as<ds41::GemmJob>(),int(dj.size()),ds41::Projection::Down,H,I,stream,l,m));   // s0ma change 136: m rows
      hotpath::scatter_routes(compact_down.p,route_slots.as<int>(),down.p,plan.count,stream);
      bshared(p,m);
      CK(ds41::reduce_experts(down.as<Bf16>(),ids_device.as<int32_t>(),
          shared.as<Bf16>(),y.as<Bf16>(),m,6,H,stream));
    });
    retire_experts(lease);
  } catch(...) {
    CK(cudaStreamSynchronize(stream));
    if(lease.owner) experts->retire(std::move(lease),stream);
    throw;
  }
}
// s0ma: DS41_QUANT_REUSE=0 quantizes every projection's input again, as published
static bool quant_reuse() {
  static const bool on = [] { const char *v = std::getenv("DS41_QUANT_REUSE"); return !(v && v[0] == '0'); }();
  return on;
}
void bshared(const std::string &p,int m) {
  blinear(p+".shared_experts.w1",x.p,sg.p,I,H,m);
  blinear(p+".shared_experts.w3",x.p,su.p,I,H,m,quant_reuse());   // s0ma: x is already quantized in aq/as
  CK(ds41::swiglu(sg.as<Bf16>(),su.as<Bf16>(),nullptr,sa.as<Bf16>(),m,I,10,stream));
  blinear(p+".shared_experts.w2",sa.p,shared.p,H,I,m);
}
template<class F> void bgraph(const std::string &key,int m,F f) {
  if(hotpath_capturing) { f(); return; }
  // Lane B owns different scratch addresses, so its graphs never share keys with lane A's.
  const std::string full=std::string(lane_b_active?"laneB.":"")+"batch."+std::to_string(m)+"."+key;
  // s0ma change 100 (DS41_GRAPHS=fixed): a key left eager runs as plain launches, so the fixed keys inside it (the
  // query projections inside attention's body from position 1024) are still captured and replayed
  if(graph_ready && config.trace_dir.empty() && ds41e::graphs_mode()==1 &&
     (!ds41e::fixed_graph_key(full) || graph_failed.count(full))) { ++graph_eager; f(); return; }
  graph(full,[&]{
    hotpath_capturing=true;
    try { f(); } catch(...) { hotpath_capturing=false; throw; }
    hotpath_capturing=false;
  });
}
// Previous verify completed on this stream before the next call. Old scan
// shapes can be destroyed without adding a synchronization. Width and modulo8
// variants remain reusable; rejected-prefix rollback simply recaptures a shape.
void trim_attention_graphs(int layer,int rows,int scan) {
  if(!(config.graphs || ds41e::graphs_mode()==2) || !config.trace_dir.empty()) return;   // (fixed: attention is eager)
  int &previous=attention_scan_bucket[rows-1][layer];
  if(previous==scan) return;
  const auto prefix=std::string(lane_b_active?"laneB.":"")+"batch."+std::to_string(rows)+".layers."+
      std::to_string(layer)+".attention."+std::to_string(previous)+".";
  for(int mod=0;mod<8;++mod)   // (s0ma change 100: and the keys captured with the quantize flag set)
    graph_evictions+=graphs.erase(prefix+std::to_string(mod))+graphs.erase(prefix+std::to_string(mod)+"#q");
  previous=scan;
}
// One verify lane: m consecutive rows starting at pos. The plain path runs a single lane;
// --verify-lanes runs row 0 (lane A) ahead of rows 1.. (lane B) on a second stream.
struct BatchLane { int64_t pos=0; int m=0; std::array<std::vector<int64_t>,2> rowids; };
struct StepMarks { double start=0,io=0,route=0,engram=0,plan=0,enqueue=0; ds41::Stats stats{}; };
StepMarks step_marks(int64_t pos) {
  lookahead_layer=-1; lookahead_far_layer=-1;
  h1_snap.clear();   // s0ma change 47: batch() takes its own snapshot; the pipelined verify never cuts
  audit_pos=pos;
  for(auto &layer:audit_pred) for(auto &v:layer) v.clear();
  StepMarks k;
  // s0ma change 63: the profiler range opens before the A-th verify step's first launch
  if(profile_from>0 && ++verify_count==profile_from && !profiler_open) {
    CK(cudaStreamSynchronize(stream)); CK(cudaProfilerStart()); profiler_open=true;
    std::cerr<<"profiler range: open at verify step "<<verify_count<<"\n";
  }
  k.start=clock_ms(); k.io=io_ms; k.route=route_ms; k.engram=engram_ms;
  k.plan=host_plan_ms; k.enqueue=callback_enqueue_ms;
  if(config.hotpath_profile) {
    k.stats=sample_expert_stats();
    step_demands=Json::array();
  }
  expert_event_index=0;
  if(consumer_readiness) consumer_readiness->reset();
  phase_index=0; phase_names.clear(); upload_cursor=4<<20;
  route_gap_first.fill(-2);   // s0ma change 83
  in_step=true; graph_ready=pos>0;
  canonical_buffers();   // s0ma change 100
  return k;
}
template<class F> void lane_phase(const std::string &name,F call) {
  if(lane_b_active) call(); else phase(name,call);
}
// Per-lane prologue: positions, lengths, RoPE rows, Engram submits and the embedding.
void batch_begin(const int *tokens,int m,int64_t pos,BatchLane &lane) {
  lane.pos=pos; lane.m=m; lane.rowids={};
  upload(position_device,&pos,8);
  upload(batch_tokens,tokens,m*4);
  CK(ds41_attn_lengths(position_device.as<int64_t>(),lengths1.as<int32_t>(),
      lengths2.as<int32_t>(),m,config.max_context,stream));
  hotpath::stage_frequencies(rope.as<float>(),batch_frequencies.as<float>(),
      compressed_frequencies.as<float>(),position_device.as<int64_t>(),m,config.max_context,stream);
  for(int r=0;r<m;++r) {
    auto ids=hash.rows(tokens[r],pos+r);
    for(int e=0;e<2;++e) lane.rowids[e].insert(lane.rowids[e].end(),ids[e].begin(),ids[e].end());
  }
  if(async_engram) {
    engram_tickets[0]=async_engram->submit(1,lane.rowids[0]);
    engram_tickets[1]=async_engram->submit(14,lane.rowids[1]);
  }
  hotpath::embedding(w("embed.weight").data.p,batch_tokens.as<int>(),h.p,
      pre.as<float>(),m,stream);
}
// Front of layer l: Engram, captures, attention, router and the queued route-score copy.
void batch_front(int l,BatchLane &lane) {
  const int64_t pos=lane.pos; const int m=lane.m;
  std::string p="layers."+std::to_string(l);
  if(l==1 || l==14) engram(l,lane.rowids[l==1?0:1],m);
  btrace(pos,m,l,"input",h,HC*H);
  // Lane B's rows start at row 1 of the step's capture slab.
  if(l>=37) hotpath::capture_rows(h.p,capture_slab.as<char>(size_t(lane_b_active)*3*H*2),m,l-37,stream);
  lane_phase("attention",[&]{
    int ratio=l<20?2:1;
    int n=l<2?0:int((pos+m)/ratio);
    int scan=n>=512?std::min(config.max_context/ratio,(n+255)/256*256):n;
    auto key=p+".attention."+std::to_string(scan)+"."+std::to_string(pos%8);
    if(l==20 && !multi.active) candidate_count=std::min(2048,(scan+7)/8)*8;
    auto attention_body=[&]{
    bgraph(p+".query",m,[&]{
      l2_prefetch_begin(l);   // s0ma change 127: the layer's dense tensors into L2 on a side stream
      size_t base=size_t(l)*hotpath::GateLayout::LayerBytes;
      bgate(base+hotpath::GateLayout::Input,h.p,hotpath::GateLayout::hc_bytes,m);
      bgate(base+hotpath::GateLayout::IncomingPre,pre.p,16,m);
      if(fused) bfused_prepare(p,"attn",att_pre,pre,p+".attn_norm",m,true);
      else if(hc_fused_ok(m)) hc_site(p,"attn",att_pre,pre,p+".attn_norm",m,false);   // s0ma change 128
      else {
        bhc(p,"attn",att_pre,m);
        CK(ds41_dense_hc_pre(h.p,pre.as<float>(),x.p,m,H,stream));
        bnorm(p+".attn_norm",x.p,x.p,H,m);
      }
      auto a=p+".attn";
      blinear(a+".wq_a",x.p,qa.p,1280,H,m,bool(fused));
      // s0ma: without the fused library wkv reads the same x: run it now, while aq/as still hold x's quantization
      // (wq_b requantizes qa into them). Each projection's inputs and outputs are unchanged.
      const bool early_kv=!fused&&quant_reuse();
      if(early_kv) blinear(a+".wkv",x.p,kv.p,512,H,m,true);
      if(fused) CK(fused->norm(qa.p,nullptr,w(a+".q_norm.weight").data.p,qa.p,nullptr,aq.p,as.p,m,1280,1e-20f,stream));
      else bnorm(a+".q_norm",qa.p,qa.p,1280,m);
      blinear(a+".wq_b",qa.p,q.p,32768,1280,m,bool(fused));
      if(!early_kv) blinear(a+".wkv",x.p,kv.p,512,H,m);
      if(!fused) bnorm(a+".kv_norm",kv.p,kv.p,512,m);
      bgate(base+hotpath::GateLayout::AttnPre,att_pre.p,16,m);
      bgate(base+hotpath::GateLayout::AttnPost,post.p,16,m);
      bgate(base+hotpath::GateLayout::AttnComb,comb.p,64,m);
      l2_prefetch_end(l);   // s0ma change 127: the side stream joins back
    });
    btrace(pos,m,l,"attn_input",x,H);
    if(multi.active) battention_multi(l); else battention(l,pos,m);   // s0ma change 91
    btrace(pos,m,l,"attn_output",y,H);
    CK(ds41_dense_hc_post(y.p,h.p,post.as<float>(),comb.as<float>(),next_h.p,m,H,stream));
    };
    if(pos>=1024 && !multi.active) {   // (s0ma change 91: a multi step's attention runs eagerly)
      trim_attention_graphs(l,m,scan);
      bgraph(key,m,attention_body);
    }
    else attention_body();
    std::swap(h,next_h);
  });
  bgraph(p+".route",m,[&]{
    size_t base=size_t(l)*hotpath::GateLayout::LayerBytes;
    bgate(base+hotpath::GateLayout::AfterAttn,h.p,hotpath::GateLayout::hc_bytes,m);
    if(fused) bfused_prepare(p,"ffn",ffn_pre,att_pre,p+".ffn_norm",m,false);
    else if(hc_fused_ok(m)) hc_site(p,"ffn",ffn_pre,att_pre,p+".ffn_norm",m,true);   // s0ma change 128
    else {
      bhc(p,"ffn",ffn_pre,m);
      CK(ds41_dense_hc_pre(h.p,att_pre.as<float>(),x.p,m,H,stream));
      bnorm(p+".ffn_norm",x.p,x.p,H,m);
      bf16_float(x.p,f32.as<float>(),m*H,stream);
    }
    blinear(p+".ffn.gate",f32.p,router.p,384,H,m);
    CK(ds41_dense_router_scores(router.as<float>(),w(p+".ffn.gate.bias").data.as<float>(),
        unbiased.as<float>(),biased.as<float>(),m,384,stream));
    bgate(base+hotpath::GateLayout::FfnPre,ffn_pre.p,16,m);
    bgate(base+hotpath::GateLayout::FfnPost,post.p,16,m);
    bgate(base+hotpath::GateLayout::FfnComb,comb.p,64,m);
  });
  btrace(pos,m,l,"ffn_input",x,H);
  bmoe_scores(l,m);
}
// Back of layer l: route sync, expert demand and reduction, FFN HC post.
void batch_back(int l,BatchLane &lane) {
  lane_phase("moe",[&]{
    const int64_t cuts=h1_cuts;
    bmoe(l,lane.m);
    if(h1_cuts!=cuts) lane.m=h1_last_m;   // s0ma change 47 (H1): the step goes on with rows 0..m'-1
    const int m=lane.m;
    memory_add(l,x.p,y.p,m);   // the name adapter
    btrace(lane.pos,m,l,"ffn_output",y,H);
    CK(ds41_dense_hc_post(y.p,h.p,post.as<float>(),comb.as<float>(),next_h.p,m,H,stream));
    std::swap(h,next_h); std::swap(pre,ffn_pre);
  });
}
// Final norm and head for one lane; its logits land at host row `row`.
void batch_head(BatchLane &lane,int row) {
  const int m=lane.m;
  btrace(lane.pos,m,40,"output",h,HC*H);
  lane_phase("head",[&]{ bgraph("head",m,[&]{
    bgate(hotpath::GateLayout::final_h,h.p,hotpath::GateLayout::hc_bytes,m);
    bgate(hotpath::GateLayout::final_pre,pre.p,16,m);
    if(fused) CK(fused->norm(h.p,pre.as<float>(),w("norm.weight").data.p,x.p,f32.as<float>(),nullptr,nullptr,m,H,1e-20f,stream));
    else if(hc_fused_ok(m))   // s0ma change 128: the mix, the final norm and the FP32 copy in one launch (exact)
      CK(ds41_dense_hc_pre_norm(h.p,pre.as<float>(),w("norm.weight").data.p,x.p,f32.as<float>(),m,H,stream));
    else {
      CK(ds41_dense_hc_pre(h.p,pre.as<float>(),x.p,m,H,stream));
      bnorm("norm",x.p,x.p,H,m);
      bf16_float(x.p,f32.as<float>(),m*H,stream);
    }
    if(dfly2_enabled)
      CK(cudaMemcpyAsync(dfly_pending_hidden.as<char>(size_t(row)*H*2),x.p,size_t(m)*H*2,cudaMemcpyDeviceToDevice,stream));
    if(sero_head(x.p,logits.p,m,stream)) {}   // s0ma change 43: Sero's K4 head
    else if(fused_head) fused_head_logits(f32.p,logits.p,m);
    else blinear("head",f32.p,logits.p,V,H,m);
  }); });
  zc(host_alias(static_cast<float *>(host->data())+size_t(row)*V),logits.p,size_t(m)*V*4);
  if(vlogits.p)   // s0ma change 29: a device copy for acceptance there; lane B writes its rows on its own stream
    CK(cudaMemcpyAsync(static_cast<float *>(vlogits.p)+size_t(row)*V,logits.p,size_t(m)*V*4,cudaMemcpyDeviceToDevice,stream));
}
std::vector<std::vector<float>> batch_finish(int64_t pos,int m,const StepMarks &k) {
  const double start=k.start; const double io_before=k.io, route_before=k.route,
      engram_before=k.engram, plan_before=k.plan, enqueue_before=k.enqueue;
  const ds41::Stats &stats_before=k.stats;
  auto *output=static_cast<float *>(host->data());
  if(config.hotpath_gate) {
    size_t stride=hotpath::GateLayout::row_bytes;
    CK(cudaMemcpy(gate_host.data(),gate_slab.p,m*stride,cudaMemcpyDeviceToHost));
    gate_rows.resize(m);
    for(int r=0;r<m;++r)
      gate_rows[r].assign(gate_host.begin()+r*stride,gate_host.begin()+(r+1)*stride);
  }
  std::map<std::string,double> step_phases;
  for(size_t i=0;i<phase_index;++i) {
    float ms; CK(cudaEventElapsedTime(&ms,phases[i]->start,phases[i]->end));
    measured[phase_names[i]]+=ms;
    if(config.hotpath_profile) step_phases[phase_names[i]]+=ms;
  }
  double elapsed=clock_ms()-start;
  total_ms+=elapsed; in_step=false;
  if(config.hotpath_profile) {
    double compute=0;
    for(size_t i=0;i<expert_event_index;++i) {
      float ms; CK(cudaEventElapsedTime(&ms,expert_events[i]->start,expert_events[i]->end)); compute+=ms;
    }
    auto after=sample_expert_stats();
    Json step={{"begin_position",pos},{"rows",m},{"wall_ms",elapsed},
        {"expert_stream_segments_ms",compute},{"need_host_ms",io_ms-io_before},
        {"route_wait_ms",route_ms-route_before},{"engram_read_ms",engram_ms-engram_before},
        {"host_route_plan_ms",host_plan_ms-plan_before},{"callback_enqueue_ms",callback_enqueue_ms-enqueue_before},
        {"vram_hits",after.hits-stats_before.hits},{"host_hits",after.host_hits-stats_before.host_hits},
        {"nvme_misses",after.nvme_misses-stats_before.nvme_misses},
        {"h2d_bytes",after.h2d_bytes-stats_before.h2d_bytes},
        {"nvme_bytes",after.nvme_bytes-stats_before.nvme_bytes}};
    {   // s0ma change 83: the route gaps (see route_gap)
      double gap=0,queued=0; int layers=0;
      for(int l=0;l<40;++l) {
        const int e=route_gap_first[l];
        if(e<0 || size_t(e)>=expert_event_index) continue;
        float a=0,b=0;
        CK(cudaEventElapsedTime(&a,route_gap[l]->start,expert_events[e]->start));
        CK(cudaEventElapsedTime(&b,route_gap[l]->start,route_gap[l]->end));
        gap+=a; queued+=b; ++layers;
      }
      step["route_gap_ms"]=gap; step["route_gap_queued_ms"]=queued; step["route_gap_layers"]=layers;
    }
    step["moe_delta"]=hotpath::moe_delta(stats_before,after,true);
    step["stream_phase_ms_including_stalls"]=step_phases;
    step["demand_calls"]=std::move(step_demands);
    if(consumer_readiness && config.streamed_experts)
      step["consumer_readiness"]=consumer_readiness->collect();
    step["cpu_only_experts"]=0;
    step["moe_demand_grouping"]="sorted unique logical-ID union per layer/verify";
    if(profile_from>0) step["profiler_range"]=profiler_open;   // s0ma change 63
    if(profile_steps.size()==4096) profile_steps.erase(profile_steps.begin());
    profile_steps.push_back(std::move(step));
  }
  // s0ma change 63: and closes after the B-th (every launch of this step has completed: the stream was synchronized)
  if(profiler_open && verify_count>=profile_to) {
    CK(cudaDeviceSynchronize()); CK(cudaProfilerStop()); profiler_open=false; profile_from=-1;
    std::cerr<<"profiler range: closed after verify step "<<verify_count<<"\n";
  }
  std::vector<std::vector<float>> result;
  for(int r=0;r<m;++r) result.emplace_back(output+r*V,output+(r+1)*V);
  return result;
}
std::vector<std::vector<float>> batch(const std::vector<int> &tokens,int64_t pos) {
  int m=int(tokens.size());
  auto marks=step_marks(pos);
  // s0ma change 47 (H1): each expert's tier before any of this step's demands (bit 0 VRAM, bit 1 RAM)
  h1_spent.fill(0);
  if(h1_config().on && m>1) h1_snap=experts->residency_snapshot(); else h1_snap.clear();
  BatchLane lane;
  batch_begin(tokens.data(),m,pos,lane);
  for(int l=0;l<40;++l) { batch_front(l,lane); batch_back(l,lane); }
  batch_head(lane,0);
  CK(cudaStreamSynchronize(stream));
  return batch_finish(pos,lane.m,marks);
}
// s0ma change 91: the multi-conversation step's prologue: every row's token and embedding, each group's positions,
// lengths and RoPE rows (in its own set), and each row's Engram n-grams from its own conversation's history
void batch_begin_multi(BatchLane &lane) {
  std::vector<int> tokens;
  for(auto &g:multi.groups) tokens.insert(tokens.end(),g.tokens.begin(),g.tokens.end());
  const int m=int(tokens.size());
  lane.pos=multi.pos[0]; lane.m=m; lane.rowids={};
  upload(batch_tokens,tokens.data(),size_t(m)*4);
  for(size_t g=0;g<multi.groups.size();++g) {
    const int mg=int(multi.groups[g].tokens.size());
    const int64_t pos=multi.pos[g];
    multi_set(g,[&]{
      upload(position_device,&pos,8);
      CK(ds41_attn_lengths(position_device.as<int64_t>(),lengths1.as<int32_t>(),
          lengths2.as<int32_t>(),mg,config.max_context,stream));
      hotpath::stage_frequencies(rope.as<float>(),batch_frequencies.as<float>(),
          compressed_frequencies.as<float>(),position_device.as<int64_t>(),mg,config.max_context,stream);
    });
    with_slot(multi.groups[g].slot,[&]{
      for(int r=0;r<mg;++r) {
        auto ids=hash.rows(multi.groups[g].tokens[size_t(r)],pos+r);
        for(int e=0;e<2;++e) lane.rowids[e].insert(lane.rowids[e].end(),ids[e].begin(),ids[e].end());
      }
    });
  }
  if(async_engram) {
    engram_tickets[0]=async_engram->submit(1,lane.rowids[0]);
    engram_tickets[1]=async_engram->submit(14,lane.rowids[1]);
  }
  hotpath::embedding(w("embed.weight").data.p,batch_tokens.as<int>(),h.p,pre.as<float>(),m,stream);
}
std::vector<std::vector<float>> batch_multi() {
  auto marks=step_marks(multi.pos[0]);
  h1_spent.fill(0); h1_snap.clear();
  BatchLane lane;
  batch_begin_multi(lane);
  for(int l=0;l<40;++l) { batch_front(l,lane); batch_back(l,lane); }
  batch_head(lane,0);
  CK(cudaStreamSynchronize(stream));
  return batch_finish(multi.pos[0],lane.m,marks);
}
// Lane B runs on swapped-in spare scratch, its own stream and cuBLAS handle. Captured graphs and
// enqueued work hold raw pointers, so swapping the owning members between enqueues is safe.
void swap_lane() {
  for(auto &slot:lane_slots) std::swap(*slot.first,slot.second);
  std::swap(stream,lane_stream);
  std::swap(blas,lane_blas);
  std::swap(candidate_count,lane_candidate_count);
  std::swap(attention_scan_bucket,lane_scan_bucket);
  std::swap(engram_tickets,lane_engram_tickets);
  lane_b_active=!lane_b_active;
}
void ensure_lanes() {
  if(lane_stream) return;
  if(fused || config.hotpath_gate || !config.trace_dir.empty() || lookahead_sync)
    throw std::invalid_argument("--verify-lanes excludes --fuse-library, gate capture, tracing and lookahead");
  CK(cudaStreamCreateWithFlags(&lane_stream,cudaStreamNonBlocking));
  if(cublasCreate(&lane_blas)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate (lane B)");
  pdl_workspace(lane_blas,lane_stream,pdl_lane_workspace);   // s0ma change 36
  splitk_scratch(1);   // s0ma change 40: lane B's own expert split-K scratch
  if(dense_split_partial[0].bytes) {   // s0ma change 37: lane B's own split-K scratch
    dense_split_partial[1].resize(dense_split_partial[0].bytes);
    dense_split_counts[1].resize(dense_split_counts[0].bytes);
    CK(cudaMemset(dense_split_counts[1].p,0,dense_split_counts[1].bytes));
  }
  for(auto &e:lane_att_events) CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&lane_entry,cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&lane_exit,cudaEventDisableTiming));
  size_t total=0;
  std::vector<Device *> members{&h,&next_h,&x,&y,&f32,&pre,&att_pre,&ffn_pre,&post,&comb,
      &mixes,&rstd,&qa,&q,&kv,&latent,&ik,&iq,&iw,&packed,&gather,&local_idx,
      &o,&wo,&attn_scores,&aq,&as,&gate,&up,&act,&eq,&es,&down,&shared,&sg,&su,&sa,
      &jobs,&up_jobs,&down_jobs,&ids_device,&route,&router,&unbiased,&biased,
      &logits,&scores,&top,&visible,&position_device,&blocks,&block_visible,&chosen_blocks,
      &candidate_ids,&candidate_top,&top_scratch,&rows_raw,&scales_raw,&rows_bf,&engram_kv,
      &rows_interleaved,&braw_kv,&braw_score,&batch_tokens,&route_source,&route_slots,
      &bx,&bxs,&broute,&bxh,&compact_down,&sparse_scores,&attn_counts,&work_jobs,&work_up_jobs,&work_down_jobs,
      &work_rows,&batch_frequencies,&compressed_frequencies,&lengths1,&lengths2,
      &packed_keys,&packed_globals};
  if(woa_scratch.bytes) members.push_back(&woa_scratch);
  for(Device *d:members) {
    if(d->mapped_host) throw std::logic_error("lane scratch must be device memory");
    Device spare; spare.resize(d->bytes); total+=d->bytes;
    if(d==&attn_counts) CK(cudaMemset(spare.p,0,spare.bytes));   // s0ma change 152: counts start zeroed
    lane_slots.emplace_back(d,std::move(spare));
  }
  std::cerr<<"verify lanes: lane B scratch "<<total/1048576.0<<" MiB\n";
}
// Pipelined verify: lane A (row 0) never waits for lane B; lane B's attention at layer l waits
// for lane A's front of layer l (KV ring, compressor and global-store writes). While the host
// blocks on one lane's expert demand, the GPU runs the other lane's queued work.
std::vector<std::vector<float>> batch_lanes(const std::vector<int> &tokens,int64_t pos) {
  const int m=int(tokens.size());
  ensure_lanes();
  auto marks=step_marks(pos);
  swap_lane(); canonical_buffers(); swap_lane();   // s0ma change 100: lane B's pairs too
  BatchLane a,b;
  CK(cudaEventRecord(lane_entry,stream));
  batch_begin(tokens.data(),1,pos,a);
  swap_lane();
  CK(cudaStreamWaitEvent(stream,lane_entry,0));
  batch_begin(tokens.data()+1,m-1,pos+1,b);
  swap_lane();
  auto front_b=[&](int l){
    swap_lane();
    CK(cudaStreamWaitEvent(stream,lane_att_events[l],0));
    batch_front(l,b);
    swap_lane();
  };
  try {
    batch_front(0,a); CK(cudaEventRecord(lane_att_events[0],stream));
    front_b(0);
    for(int l=0;l<40;++l) {
      batch_back(l,a);
      if(l+1<40) { batch_front(l+1,a); CK(cudaEventRecord(lane_att_events[l+1],stream)); }
      swap_lane(); batch_back(l,b); swap_lane();
      if(l+1<40) front_b(l+1);
    }
    batch_head(a,0);
    swap_lane(); batch_head(b,1); CK(cudaEventRecord(lane_exit,stream)); swap_lane();
  } catch(...) {
    if(lane_b_active) swap_lane();
    throw;
  }
  // Later work on the main stream (commit, rollback, drafter) orders after lane B.
  CK(cudaStreamWaitEvent(stream,lane_exit,0));
  CK(cudaStreamSynchronize(stream));
  return batch_finish(pos,m,marks);
}
