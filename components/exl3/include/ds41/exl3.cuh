#pragma once
#include <ds41/kernels.cuh>

namespace ds41 {
// K=2..5 (exl3_set_bits; s0ma changes 12 and 15), mul1 EXL3. DeviceExpert weights are [K/16,N/16,16*bits] uint16 (48 for K3, 32 for K2);
// each scale pointer holds suh[K] followed immediately by svh[N], both FP16.
// GemmJob::x is BF16 [tokens,K], output BF16 [tokens,N]. x_scale is ignored.
// Device-resident jobs/table are reread on every invocation and graph replay.
// Dimensions must be positive multiples of 128; k <= 8192 (s0ma change 34; grouped_exl3_var: k <= 5120). No scratch.
// Decode supports k=128,256,1280,2304,4096,5120,8192 (k=8192: jobs of at most 4 rows); prefill supports any such multiple.
// Required DS41 dimensions: gate/up k=5120,n=2304; down k=2304,n=5120.
// Trellis addresses need 4-byte alignment, BF16/FP16 addresses 2-byte alignment.
// Decode tokens: 1..8. Prefill tokens: 1..max_tokens, max_tokens <= 256.
cudaError_t grouped_exl3(const DeviceExpert* table, const GemmJob* jobs, int count,
                         Projection projection, int n, int k, cudaStream_t stream);
cudaError_t grouped_exl3_prefill(const DeviceExpert* table, const GemmJob* jobs, int count,
                         Projection projection, int n, int k, int max_tokens, cudaStream_t stream);
// The bank's bits per weight, 3 (default) or 2: set once, before any launch or graph capture; every launch after
// it decodes that width. Not thread-safe against concurrent launches (the engine sets it at load).
cudaError_t exl3_set_bits(int bits);
int exl3_bits();
// s0ma change 12: the same launches at an explicit width (2 or 3), for a bank whose layers differ in width.
cudaError_t grouped_exl3_bits(const DeviceExpert* table, const GemmJob* jobs, int count,
                              Projection projection, int n, int k, int bits, cudaStream_t stream);
cudaError_t grouped_exl3_prefill_bits(const DeviceExpert* table, const GemmJob* jobs, int count,
                              Projection projection, int n, int k, int max_tokens, int bits, cudaStream_t stream);
// s0ma change 15: widths 2..5 (K4: 32 words a tile; K5: 40, as exllamav3's dq_dispatch<5>). grouped_exl3_var launches
// jobs of mixed widths at once: CTA y decodes at bits[jobs[y].expert] (a device array indexed by expert id).
// s0ma change 34 (N1): one dense tensor, table[job.expert] (its gate and gate_scale views), the job by value so a
// captured graph holds it. Decode: job.tokens 1..8 (1..4 for k=8192), k in 128, 256, 1280, 2304, 5120, 8192;
// prefill: 1..256 rows, any k multiple of 128 up to 8192. bits 2..5. x_stride/out_stride: the rows' strides in
// elements, 0 for k and n (a slice of wider rows otherwise; decode also takes k=4096, 0xSero's wo_a groups).
// Decode also runs `groups` tensors at consecutive table entries in one launch: group g is entry job.expert + g, reads
// job.x + g*group_x and writes job.output + g*group_out (elements); 0xSero's wo_a slices.
// s0ma change 37: with scratch (partial: exl3_dense_splitk_floats() floats; counts: groups*n/128 zeroed slots, left
// zeroed), a tensor of few column tiles runs with its K split across CTAs, partials added in a fixed order.
cudaError_t exl3_dense(const DeviceExpert* table, GemmJob job, int n, int k, int bits, cudaStream_t stream,
                       int x_stride = 0, int out_stride = 0, int groups = 1, int group_x = 0, int group_out = 0,
                       float* partial = nullptr, size_t partial_floats = 0, unsigned* counts = nullptr,
                       size_t count_slots = 0);
size_t exl3_dense_splitk_floats(int n, int k, int groups);
// s0ma change 150: exl3_dense's split-K launches at chunk 1024 of jobs of 1..4 rows, for the widths in bits_mask
// (1 << 5 for K5, | 1 << 4 for K4), through decode_splitk_smem: warps across a tile a CTA wn (1, 2 or 4) and slices in
// flight a warp stages (4 or 6). Bit-identical to the default kernels. The engine reads DS41_EXL3_DENSE_SMEM ("5" or
// "45"), DS41_EXL3_DENSE_SMEM_WN and DS41_EXL3_DENSE_SMEM_ST once; this overrides them (bits_mask 0: off).
// s0ma change 155: by default K5 runs WN 2 ST 4 and K4 WN 4 ST 4 (the fastest of dense_smem_check on this card);
// the variables, or a wn/stages given here, set both widths.
void exl3_dense_smem_config(int bits_mask, int wn, int stages);
// s0ma change 40: the routed experts' grouped launch with K split across CTAs (partials summed in a fixed order; the
// same products in another order). bits: a device width per expert id, or nullptr and `uniform`. Scratch as above:
// exl3_var_splitk_floats() floats and count*n/128 zeroed slots, left zeroed. Without enough, the unsplit launch.
size_t exl3_var_splitk_floats(int n, int k, int count);
cudaError_t grouped_exl3_splitk(const DeviceExpert* table, const GemmJob* jobs, int count, Projection projection, int n,
                                int k, const uint8_t* bits, int uniform, float* partial, size_t partial_floats,
                                unsigned* counts, size_t count_slots, cudaStream_t stream);
// s0ma change 37: prefill as exllamav3 does it for many rows: W [k, n] FP16 decoded from table[index] (row = input
// feature), the rows rotated into FP16 [rows, k], the caller's FP16 GEMM into FP32 [rows, n], then rotated and scaled
// into BF16 (out_stride 0: n).
cudaError_t exl3_dense_reconstruct(const DeviceExpert* table, int index, int n, int k, int bits, half* w, cudaStream_t stream);
cudaError_t exl3_dense_rotate_in(const DeviceExpert* table, int index, const __nv_bfloat16* x, int rows, int k,
                                 int x_stride, half* a, cudaStream_t stream);
cudaError_t exl3_dense_rotate_out(const DeviceExpert* table, int index, const float* c, int rows, int n, int k,
                                  __nv_bfloat16* out, int out_stride, cudaStream_t stream);
// s0ma change 82: the same for one projection of a routed expert: its weights decoded once into FP16 [k, n] (as
// prefill_rot reads them tile by tile), and the caller's FP32 GEMM result rotated and scaled into BF16 as prefill_rot
// ends. With exl3_prefill_rotate's rows as A, a cuBLAS FP16 GEMM with FP32 sums between them gives prefill_rot's
// products summed in another order.
cudaError_t exl3_expert_reconstruct(const DeviceExpert* table, ExpertId id, Projection p, int n, int k, int bits,
                                    half* w, cudaStream_t stream);
cudaError_t exl3_expert_rotate_out(const DeviceExpert* table, ExpertId id, Projection p, const float* c, int rows,
                                   int n, int k, __nv_bfloat16* out, int out_stride, cudaStream_t stream);
// s0ma change 68: an expert's prefill with its rows rotated once. exl3_prefill_rotate writes job[0]'s rows (BF16,
// row stride k) rotated with projection p0's input scales into a0 and, if a1, with p1's into a1: FP16 [rows, k], as
// grouped_exl3_prefill rotates them. exl3_prefill_rotated is grouped_exl3_prefill_bits for count 1 and max_tokens rows
// with A read from those rows: the same results bit for bit. rows 1..256; a 16-byte aligned.
cudaError_t exl3_prefill_rotate(const DeviceExpert* table, const GemmJob* job, Projection p0, Projection p1, int k,
                                int rows, half* a0, half* a1, cudaStream_t stream);
cudaError_t exl3_prefill_rotated(const DeviceExpert* table, const GemmJob* job, Projection p, int n, int k, int rows,
                                 int bits, const half* a, cudaStream_t stream);
// s0ma change 76: the two above for `count` jobs in one launch: job y's rows (j0[y].tokens <= max_rows <= 256, from
// j0[y].x) rotated into j0[y].x_scale (and j1[y].x_scale with p1's scales), FP16 [tokens, k]; then each job's
// projection read from its x_scale. Per job the same bits as exl3_prefill_rotate / exl3_prefill_rotated.
cudaError_t exl3_prefill_rotate_group(const DeviceExpert* table, const GemmJob* j0, const GemmJob* j1, int count,
                                      Projection p0, Projection p1, int k, int max_rows, cudaStream_t stream);
cudaError_t exl3_prefill_rotated_group(const DeviceExpert* table, const GemmJob* jobs, int count, Projection p, int n,
                                       int k, int max_rows, int bits, cudaStream_t stream);
/* Combined Gate+Up prefill launch for `count` same-width jobs (doubles CTA parallelism on narrow waves; bit-exact). */
cudaError_t exl3_prefill_rotated_gu_group(const DeviceExpert* table, const GemmJob* gate_jobs, const GemmJob* up_jobs,
                                          int count, int n, int k, int max_rows, int bits, cudaStream_t stream);
/* 2-CTA/SM low-register streaming prefill_rot_v2 toggle (bit-identical to prefill_rot; env DS41_EXL3_PREFILL_V2=1). */
void exl3_prefill_v2_config(int enabled);
cudaError_t exl3_dense_prefill(const DeviceExpert* table, GemmJob job, int n, int k, int bits, cudaStream_t stream,
                               int x_stride = 0, int out_stride = 0);
// s0ma change 43: exl3_dense's decode (no split, no groups) writing FP32 rows: job.output points to floats and
// out_stride counts floats. The values are those the BF16 launch rounds. Decode rows: 1..8 (1..4 for k = 8192).
// s0ma change 151: columns > 0 (a multiple of 128, at most n) computes only each row's first `columns` outputs, each
// as the full launch computes it (the drafter's DS41_SPARK_VOCAB_CUT).
cudaError_t exl3_dense_f32(const DeviceExpert* table, GemmJob job, int n, int k, int bits, cudaStream_t stream,
                           int x_stride = 0, int out_stride = 0, int columns = 0);
cudaError_t grouped_exl3_var(const DeviceExpert* table, const GemmJob* jobs, int count,
                             Projection projection, int n, int k, const uint8_t* bits, cudaStream_t stream, int max_tokens = 8);
// s0ma change 122: gate (gate_jobs) and up (up_jobs) of the same `count` experts in one launch, k 5120: each CTA the
// same work as grouped_exl3_var's. DS41_EXL3_PF=8 (read once) doubles the decode kernels' loads in flight; exact.
cudaError_t grouped_exl3_var_gu(const DeviceExpert* table, const GemmJob* gate_jobs, const GemmJob* up_jobs, int count,
                                int n, int k, const uint8_t* bits, cudaStream_t stream, int max_tokens = 8);
// s0ma change 127: device memory ranges brought into L2 ahead of the kernels that read them (cp.async.bulk.prefetch),
// range 0 first; policy 1 plain, 2 evict_last. ranges is a device array of `count` (1..64) entries, 16-byte aligned
// starts (a tail under 16 bytes is skipped). A hint: nothing computed changes. DS41_EXL3_DENSE_PF=8 (read once) keeps 8
// slices a warp in flight in the dense decode kernels (exl3_dense, exl3_dense_f32), 4 otherwise; exact.
struct L2Range { const void* p; uint64_t bytes; };
// s0ma change 136: max_tokens on grouped_exl3_var and grouped_exl3_var_gu is the most rows any job of the launch has
// (default 8); with DS41_EXL3_OCC2=1 and max_tokens <= 4 the kernels run two CTAs to an SM. Exact.
cudaError_t exl3_l2_prefetch(const L2Range* ranges, int count, int policy, int ctas, cudaStream_t stream);
}
