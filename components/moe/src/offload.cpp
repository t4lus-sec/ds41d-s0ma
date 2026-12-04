#include "ds41/offload.hpp"
#include "ds41/gds_reader.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#undef near
#undef far
#undef small
#undef interface
#undef ERROR
#undef DELETE
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace ds41 {
namespace {
void ck(cudaError_t rc) {   // s0ma change 108: the error is also taken off the runtime's last-error slot
    if (rc != cudaSuccess) { (void)cudaGetLastError(); throw std::runtime_error(cudaGetErrorString(rc)); } }
using Clock = std::chrono::steady_clock;
uint64_t ns(Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
}
struct OffloadStore::Impl {
    Config cfg;
    CachePolicy policy_options;
    bool placed=false;
    std::unique_ptr<DriftPolicy> drift;
    std::ofstream policy_audit;
    std::vector<SlotPool::Allocation> audit_ram;
    uint64_t audit_call=0;
    bool chunk_upload=false;
    // Opt-in exclusive RAM tier (DS41_MOE_DEMOTE=1). Decode demand keeps `demote_reserve` VRAM
    // slots free: policy victims drain into them, and a victim not already in RAM is copied
    // back (D2H on its own stream) into a RAM slot held until the copy lands. NVMe misses in
    // decode are staged instead of admitted to RAM; RAM evicts VRAM-resident duplicates first.
    bool demote=false;
    size_t demote_reserve=16;
    bool demote_eager=false;
    cudaStream_t demote_stream=nullptr;
    struct Drain { size_t slot; ExpertId id; cudaEvent_t event; std::vector<SlotPool::Allocation> held; };
    std::deque<Drain> draining;
    std::unordered_map<ExpertId,cudaEvent_t> demoting;
    // Opt-in GPUDirect Storage (DS41_MOE_GDS=1): decode NVMe misses read straight into their VRAM
    // slot via cuFile P2P, without RAM admission or a host bounce. Prefill/prefetch keep the reader.
    std::unique_ptr<GdsReader> gds;
    static bool flag(const char* name) {
        const char* value=std::getenv(name);if(!value || std::string(value)=="0")return false;
        if(std::string(value)!="1")throw std::invalid_argument(std::string(name)+" must be 0 or 1");
        return true;
    }
    void apply_options() {
        pool.fast_minima(policy_options.fast_minima);
        if(host_pool)host_pool->fast_minima(policy_options.fast_minima);
        if(policy_options.decay256 || policy_options.drift_0_50) {
            pool.decay_interval(256);if(host_pool)host_pool->decay_interval(256);
        }
        if(long n=env_knob("DS41_VRAM_DECAY");n>=0)pool.decay_interval(unsigned(n));   // s0ma change 22
    }
    static long env_knob(const char* name){   // s0ma change 22: -1 when unset
        const char* v=std::getenv(name);if(!v || !*v)return -1;
        char* end=nullptr;const long n=std::strtol(v,&end,10);
        if(*end || n<0 || n>1000000)throw std::invalid_argument(std::string(name)+" must be 0..1000000");
        return n;
    }
    SlotPool pool;
    std::unique_ptr<SlotPool> host_pool;
    DirectReader reader;
    std::unordered_map<ExpertId,Record> records;
    std::unordered_map<ExpertId,size_t> host;
    std::shared_ptr<HostBuffer> host_arena;
    std::unique_ptr<HostBuffer> staging, entries, generations;
    size_t slot_bytes=0, host_bytes=0;
    // s0ma change 12: byte offsets of each VRAM and RAM-tier slot (slot * slot_bytes unless slot classes are set)
    std::vector<size_t> vram_offsets, host_offsets;
    size_t vram_total=0, host_total=0, host_slot_count=0;
    size_t preloaded=0, preload_evicted=0;   // s0ma change 63
    size_t voff(size_t slot)const{return vram_offsets.empty()?slot*slot_bytes:vram_offsets[slot];}
    // s0ma change 51 (V6): lendable slots [lend_first, lend_first+lend_n) live in lend_base chunks of lend_per slots
    // (lend_cbytes each); a null chunk is lent to prompt processing.
    size_t lend_first=0,lend_n=0,lend_per=0,lend_cbytes=0,lend_chunk_bytes=0;
    std::vector<uint8_t*> lend_base;
    LendInfo lend_counters;
    std::mutex miss_m;                           // s0ma change 56
    std::vector<ExpertId> miss_log, ram_log;
    std::atomic<bool> miss_on{false};
    std::atomic<uint64_t> demand_host_hits{0}, demand_nvme{0};   // s0ma change 62
    std::map<uint64_t,std::vector<SlotPool::Allocation>> admitting;   // s0ma change 57: held RAM slots
    std::map<uint64_t,std::vector<SlotPool::Allocation>> admitting_vram;   // s0ma change 60: held VRAM slots
    VramAdmitStats vram_admit;
    uint64_t admit_serial=0;
    bool lendable(size_t slot)const{return lend_n && slot>=lend_first && slot<lend_first+lend_n;}
    uint8_t* sptr(size_t slot)const{
        if(lendable(slot)){const size_t i=slot-lend_first;return lend_base[i/lend_per]+(i%lend_per)*lend_cbytes;}
        return vram+voff(slot);
    }
    size_t hoff(size_t slot)const{return host_offsets.empty()?slot*slot_bytes:host_offsets[slot];}
    // Pressure-driven dynamic chunked pinned host RAM tier (DS41_HOST_PAGEABLE=1):
    // Reserves virtual mmap up front with 0 physical RAM and registers 256 MiB 2 MiB-hugepage chunks
    // on demand via cudaHostRegister (full pinned PCIe DMA speed). Whenever /proc/meminfo MemAvailable
    // drops below DS41_RAM_LOW_GIB (default 10 GiB), releases cold chunks via SlotPool::lend()
    // (rescuing hot experts) + cudaHostUnregister + madvise(MADV_DONTNEED) back to Linux.
    struct HostChunk { size_t offset=0, bytes=0; uint8_t cls=0; bool active=false; std::vector<size_t> slots; };
    bool pageable_host=false;
    uint64_t ram_low_bytes=0, ram_target_bytes=0;
    std::vector<HostChunk> host_chunks;
    std::atomic<bool> ram_pressure{false}, pager_busy{false};
    std::atomic<size_t> parked_chunks{0};
    std::mutex pager_m;
    std::condition_variable pager_cv;
    bool pager_stop=false;
    std::thread pager_thread;
    static uint64_t gib_knob(const char* name, uint64_t def_gib) {
        const char* v=std::getenv(name);
        if(!v || !*v)return def_gib*(1ULL<<30);
        char* end=nullptr;const double g=std::strtod(v,&end);
        if(*end || !(g>=0.0) || g>1024.0)throw std::invalid_argument(std::string(name)+" must be 0..1024");
        return uint64_t(g*double(1ULL<<30));
    }
    static uint64_t mem_available_bytes() {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullAvailPhys);
        return UINT64_MAX;
#else
        std::ifstream f("/proc/meminfo");
        std::string key;uint64_t val=0;std::string unit;
        while(f>>key>>val>>unit)if(key=="MemAvailable:")return val*1024ULL;
        return UINT64_MAX;
#endif
    }
    bool activate_chunk(size_t idx) {
        auto& ch=host_chunks[idx];
        if(ch.active || !host_arena || !host_pool)return false;
        try {
            host_arena->register_range(ch.offset,ch.bytes);
        } catch(const std::exception& e) {
            std::cerr<<"host paging: chunk "<<idx<<" register failed ("<<e.what()<<"); staying parked\n";
            ram_pressure.store(true,std::memory_order_release);
            return false;
        }
        for(size_t s:ch.slots)host_pool->set_lent(s,false);
        ch.active=true;
        if(parked_chunks.load(std::memory_order_relaxed)>0)parked_chunks.fetch_sub(1,std::memory_order_release);
        return true;
    }
    bool activate_class_chunk(uint8_t cls) {
        for(size_t i=0;i<host_chunks.size();++i)
            if(!host_chunks[i].active && host_chunks[i].cls==cls)return activate_chunk(i);
        return false;
    }
    void reclaim_host_ram() {
        if(!pageable_host || !host_pool || !host_arena || !ram_low_bytes || host_chunks.empty())return;
        const uint64_t avail=mem_available_bytes();
        if(avail>=ram_target_bytes){ram_pressure.store(false,std::memory_order_release);return;}
        ram_pressure.store(true,std::memory_order_release);
        if(copy)ck(cudaStreamSynchronize(copy));
        if(pcopy)ck(cudaStreamSynchronize(pcopy));
        if(demote_stream)ck(cudaStreamSynchronize(demote_stream));
        collect(false);
        const uint64_t want=std::clamp<uint64_t>((ram_target_bytes-avail)+(512ULL<<20),512ULL<<20,16ULL<<30);
        std::array<size_t,256> active_cls{};
        for(const auto& ch:host_chunks)if(ch.active)++active_cls[ch.cls];
        uint64_t freed=0;
        size_t released=0, moved_n=0, dropped_n=0;
        auto chunk_busy=[&](const HostChunk& ch){
            for(size_t s:ch.slots)if(host_pool->busy(s))return true;
            return false;
        };
        for(int pass=0;pass<2 && freed<want;++pass){
            for(;;){
                if(freed>=want)break;
                size_t best=SIZE_MAX, best_cls_cnt=0;
                for(size_t i=host_chunks.size();i-- >0;){
                    const auto& ch=host_chunks[i];
                    if(!ch.active)continue;
                    if(pass==0 && active_cls[ch.cls]<=1)continue;
                    if(chunk_busy(ch))continue;
                    if(active_cls[ch.cls]>best_cls_cnt){best_cls_cnt=active_cls[ch.cls];best=i;}
                }
                if(best==SIZE_MAX)break;
                auto& ch=host_chunks[best];
                std::vector<ExpertId> dropped;
                const auto moves=host_pool->lend(ch.slots,dropped);
                for(const auto& m:moves){
                    std::memcpy(static_cast<char*>(host_arena->data())+hoff(m.to),
                                static_cast<const char*>(host_arena->data())+hoff(m.from),
                                records.at(m.id).bytes);
                    if(m.evicted>=0){
                        host.erase(ExpertId(m.evicted));
                        host_prefetched.erase(ExpertId(m.evicted));
                        ++counters.ram.evictions;
                    }
                    host[m.id]=hoff(m.to);
                }
                for(auto id:dropped){
                    host.erase(id);
                    host_prefetched.erase(id);
                    ++counters.ram.evictions;
                }
                host_arena->unregister_range(ch.offset,ch.bytes);
                ch.active=false;
                --active_cls[ch.cls];
                freed+=ch.bytes;
                ++released;
                moved_n+=moves.size();
                dropped_n+=dropped.size();
            }
        }
        size_t active_n=0, parked_n=0;
        for(const auto& ch:host_chunks)++(ch.active?active_n:parked_n);
        parked_chunks.store(parked_n,std::memory_order_release);
        if(released){
            const uint64_t after=mem_available_bytes();
            std::cerr<<std::fixed<<std::setprecision(1)
                     <<"host paging: MemAvailable "<<double(avail)/(1ULL<<30)<<" GiB < "<<double(ram_low_bytes)/(1ULL<<30)
                     <<" GiB -> released "<<released<<" chunks ("<<double(freed)/(1ULL<<30)
                     <<" GiB via cudaHostUnregister + MADV_DONTNEED; moved "<<moved_n<<" hot, dropped "<<dropped_n
                     <<" cold); MemAvailable now "<<double(after)/(1ULL<<30)<<" GiB ("<<active_n
                     <<" active chunks, "<<parked_n<<" parked, "<<host.size()<<" RAM resident)\n";
        }
    }
    void restore_host_ram() {
        if(!pageable_host || !host_pool || !host_arena || host_chunks.empty())return;
        if(mem_available_bytes()<ram_target_bytes+(4ULL<<30))return;
        ram_pressure.store(false,std::memory_order_release);
        std::array<size_t,256> active_cls{};
        for(const auto& ch:host_chunks)if(ch.active)++active_cls[ch.cls];
        size_t restored=0;
        for(size_t step=0;step<4;++step){
            if(mem_available_bytes()<ram_target_bytes+(2ULL<<30))break;
            size_t best=SIZE_MAX, best_cnt=SIZE_MAX;
            for(size_t i=0;i<host_chunks.size();++i){
                const auto& ch=host_chunks[i];
                if(ch.active)continue;
                if(active_cls[ch.cls]<best_cnt){best_cnt=active_cls[ch.cls];best=i;}
            }
            if(best==SIZE_MAX)break;
            if(!activate_chunk(best))break;
            ++active_cls[host_chunks[best].cls];
            ++restored;
        }
        if(restored){
            size_t active_n=0, parked_n=0;
            for(const auto& ch:host_chunks)++(ch.active?active_n:parked_n);
            parked_chunks.store(parked_n,std::memory_order_release);
            std::cerr<<std::fixed<<std::setprecision(1)
                     <<"host paging: restored "<<restored<<" chunks ("<<active_n<<" active, "<<parked_n
                     <<" parked; MemAvailable "<<double(mem_available_bytes())/(1ULL<<30)<<" GiB)\n";
        }
    }
    uint8_t* vram=nullptr;
    DeviceExpert* table=nullptr;
    uint32_t* ready=nullptr;
    std::vector<cudaEvent_t> slot_copy,slot_mapping,staging_copy;
    // s0ma change 142: DS41_MOE_SPLIT_UPLOAD=1: a demand's RAM upload in two copies, gate and up (with their scales)
    // first, then down; slot_head marks the first. The ready callback's consumer waits for the head only, and the
    // engine waits for the rest (rest_event) before its down projection, so the gate+up GEMM overlaps the down copy.
    // slot_copy still marks the whole upload, so every other wait on a slot (hits, evictions, demotions) is unchanged.
    const bool split_upload=[]{const char*v=std::getenv("DS41_MOE_SPLIT_UPLOAD");return v&&v[0]=='1';}();
    std::vector<cudaEvent_t> slot_head;std::vector<uint8_t> slot_split;
    uint64_t split_uploads=0;
    static size_t head_bytes(const Record& r){
        if(!r.down.bytes)return 0;
        uint64_t split=r.down.offset;if(r.down_scale.bytes)split=std::min(split,r.down_scale.offset);
        uint64_t head=0;for(auto t:{r.gate,r.gate_scale,r.up,r.up_scale})if(t.bytes)head=std::max(head,t.offset+t.bytes);
        uint64_t tail=std::max(r.down.offset+r.down.bytes,r.down_scale.bytes?r.down_scale.offset+r.down_scale.bytes:0);
        return head<=split && split>0 && split<r.bytes && tail<=r.bytes?size_t(split):0;
    }
    std::vector<bool> known_ready;
    cudaStream_t copy=nullptr, mapping=nullptr;
    // s0ma change 41: DS41_MOE_PREFETCH_STREAM=1 gives prefetch uploads their own lowest-priority stream (pcopy) and
    // demand uploads the highest, so a demand upload no longer queues behind every prefetch issued before it
    cudaStream_t pcopy=nullptr;
    cudaEvent_t pcopy_idle=nullptr;
    cudaEvent_t speculative_done=nullptr;
    bool speculative_pending=false;
    cudaEvent_t copy_idle=nullptr;
    struct HostRetirement {std::vector<std::shared_ptr<const void>> tokens;cudaEvent_t event;};
    std::deque<HostRetirement> host_retired;
    // s0ma change 64: RAM slots held until a direct eviction's copy back to RAM has landed
    struct Rescue { ExpertId id; cudaEvent_t event; std::vector<SlotPool::Allocation> held; };
    std::deque<Rescue> rescuing;
    std::set<ExpertId> host_prefetched;
    Clock::time_point refill_next{};
    int device=0;
    struct Retirement { std::vector<SlotPool::Allocation> allocations; cudaEvent_t event; bool consumer=false; };
    std::deque<Retirement> retired;
    std::map<uint64_t,std::vector<SlotPool::Allocation>> live;
    std::set<ExpertId> prefetched;
    uint64_t serial=0;
    std::atomic<uint64_t> ticket_serial{0};
    Stats counters;
    std::exception_ptr poison;
    std::mutex error_mutex;
    std::exception_ptr error(){std::lock_guard<std::mutex> lock(error_mutex);return poison;}
    void fail(std::exception_ptr e)noexcept{if(!e)return;std::lock_guard<std::mutex> lock(error_mutex);if(!poison)poison=e;}
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::function<void()>> demand;
    // s0ma change 83: DS41_MOE_SPIN_US=N (0..100000): with nothing queued, the worker polls for the next task for up to
    // N us before it sleeps on the condition variable, and a demand's caller polls for its result as long before it blocks; the wake
    // of a sleeping thread is then off each layer's route round trip. Same tasks, same order; 0 (default) as before.
    size_t spin_us=[]{const char* v=std::getenv("DS41_MOE_SPIN_US");if(!v||!*v)return size_t(0);
        const long n=std::stol(v);if(n<0||n>100000)throw std::invalid_argument("DS41_MOE_SPIN_US: 0..100000");return size_t(n);}();
    std::atomic<size_t> queued_size{0};   // demand + speculative tasks queued, stored under mutex at every change
    void mirror_queued(){size_t n=demand.size();for(const auto& q:speculative)n+=q.size();queued_size.store(n,std::memory_order_release);}
    static void cpu_relax(){
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    void spin_for_demand() const {
        if(!spin_us)return;
        const auto until=Clock::now()+std::chrono::microseconds(spin_us);
        while(queued_size.load(std::memory_order_acquire)==0 && Clock::now()<until)cpu_relax();
    }
    template<class R> void spin_for(const std::future<R>& f) const {
        if(!spin_us)return;
        const auto until=Clock::now()+std::chrono::microseconds(spin_us);
        while(f.wait_for(std::chrono::seconds(0))!=std::future_status::ready && Clock::now()<until)cpu_relax();
    }
    std::array<std::deque<std::function<void()>>,3> speculative;
    bool has_speculative()const {for(const auto& q:speculative)if(!q.empty())return true;return false;}
    bool stopping=false;
    std::thread worker;
    // s0ma change 8: speculative NVMe reads. A side thread with its own io_uring reads predicted NVMe-tier
    // records into spec_n pinned slots while the drive is idle (it waits while a demand read is on the drive);
    // a demand miss found there uploads from the slot like a RAM hit. Placement and I/O only: no math changes.
    struct SpecSlot { ExpertId id=0; int state=0; int pins=0; uint64_t used=0; };   // state 0 empty, 1 reading, 2 ready
    size_t spec_n=0;
    std::unique_ptr<HostBuffer> spec_buf;
    std::unique_ptr<DirectReader> spec_reader;
    std::vector<SpecSlot> spec_slots;
    std::unordered_map<ExpertId,size_t> spec_where;
    std::deque<ExpertId> spec_queue;
    std::mutex spec_m;
    std::condition_variable spec_cv;
    std::atomic<int> demand_io{0};
    bool spec_stop=false;
    uint64_t spec_tick=0;
    std::thread spec_thread;
    struct SpecRelease { size_t slot; cudaEvent_t event; };
    std::deque<SpecRelease> spec_release;   // worker only
    std::atomic<uint64_t> spec_reads{0},spec_hits{0},spec_waits{0},spec_dropped{0},spec_queued{0};
    void spec_loop() {
        for(;;) {
            ExpertId id=0;size_t s=0;
            {
                std::unique_lock<std::mutex> l(spec_m);
                spec_cv.wait(l,[this]{return spec_stop || !spec_queue.empty();});
                if(spec_stop)return;
                id=spec_queue.front();spec_queue.pop_front();
                if(spec_where.count(id))continue;
                size_t best=spec_n;
                for(size_t j=0;j<spec_n;++j){
                    auto& x=spec_slots[j];
                    if(x.state==0){best=j;break;}
                    if(x.state==2 && !x.pins && (best==spec_n || x.used<spec_slots[best].used))best=j;
                }
                if(best==spec_n){++spec_dropped;continue;}
                auto& x=spec_slots[best];
                if(x.state==2)spec_where.erase(x.id);
                x.id=id;x.state=1;x.pins=0;x.used=++spec_tick;spec_where[id]=best;s=best;
            }
            // Demand first: while a demand read is on the drive, wait (bounded at 20 ms).
            for(int i=0;i<400 && demand_io.load()>0;++i)std::this_thread::sleep_for(std::chrono::microseconds(50));
            bool ok=true;
            try{spec_reader->read({&records.at(id)},{static_cast<char*>(spec_buf->data())+s*slot_bytes});}catch(...){ok=false;}
            {
                std::lock_guard<std::mutex> l(spec_m);
                auto& x=spec_slots[s];
                if(ok){x.state=2;++spec_reads;}else{x.state=0;spec_where.erase(id);}
            }
            spec_cv.notify_all();
        }
    }
    void spec_enqueue(const std::vector<ExpertId>& ids) {   // worker: ids already known to be NVMe-tier
        if(!spec_n || ids.empty())return;
        {
            std::lock_guard<std::mutex> l(spec_m);
            for(auto id:ids){
                if(spec_where.count(id) || std::find(spec_queue.begin(),spec_queue.end(),id)!=spec_queue.end())continue;
                spec_queue.push_back(id);++spec_queued;
                while(spec_queue.size()>spec_n){spec_queue.pop_front();++spec_dropped;}
            }
        }
        spec_cv.notify_all();
    }

    Impl(std::vector<Record> input,Config c) : cfg(c),pool(c.slots,c.recent_window,c.decay_interval,c.distinct_lfu),reader(c.io_depth) {
        if ((cfg.io_chunk_bytes && cfg.io_chunk_bytes%4096) || !cfg.staging_slots || !cfg.prefetch_batch || input.empty()) throw std::invalid_argument("empty records/staging/prefetch batch");
        for(auto& r:input) {
            if(r.id>=expert_count || !r.bytes || !records.emplace(r.id,r).second) throw std::invalid_argument("record id/bytes");
            const TensorView views[]={r.gate,r.gate_scale,r.up,r.up_scale,r.down,r.down_scale};
            for(auto v:views) if(v.offset>r.bytes || v.bytes>r.bytes-v.offset) throw std::invalid_argument("tensor outside record");
            slot_bytes=std::max(slot_bytes,(r.bytes+4095)/4096*4096);
        }
        if(!std::isfinite(cfg.refill_gbps) || cfg.refill_gbps<=0)throw std::invalid_argument("refill rate");
        pageable_host=flag("DS41_HOST_PAGEABLE");
        auto build_host_chunks=[&](uint8_t cls,size_t count,size_t cb){
            constexpr size_t CHUNK_ALIGN=2ULL<<20, CHUNK_TARGET=256ULL<<20;
            const size_t per=std::max<size_t>(1,CHUNK_TARGET/cb);
            for(size_t done=0;done<count;){
                const size_t cnt=std::min(per,count-done);
                host_total=(host_total+CHUNK_ALIGN-1)&~(CHUNK_ALIGN-1);
                HostChunk ch;ch.offset=host_total;ch.cls=cls;ch.slots.reserve(cnt);
                for(size_t k=0;k<cnt;++k){
                    ch.slots.push_back(host_offsets.size());
                    host_offsets.push_back(host_total);
                    host_total+=cb;
                }
                host_total=(host_total+CHUNK_ALIGN-1)&~(CHUNK_ALIGN-1);
                ch.bytes=host_total-ch.offset;
                host_chunks.push_back(std::move(ch));
                done+=cnt;
            }
        };
        vram_total=slot_bytes*cfg.slots;host_slot_count=cfg.host_budget_bytes/slot_bytes;host_total=cfg.host_budget_bytes;
        if(!cfg.class_bytes.empty()) {
            const size_t n=cfg.class_bytes.size();
            if(n>255 || cfg.class_slots.size()!=n || cfg.class_host_slots.size()!=n)throw std::invalid_argument("slot classes: sizes, VRAM and RAM counts per class");
            size_t vs=0,hb=0;
            for(size_t c=0;c<n;++c){if(!cfg.class_bytes[c] || cfg.class_bytes[c]%4096)throw std::invalid_argument("slot class size");vs+=cfg.class_slots[c];hb+=cfg.class_host_slots[c]*cfg.class_bytes[c];}
            if(vs!=cfg.slots)throw std::invalid_argument("slot classes must add up to the VRAM slots");
            if(hb>cfg.host_budget_bytes)throw std::invalid_argument("slot classes exceed the RAM tier");
            std::vector<uint8_t> ec=cfg.expert_class;
            if(ec.empty()){ec.resize(expert_count);for(ExpertId id=0;id<expert_count;++id)ec[id]=cfg.layer_class[expert_layer(id)];}
            if(ec.size()!=expert_count)throw std::invalid_argument("expert classes must cover every expert");
            for(auto& [id,r]:records){
                auto c=ec[id];
                if(c>=n || r.bytes>cfg.class_bytes[c])throw std::invalid_argument("record larger than its slot class");
            }
            std::vector<uint8_t> vc,hc;vram_total=0;host_total=0;
            if(cfg.lend_slots){
                if(cfg.lend_class<0 || size_t(cfg.lend_class)>=n || cfg.lend_slots>cfg.class_slots[size_t(cfg.lend_class)] ||
                   !cfg.lend_chunk_slots || cfg.lend_slots%cfg.lend_chunk_slots)
                    throw std::invalid_argument("lendable slots: a class, at most its slots, whole chunks");
                lend_n=cfg.lend_slots;lend_per=cfg.lend_chunk_slots;lend_cbytes=cfg.class_bytes[size_t(cfg.lend_class)];
                lend_chunk_bytes=lend_per*lend_cbytes;
            }
            for(size_t c=0;c<n;++c){
                for(size_t j=0;j<cfg.class_slots[c];++j){
                    vc.push_back(uint8_t(c));
                    if(lend_n && int(c)==cfg.lend_class && j>=cfg.class_slots[c]-lend_n){   // its own chunk allocation
                        if(j==cfg.class_slots[c]-lend_n)lend_first=vram_offsets.size();
                        vram_offsets.push_back(0);continue;
                    }
                    vram_offsets.push_back(vram_total);vram_total+=cfg.class_bytes[c];
                }
                if(pageable_host){
                    build_host_chunks(uint8_t(c),cfg.class_host_slots[c],cfg.class_bytes[c]);
                    for(size_t j=0;j<cfg.class_host_slots[c];++j)hc.push_back(uint8_t(c));
                } else {
                    for(size_t j=0;j<cfg.class_host_slots[c];++j){host_offsets.push_back(host_total);host_total+=cfg.class_bytes[c];hc.push_back(uint8_t(c));}
                }
            }
            host_slot_count=hc.size();
            pool.classes(vc,ec);
            if(host_slot_count){host_pool=std::make_unique<SlotPool>(host_slot_count,cfg.host_recent_window,cfg.host_decay_interval,cfg.distinct_lfu);host_pool->classes(hc,ec);}
        }
        else if(host_slot_count){
            if(pageable_host){host_total=0;build_host_chunks(0,host_slot_count,slot_bytes);}
            host_pool=std::make_unique<SlotPool>(host_slot_count,cfg.host_recent_window,cfg.host_decay_interval,cfg.distinct_lfu);
        }
        if(cfg.lend_slots && cfg.class_bytes.empty())throw std::invalid_argument("lendable slots need slot classes");
        policy_options={flag("DS41_MOE_DECAY256"),flag("DS41_MOE_DRIFT_0_50"),flag("DS41_MOE_FAST_MINIMA")};
        // Opt-in chunk-level NVMe->H2D pipelining: upload each O_DIRECT chunk as it lands; publish the slot
        // (readiness/events/notify) only after the record's last chunk. Same bytes, earlier copies.
        chunk_upload=flag("DS41_MOE_CHUNK_UPLOAD");
        if(const char* kb=std::getenv("DS41_MOE_IO_CHUNK_KB")) {
            size_t bytes=size_t(std::stoull(kb))*1024;
            if(!bytes || bytes%4096)throw std::invalid_argument("DS41_MOE_IO_CHUNK_KB must be a positive multiple of 4");
            cfg.io_chunk_bytes=bytes;
        }
        if(chunk_upload && !cfg.io_chunk_bytes)cfg.io_chunk_bytes=size_t(4)<<20;
        demote=flag("DS41_MOE_DEMOTE");demote_eager=flag("DS41_MOE_DEMOTE_EAGER");
        if(const char* r=std::getenv("DS41_MOE_DEMOTE_RESERVE"))demote_reserve=std::stoul(r);
        if(demote && (!host_pool || !cfg.dynamic_host || !demote_reserve || demote_reserve>=cfg.slots))
            throw std::invalid_argument("DS41_MOE_DEMOTE requires a dynamic host tier and 0 < reserve < slots");
        if(demote){pool.peer(host_pool.get(),false);host_pool->peer(&pool,true);host_pool->exclusive(true);}
        if(policy_options.drift_0_50 && !flag("DS41_MOE_TOKEN_MAJOR_WIDTH1"))
            throw std::invalid_argument("drift requires explicit DS41_MOE_TOKEN_MAJOR_WIDTH1=1 contract");
        apply_options();
        if(const char* path=std::getenv("DS41_MOE_POLICY_AUDIT")) {
            policy_audit.open(path);if(!policy_audit)throw std::runtime_error("policy audit open");
        }
        struct Guard { Impl* p;bool active=true;~Guard(){if(active)p->clear_device();} } guard{this};
        ck(cudaGetDevice(&device));
        if(flag("DS41_MOE_PREFETCH_STREAM")) {   // s0ma change 41
            int lo=0,hi=0;ck(cudaDeviceGetStreamPriorityRange(&lo,&hi));
            ck(cudaStreamCreateWithPriority(&copy,cudaStreamNonBlocking,hi));
            ck(cudaStreamCreateWithPriority(&pcopy,cudaStreamNonBlocking,lo));
            ck(cudaEventCreateWithFlags(&pcopy_idle,cudaEventDisableTiming));
        } else ck(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
        ck(cudaStreamCreateWithFlags(&mapping,cudaStreamNonBlocking));
        if(demote)ck(cudaStreamCreateWithFlags(&demote_stream,cudaStreamNonBlocking));
        ck(cudaEventCreateWithFlags(&speculative_done,cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&copy_idle,cudaEventDisableTiming));
        ck(cudaMalloc(&vram,vram_total));
        // s0ma change 51: lendable chunks after the arena; lent until place() has run, so no pin lands in them
        lend_base.assign(lend_n?lend_n/lend_per:0,nullptr);
        for(auto& b:lend_base)ck(cudaMalloc(&b,lend_chunk_bytes));
        for(size_t j=0;j<lend_n;++j)pool.set_lent(lend_first+j,true);
        lend_counters.chunks=lend_base.size();lend_counters.chunk_bytes=lend_chunk_bytes;
        if(flag("DS41_MOE_GDS")) {
            unsigned threads=8;if(const char* t=std::getenv("DS41_MOE_GDS_THREADS"))threads=unsigned(std::stoul(t));
            gds=std::make_unique<GdsReader>(vram,vram_total,cfg.io_chunk_bytes?cfg.io_chunk_bytes:size_t(2)<<20,threads);
        }
        ck(cudaMalloc(&table,expert_count*sizeof(DeviceExpert)));
        ck(cudaMemset(table,0,expert_count*sizeof(DeviceExpert)));
        ck(cudaMalloc(&ready,cfg.slots*sizeof(uint32_t)));ck(cudaMemset(ready,0,cfg.slots*sizeof(uint32_t)));
        slot_copy.resize(cfg.slots,nullptr);slot_mapping.resize(cfg.slots,nullptr);known_ready.resize(cfg.slots,false);
        for(size_t s=0;s<cfg.slots;++s){ck(cudaEventCreateWithFlags(&slot_copy[s],cudaEventDisableTiming));ck(cudaEventCreateWithFlags(&slot_mapping[s],cudaEventDisableTiming));}
        if(split_upload && !cfg.ready_flags){slot_head.resize(cfg.slots,nullptr);slot_split.resize(cfg.slots,0);
            for(size_t s=0;s<cfg.slots;++s)ck(cudaEventCreateWithFlags(&slot_head[s],cudaEventDisableTiming));}   // change 142
        staging=std::make_unique<HostBuffer>(slot_bytes*cfg.staging_slots,true);
        staging_copy.resize(cfg.staging_slots,nullptr);
        for(auto& e:staging_copy)ck(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
        if(const char* v=std::getenv("DS41_MOE_SPEC_NVME"))spec_n=std::stoul(v);
        if(spec_n){
            if(spec_n>256)throw std::invalid_argument("DS41_MOE_SPEC_NVME: at most 256 slots");
            spec_buf=std::make_unique<HostBuffer>(slot_bytes*spec_n,true);
            spec_reader=std::make_unique<DirectReader>(32);
            spec_slots.resize(spec_n);
            spec_thread=std::thread([this]{spec_loop();});
        }
        entries=std::make_unique<HostBuffer>(expert_count*sizeof(DeviceExpert),true);
        generations=std::make_unique<HostBuffer>(cfg.slots*sizeof(uint32_t),true);
        if(pageable_host && host_pool && !host_chunks.empty()){
            ram_low_bytes=gib_knob("DS41_RAM_LOW_GIB",10);
            ram_target_bytes=gib_knob("DS41_RAM_TARGET_GIB",14);
            if(ram_low_bytes && ram_target_bytes<ram_low_bytes+(2ULL<<30))ram_target_bytes=ram_low_bytes+(2ULL<<30);
            host_arena=std::make_shared<HostBuffer>(host_total,false);
            for(const auto& ch:host_chunks)for(size_t s:ch.slots)host_pool->set_lent(s,true);
            parked_chunks.store(host_chunks.size(),std::memory_order_release);
            // Activate 1 initial 256 MiB pinned chunk per slot class so every class is immediately usable.
            std::array<bool,256> seeded_cls{};
            for(size_t i=0;i<host_chunks.size();++i){
                const uint8_t cls=host_chunks[i].cls;
                if(seeded_cls[cls])continue;
                if(ram_low_bytes && mem_available_bytes()<ram_low_bytes)break;
                if(activate_chunk(i))seeded_cls[cls]=true;
            }
            std::cerr<<std::fixed<<std::setprecision(1)
                     <<"host paging: dynamic chunked pinned RAM tier ON (256 MiB hugepage slabs; "
                     <<host_chunks.size()<<" chunks, low="<<double(ram_low_bytes)/(1ULL<<30)
                     <<" GiB, target="<<double(ram_target_bytes)/(1ULL<<30)<<" GiB)\n";
        }
        worker=std::thread([this]{
            cudaError_t set_device=cudaSetDevice(device);
            if(set_device!=cudaSuccess) fail(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(set_device))));
            for(;;){
                std::function<void()> f;
                spin_for_demand();   // s0ma change 83
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock,[this]{return stopping || !demand.empty() || has_speculative();});
                    if(stopping && demand.empty() && !has_speculative()) break;
                    // Bound speculative DMA, not just CPU admission. Without
                    // this, RAM forecasts can enqueue many copies before the
                    // next demand arrives, defeating queue priorities.
                    if(demand.empty() && speculative_pending){
                        auto rc=cudaEventQuery(speculative_done);
                        if(rc==cudaErrorNotReady){
                            cv.wait_for(lock,std::chrono::microseconds(25),[this]{return stopping || !demand.empty();});
                            continue; // a demand wakes immediately and overtakes
                        }
                        if(rc!=cudaSuccess)fail(std::make_exception_ptr(std::runtime_error(cudaGetErrorString(rc))));
                        speculative_pending=false;
                    }
                    if(!demand.empty()){f=std::move(demand.front());demand.pop_front();}
                    else for(int p=2;p>=0;--p)if(!speculative[p].empty()){f=std::move(speculative[p].front());speculative[p].pop_front();break;}
                    mirror_queued();   // s0ma change 83
                }
                f();
            }
        });
        if(pageable_host && host_pool && ram_low_bytes && !host_chunks.empty()){
            pager_thread=std::thread([this]{
                std::unique_lock<std::mutex> lk(pager_m);
                while(!pager_stop){
                    pager_cv.wait_for(lk,std::chrono::milliseconds(100),[this]{return pager_stop;});
                    if(pager_stop)break;
                    lk.unlock();
                    const uint64_t avail=mem_available_bytes();
                    if(avail<ram_low_bytes){
                        ram_pressure.store(true,std::memory_order_release);
                        if(!pager_busy.exchange(true)){
                            try{submit([this]{struct Reset{std::atomic<bool>& b;~Reset(){b.store(false,std::memory_order_release);}} g{pager_busy};reclaim_host_ram();});}
                            catch(...){pager_busy.store(false,std::memory_order_release);}
                        }
                    } else if(avail>=ram_target_bytes+(4ULL<<30) && parked_chunks.load(std::memory_order_acquire)>0){
                        ram_pressure.store(false,std::memory_order_release);
                        if(!pager_busy.exchange(true)){
                            try{submit([this]{struct Reset{std::atomic<bool>& b;~Reset(){b.store(false,std::memory_order_release);}} g{pager_busy};restore_host_ram();},0);}
                            catch(...){pager_busy.store(false,std::memory_order_release);}
                        }
                    } else if(avail>=ram_target_bytes){
                        ram_pressure.store(false,std::memory_order_release);
                    }
                    lk.lock();
                }
            });
        }
        guard.active=false;
    }
    ~Impl() {
        if(pager_thread.joinable()){{std::lock_guard<std::mutex> l(pager_m);pager_stop=true;}pager_cv.notify_all();pager_thread.join();}
        if(spec_thread.joinable()){{std::lock_guard<std::mutex> l(spec_m);spec_stop=true;}spec_cv.notify_all();spec_thread.join();}
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}cv.notify_one();
        if(worker.joinable())worker.join();
        for(auto& r:spec_release){cudaEventSynchronize(r.event);cudaEventDestroy(r.event);}
        // The caller must retire graph consumers before destruction. Waiting
        // here also prevents unregistering host sources still used by DMA.
        for(auto& r:retired){cudaEventSynchronize(r.event);cudaEventDestroy(r.event);}
        if(!live.empty() || error())cudaDeviceSynchronize();
        for(auto& r:host_retired){cudaEventSynchronize(r.event);cudaEventDestroy(r.event);}
        for(auto& d:draining){cudaEventSynchronize(d.event);cudaEventDestroy(d.event);}
        for(auto& r:rescuing){cudaEventSynchronize(r.event);cudaEventDestroy(r.event);}
        clear_device();
    }
    void clear_device() noexcept {
        gds.reset();
        if(copy)cudaStreamSynchronize(copy);
        if(pcopy)cudaStreamSynchronize(pcopy);
        if(mapping)cudaStreamSynchronize(mapping);
        if(demote_stream){cudaStreamSynchronize(demote_stream);cudaStreamDestroy(demote_stream);demote_stream=nullptr;}
        if(pageable_host && host_arena){
            for(auto& ch:host_chunks)if(ch.active){host_arena->unregister_range(ch.offset,ch.bytes);ch.active=false;}
        }
        if(speculative_done)cudaEventDestroy(speculative_done);
        if(copy_idle)cudaEventDestroy(copy_idle);
        copy_idle=nullptr;
        speculative_done=nullptr;
        for(auto e:staging_copy)if(e)cudaEventDestroy(e);
        staging_copy.clear();
        for(auto e:slot_copy)if(e)cudaEventDestroy(e);
        for(auto e:slot_mapping)if(e)cudaEventDestroy(e);
        for(auto e:slot_head)if(e)cudaEventDestroy(e);
        slot_copy.clear();slot_mapping.clear();slot_head.clear();slot_split.clear();
        if(vram)cudaFree(vram);
        for(auto& b:lend_base){if(b)cudaFree(b);b=nullptr;}
        if(table)cudaFree(table);
        if(ready)cudaFree(ready);
        if(copy)cudaStreamDestroy(copy);
        if(pcopy)cudaStreamDestroy(pcopy);
        if(pcopy_idle)cudaEventDestroy(pcopy_idle);
        pcopy=nullptr;pcopy_idle=nullptr;
        if(mapping)cudaStreamDestroy(mapping);
        vram=nullptr;table=nullptr;ready=nullptr;copy=nullptr;mapping=nullptr;
    }
    template<class F> auto submit(F f,int priority=-1) -> std::future<decltype(f())> {
        using R=decltype(f());
        auto task=std::make_shared<std::packaged_task<R()>>([this,f=std::move(f),priority]() mutable -> R {
            auto e=error();if(e && priority<0)std::rethrow_exception(e);
            if(!e)collect(false);
            return f();
        });
        auto future=task->get_future();
        {std::lock_guard<std::mutex> lock(mutex);if(stopping)throw std::runtime_error("store shutting down");(priority<0?demand:speculative.at(priority)).emplace_back([task]{(*task)();});
         mirror_queued();}   // s0ma change 83
        cv.notify_one();return future;
    }
    void collect(bool wait) {
        for(auto it=spec_release.begin();it!=spec_release.end();){
            auto rc=cudaEventQuery(it->event);if(rc==cudaErrorNotReady){++it;continue;}ck(rc);
            {std::lock_guard<std::mutex> l(spec_m);--spec_slots[it->slot].pins;}
            ck(cudaEventDestroy(it->event));it=spec_release.erase(it);
        }
        for(auto it=draining.begin();it!=draining.end();) {
            auto rc=cudaEventQuery(it->event);if(rc==cudaErrorNotReady){++it;continue;}ck(rc);
            pool.drained(it->slot);if(!it->held.empty())host_pool->release(it->held);
            auto d=demoting.find(it->id);if(d!=demoting.end() && d->second==it->event)demoting.erase(d);
            ck(cudaEventDestroy(it->event));it=draining.erase(it);
        }
        for(auto it=rescuing.begin();it!=rescuing.end();) {   // s0ma change 64
            auto rc=cudaEventQuery(it->event);if(rc==cudaErrorNotReady){++it;continue;}ck(rc);
            if(!it->held.empty())host_pool->release(it->held);
            auto d=demoting.find(it->id);if(d!=demoting.end() && d->second==it->event)demoting.erase(d);
            ck(cudaEventDestroy(it->event));it=rescuing.erase(it);
        }
        for(auto it=host_retired.begin();it!=host_retired.end();){auto rc=cudaEventQuery(it->event);if(rc==cudaErrorNotReady){++it;continue;}ck(rc);ck(cudaEventDestroy(it->event));it=host_retired.erase(it);}
        for(auto it=retired.begin();it!=retired.end();) {
            auto rc=wait?cudaEventSynchronize(it->event):cudaEventQuery(it->event);
            if(rc==cudaErrorNotReady){++it;continue;}ck(rc);
            if(it->consumer)for(auto a:it->allocations)known_ready[a.slot]=true;
            pool.release(it->allocations);ck(cudaEventDestroy(it->event));it=retired.erase(it);
            if(wait)break;
        }
    }
    Lease load(const std::vector<ExpertId>& ids,cudaStream_t consumer,bool is_prefetch,const ReadyCallback& callback={},const ReadyBatchCallback& batch_callback={},bool allow_host_admission=true,bool drift_demand=true) {
        cudaStream_t cs=is_prefetch&&pcopy?pcopy:copy;   // s0ma change 41: this load's copy stream
        auto start=Clock::now();
        for(auto id:ids) if(!records.count(id))throw std::out_of_range("expert has no storage record");
        // pin_vram() uses load(false, allow_host_admission=false) to retain its
        // legacy accounting/startup behavior. It is not a processed target token.
        const bool policy_demand=!is_prefetch && allow_host_admission;
        if(drift && policy_demand && drift_demand)drift->before(ids);
        std::unique_ptr<Stats> audit_before;
        if(policy_audit.is_open()){audit_ram.clear();audit_before=std::make_unique<Stats>(counters);}
        std::vector<SlotPool::Allocation> allocations;
        const auto acquire_t0=Clock::now();   // s0ma change 65
        for(;;)try {allocations=pool.acquire(ids,is_prefetch);break;}
        catch(const std::runtime_error&) {
            // s0ma: slots draining into RAM (demotion copies) come back too: wait for the oldest one if nothing
            // retired is left to collect (with slot classes a small class can be all draining).
            if(retired.empty() && draining.empty())throw;
            if(retired.empty())ck(cudaEventSynchronize(draining.front().event));
            collect(true);
        }
        counters.acquire_ns+=ns(Clock::now()-acquire_t0);++counters.loads;   // s0ma change 65
        if(drift && policy_demand && drift_demand)drift->after(ids);
        std::vector<SlotPool::Allocation> disk;
        std::vector<std::shared_ptr<const void>> host_holds;
        if(host_pool){
            if(!is_prefetch){std::vector<ExpertId> misses;for(auto a:allocations)if(!a.hit || demote)misses.push_back(a.id);host_pool->touch(misses);}
            // Protect every host hit before admitting any cold record.
            for(auto a:allocations)if(!a.hit && host.count(a.id))host_holds.push_back(host_pool->retain(a.id));
        }
        auto* views=static_cast<DeviceExpert*>(entries->data());
        auto* gens=static_cast<uint32_t*>(generations->data());
        try {
            for(auto a:allocations) {
                auto& layer=counters.layers[expert_layer(a.id)];
                const size_t kc=std::min<size_t>(7,size_t(std::max(0,pool.class_of(a.id))));
                if(!is_prefetch){++counters.requests;++layer.requests;++counters.class_requests[kc];if(a.hit)++counters.class_hits[kc];}
                else ++counters.prefetch_requests;
                if(a.hit){if(!is_prefetch){++counters.hits;++layer.hits;++counters.vram.hits;if(prefetched.erase(a.id))++counters.prefetch_used;}
                    continue;}
                ++counters.vram.promotions;if(!is_prefetch)++counters.vram.misses;
                if(a.evicted>=0){++counters.evictions;++counters.vram.evictions;++counters.direct_evictions;if(prefetched.erase(ExpertId(a.evicted))){++counters.prefetch_wasted;counters.vram.wasted_bytes+=records.at(ExpertId(a.evicted)).bytes;}}
                auto& r=records.at(a.id);
                known_ready[a.slot]=false;
                uint32_t generation=++gens[a.slot];if(!generation)generation=++gens[a.slot];
                auto* base=sptr(a.slot);
                auto& v=views[a.id];
                v={base+r.gate.offset,base+r.gate_scale.offset,base+r.up.offset,base+r.up_scale.offset,base+r.down.offset,base+r.down_scale.offset,
                   cfg.ready_flags?ready+a.slot:nullptr,generation,int32_t(a.slot)};
                // Publish maps independently. Event-mode consumers wait on copy,
                // flag-mode consumers wait on mapping and then poll DMA flags.
                ck(cudaMemcpyAsync(table+a.id,views+a.id,sizeof(DeviceExpert),cudaMemcpyHostToDevice,mapping));
                ck(cudaEventRecord(slot_mapping[a.slot],mapping));
                auto h=host.find(a.id);
                if(h==host.end()){disk.push_back(a);if(!is_prefetch){++counters.nvme_misses;demand_nvme.fetch_add(1,std::memory_order_relaxed);++layer.nvme_misses;++counters.ram.misses;++counters.class_nvme_misses[kc];
                    if(miss_on.load(std::memory_order_relaxed)){std::lock_guard<std::mutex> l(miss_m);miss_log.push_back(a.id);}}}
                else if(!is_prefetch){++counters.host_hits;demand_host_hits.fetch_add(1,std::memory_order_relaxed);++layer.host_hits;++counters.ram.hits;host_prefetched.erase(a.id);++counters.class_host_hits[kc];
                    if(miss_on.load(std::memory_order_relaxed)){std::lock_guard<std::mutex> l(miss_m);ram_log.push_back(a.id);}}
                if(is_prefetch)prefetched.insert(a.id);
            }
            // s0ma change 64: a direct eviction (the demotion reserve had no free slot of this class) drops its expert
            // unless it has a RAM copy. With the exclusive RAM tier, one without is copied back first, on this load's
            // copy stream, so the copy is ordered before anything this load writes into the slot. A GDS read writes
            // outside the stream, so it waits for these copies below. Placement only.
            std::vector<cudaEvent_t> rescues;
            if(demote && host_pool) {   // demand and prefetch loads alike (a prefetch's copies run on its own stream)
                for(auto a:allocations) {
                    if(a.hit || a.evicted<0)continue;
                    const auto x=ExpertId(a.evicted);
                    if(host.count(x))continue;
                    std::vector<SlotPool::Allocation> held;
                    const int hs=admit_host(x,false,&held);
                    if(hs<0){++counters.lost_direct;continue;}
                    auto rc=cudaEventQuery(slot_copy[a.slot]);   // the victim's own upload has landed
                    if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(cs,slot_copy[a.slot],0));else ck(rc);
                    ck(cudaMemcpyAsync(static_cast<char*>(host_arena->data())+hoff(size_t(hs)),sptr(a.slot),
                        records.at(x).bytes,cudaMemcpyDeviceToHost,cs));
                    cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,cs));
                    demoting[x]=done;rescuing.push_back({x,done,std::move(held)});rescues.push_back(done);
                    ++counters.demotions;++counters.rescued;
                }
            }
            // Submit resident work first so a cold expert cannot head-of-line
            // block cache hits. Each miss is published independently afterwards.
            bool streaming=bool(callback)||bool(batch_callback);
            auto notify=[&](const SlotPool::Allocation& a){order(a,consumer);if(callback)callback(a.id,consumer);if(batch_callback)batch_callback({a.id},consumer);};
            if(batch_callback){std::vector<ExpertId> hits;for(auto a:allocations)if(a.hit){order(a,consumer);hits.push_back(a.id);}if(!hits.empty())batch_callback(hits,consumer);}
            else if(callback)for(auto a:allocations)if(a.hit)notify(a);
            for(auto a:allocations)if(!a.hit) {
                auto h=host.find(a.id);if(h==host.end())continue;
                if(auto d=demoting.find(a.id);d!=demoting.end())ck(cudaStreamWaitEvent(cs,d->second,0));
                const bool split=upload(a,static_cast<char*>(host_arena->data())+h->second,records.at(a.id).bytes,is_prefetch,true,cs,
                                        bool(batch_callback));   // s0ma change 142: only the batch path waits for the rest
                if(streaming){if(split){order_head(a,consumer);if(callback)callback(a.id,consumer);if(batch_callback)batch_callback({a.id},consumer);}
                    else notify(a);}
            }
            if(spec_n && !is_prefetch && !disk.empty()) {
                std::vector<SlotPool::Allocation> rest;
                for(auto a:disk){
                    size_t s=SIZE_MAX;
                    {
                        std::unique_lock<std::mutex> l(spec_m);
                        auto it=spec_where.find(a.id);
                        if(it!=spec_where.end() && spec_slots[it->second].state==1){
                            ++spec_waits;   // in flight: finishing it is sooner than a fresh read
                            spec_cv.wait(l,[&]{auto f=spec_where.find(a.id);return f==spec_where.end() || spec_slots[f->second].state!=1;});
                            it=spec_where.find(a.id);
                        }
                        if(it!=spec_where.end() && spec_slots[it->second].state==2){s=it->second;++spec_slots[s].pins;spec_slots[s].used=++spec_tick;}
                    }
                    if(s==SIZE_MAX){rest.push_back(a);continue;}
                    ++spec_hits;
                    upload(a,static_cast<char*>(spec_buf->data())+s*slot_bytes,records.at(a.id).bytes,false,true,cs);
                    cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,cs));
                    spec_release.push_back({s,done});
                    if(streaming)notify(a);
                }
                disk.swap(rest);
            }
            if(gds && batch_callback && !is_prefetch && !disk.empty()) {
                for(auto e:rescues)ck(cudaEventSynchronize(e));   // s0ma change 64: copies back before DMA overwrites
                // s0ma change 51: a lendable slot is outside the registered arena; it takes the reader below
                std::vector<SlotPool::Allocation> rest,via;
                for(auto a:disk)(lendable(a.slot)?rest:via).push_back(a);
                disk.swap(via);
                std::vector<const Record*> direct;std::vector<size_t> offsets;
                for(auto a:disk) {
                    auto& r=records.at(a.id);direct.push_back(&r);offsets.push_back(voff(a.slot));
                    for(auto& e:r.extents){counters.nvme_bytes+=e.bytes;counters.layers[expert_layer(a.id)].nvme_bytes+=e.bytes;}
                }
                auto io_start=Clock::now();
                gds->read(direct,offsets,[&](size_t j){
                    // Payload already landed by DMA; publish on the (otherwise tiny) mapping stream so the
                    // consumer does not queue behind unrelated host uploads.
                    auto a=disk[j];
                    if(cfg.ready_flags)ck(cudaMemcpyAsync(ready+a.slot,static_cast<uint32_t*>(generations->data())+a.slot,sizeof(uint32_t),cudaMemcpyHostToDevice,mapping));
                    ck(cudaEventRecord(slot_copy[a.slot],mapping));
                    if(streaming)notify(a);
                });
                counters.io_ns+=ns(Clock::now()-io_start);
                disk.swap(rest);
            }
            std::vector<const Record*> refs;std::vector<void*> ring,fixed;
            for(auto a:disk) {
                auto& r=records.at(a.id);refs.push_back(&r);
                void* destination=nullptr;
                if(cfg.dynamic_host && allow_host_admission && !is_prefetch && host_pool && !((demote || gds) && batch_callback)){
                    auto slot=admit_host(a.id,false);
                    if(slot>=0){destination=static_cast<char*>(host_arena->data())+hoff(size_t(slot));host_holds.push_back(host_pool->retain(a.id));}
                }
                fixed.push_back(destination);
                for(auto& e:r.extents){counters.nvme_bytes+=e.bytes;counters.layers[expert_layer(a.id)].nvme_bytes+=e.bytes;if(is_prefetch)counters.prefetch_nvme_bytes+=e.bytes;}
            }
            for(size_t j=0;j<std::min(cfg.staging_slots,disk.size());++j)ring.push_back(static_cast<char*>(staging->data())+j*slot_bytes);
            auto io_start=Clock::now();
            struct DemandIo{std::atomic<int>& n;bool on;DemandIo(std::atomic<int>& c,bool o):n(c),on(o){if(on)++n;}~DemandIo(){if(on)--n;}} demand_io_guard(demand_io,!refs.empty() && !is_prefetch);
            auto record_ready=[&](size_t j,size_t b){
                auto a=disk[j];upload(a,fixed[j]?fixed[j]:ring[b],refs[j]->bytes,is_prefetch,!chunk_upload,cs);
                if(!fixed[j])ck(cudaEventRecord(staging_copy[b],cs));
                if(streaming)notify(a);
            };
            auto ring_recycle=[&](size_t b){auto t=Clock::now();ck(cudaEventSynchronize(staging_copy[b]));counters.staging_wait_ns+=ns(Clock::now()-t);};
            if(refs.empty()){}
            else if(chunk_upload) {
                reader.stream_mixed_chunked(refs,ring,fixed,record_ready,[&](size_t j,size_t b,uint64_t dst,uint32_t bytes){
                    const size_t record_bytes=refs[j]->bytes;
                    if(dst>=record_bytes)return;
                    const size_t n=std::min<size_t>(bytes,record_bytes-dst);
                    char* src=static_cast<char*>(fixed[j]?fixed[j]:ring[b]);
                    ck(cudaMemcpyAsync(sptr(disk[j].slot)+dst,src+dst,n,cudaMemcpyHostToDevice,cs));
                },ring_recycle,cfg.io_chunk_bytes);
            } else reader.stream_mixed(refs,ring,fixed,record_ready,ring_recycle,cfg.io_chunk_bytes);
            counters.io_ns+=ns(Clock::now()-io_start);
            // A later worker call may evict RAM while these async DMA reads
            // still execute. Retain all source slots through a copy event.
            if(!host_holds.empty()){cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,cs));host_retired.push_back({std::move(host_holds),done});}
            if(!is_prefetch && !streaming)for(auto a:allocations)order(a,consumer);
            // s0ma change 62: the demotion reserve is topped up by the next task on this worker, after the lease
            // has gone back to the caller (same order of store operations; the caller no longer waits for it)
            if(demote && batch_callback && !is_prefetch){
                std::lock_guard<std::mutex> lock(mutex);
                demand.emplace_front([this,ids]{try{top_up(ids);}catch(...){fail(std::current_exception());}});
                mirror_queued();   // s0ma change 83
            }
            // Keep prefetch leases until DMA finishes; demand ownership is
            // transferred to the caller and released only after its consumer.
            uint64_t id=++serial;
            if(is_prefetch){cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,cs));retired.push_back({allocations,done,false});ck(cudaEventRecord(speculative_done,cs));speculative_pending=true;}else live.emplace(id,allocations);
            auto elapsed=ns(Clock::now()-start);counters.need_host_ns+=elapsed;
            if(!is_prefetch){std::set<unsigned> layers;for(auto a:allocations)layers.insert(expert_layer(a.id));for(auto l:layers)counters.layers[l].stall_ns+=elapsed;}
            if(policy_audit.is_open() && policy_demand) {
                policy_audit<<audit_call++/40<<' '<<expert_layer(ids.front())<<" V";
                for(auto a:allocations)policy_audit<<' '<<a.id<<':'<<a.slot<<':'<<a.hit<<':'<<a.evicted;
                policy_audit<<" R";
                for(auto a:audit_ram)policy_audit<<' '<<a.id<<':'<<a.slot<<':'<<a.hit<<':'<<a.evicted;
                policy_audit<<" phase="<<(drift && drift->active())<<" age="<<(drift?drift->completed_tokens():0);
                const auto& b=*audit_before;
                policy_audit<<" counts="<<(counters.requests-b.requests)<<','<<(counters.hits-b.hits)<<','
                  <<(counters.host_hits-b.host_hits)<<','<<(counters.nvme_misses-b.nvme_misses)<<','
                  <<(counters.vram.promotions-b.vram.promotions)<<','<<(counters.vram.evictions-b.vram.evictions)<<','
                  <<(counters.ram.promotions-b.ram.promotions)<<','<<(counters.ram.evictions-b.ram.evictions)<<','
                  <<(counters.ram_admission_blocked-b.ram_admission_blocked)<<'\n';
                policy_audit.flush();
            }
            return {id,std::move(allocations),reinterpret_cast<uintptr_t>(this)};
        }catch(...){
            // A partially failed IO/copy may have overwritten a previous slot.
            // Poison rather than returning a plausible stale cache hit.
            fail(std::current_exception());ck(cudaStreamSynchronize(copy));throw;
        }
    }
    size_t warm_host(const std::vector<ExpertId>& ids,size_t budget){
        if(!cfg.dynamic_host || !host_pool)return 0;
        // Every batch admission stays held until its read completes, so none can evict another.
        budget=std::min(budget,cfg.host_budget_bytes/4);
        std::vector<const Record*> refs;std::vector<void*> fixed;std::set<int> slots;std::vector<SlotPool::Allocation> held;
        for(auto id:ids){
            const auto& record=records.at(id);
            if(host.count(id) || pool.residency(id)>=0)continue;
            size_t bytes=0;for(const auto& e:record.extents)bytes+=e.bytes;
            if(bytes>budget)break;
            int slot=admit_host(id,true,&held);
            if(slot<0)break;
            if(!slots.insert(slot).second){host_pool->release(held);auto e=std::make_exception_ptr(std::logic_error("warm_host reused a slot within one batch"));fail(e);std::rethrow_exception(e);}
            refs.push_back(&record);fixed.push_back(static_cast<char*>(host_arena->data())+hoff(size_t(slot)));
            budget-=bytes;counters.refill_bytes+=bytes;counters.nvme_bytes+=bytes;counters.layers[expert_layer(id)].nvme_bytes+=bytes;
        }
        if(refs.empty()){if(!held.empty())host_pool->release(held);return 0;}
        try{reader.stream_mixed(refs,{},fixed,{},{},cfg.io_chunk_bytes);}
        catch(...){host_pool->release(held);fail(std::current_exception());throw;}
        host_pool->release(held);
        return refs.size();
    }
    void top_up(const std::vector<ExpertId>& ids) {
        const auto topup_t0=Clock::now();   // s0ma change 65
        struct Timed{Stats& c;Clock::time_point t;~Timed(){c.topup_ns+=ns(Clock::now()-t);}} timed{counters,topup_t0};
        std::unordered_set<ExpertId> wanted(ids.begin(),ids.end());
        // Copy-backs share host DRAM bandwidth with H2D demand: start them only after this
        // demand's uploads, i.e. in the compute window that follows (DS41_MOE_DEMOTE_EAGER=1 skips).
        bool waited=demote_eager;
        std::vector<SlotPool::Allocation> victims;
        if(!pool.classed())victims=pool.reserve(demote_reserve,wanted);
        else {
            // s0ma: the reserve split by each class's share of the VRAM slots (at least 1): a full reserve in every
            // class drained all of a small class's unpinned slots and left its experts nowhere to go.
            size_t all=0;for(auto v:cfg.class_slots)all+=v;
            for(size_t c=0;c<cfg.class_bytes.size();++c){
                const size_t r=std::max<size_t>(1,(demote_reserve*cfg.class_slots[c]+all-1)/std::max<size_t>(1,all));
                auto v=pool.reserve(r,wanted,int(c));victims.insert(victims.end(),v.begin(),v.end());
            }
        }
        for(auto v:victims) {
            auto x=ExpertId(v.evicted);
            ++counters.evictions;++counters.vram.evictions;
            if(prefetched.erase(x)){++counters.prefetch_wasted;counters.vram.wasted_bytes+=records.at(x).bytes;}
            if(host.count(x)){++counters.demote_resident;pool.drained(v.slot);continue;}
            std::vector<SlotPool::Allocation> held;
            int hs=admit_host(x,false,&held);
            if(hs<0){pool.drained(v.slot);++counters.lost_topup;continue;}
            // The slot's last upload must land before its bytes are copied back.
            auto rc=cudaEventQuery(slot_copy[v.slot]);
            if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(demote_stream,slot_copy[v.slot],0));else ck(rc);
            if(!waited){ck(cudaStreamWaitEvent(demote_stream,copy_idle,0));if(pcopy_idle)ck(cudaStreamWaitEvent(demote_stream,pcopy_idle,0));waited=true;}
            ck(cudaMemcpyAsync(static_cast<char*>(host_arena->data())+hoff(size_t(hs)),sptr(v.slot),
                records.at(x).bytes,cudaMemcpyDeviceToHost,demote_stream));
            cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,demote_stream));
            demoting[x]=done;draining.push_back({v.slot,x,done,std::move(held)});
            ++counters.demotions;
        }
    }
    // s0ma change 51 (V6). Worker only. Chunks are lent from the last one down and reclaimed from the first up.
    size_t lend(size_t want){
        size_t done=0;
        for(size_t k=lend_base.size();k-- >0 && done<want;){
            if(!lend_base[k])continue;
            std::vector<size_t> slots;
            for(size_t i=0;i<lend_per;++i)slots.push_back(lend_first+k*lend_per+i);
            auto settled=[&]{for(auto j:slots)if(pool.busy(j))return false;return true;};
            auto ms=[](Clock::time_point t){return double(ns(Clock::now()-t))/1e6;};
            auto t0=Clock::now();
            collect(false);
            while(!settled() && (!retired.empty() || !draining.empty())){
                if(!retired.empty())collect(true);
                else{ck(cudaEventSynchronize(draining.front().event));collect(false);}
            }
            lend_counters.settle_ms+=ms(t0);
            if(!settled()){++lend_counters.busy;continue;}   // a live lease holds one of its experts
            t0=Clock::now();
            // Uploads into these slots (prefetches, demotion copies) must land before their bytes move or are freed.
            ck(cudaStreamSynchronize(copy));if(pcopy)ck(cudaStreamSynchronize(pcopy));
            ck(cudaStreamSynchronize(mapping));if(demote_stream)ck(cudaStreamSynchronize(demote_stream));
            lend_counters.sync_ms+=ms(t0);t0=Clock::now();
            std::vector<ExpertId> dropped;
            // s0ma change 65: where every expert was before lend() (change 64 read an evicted expert from its slot as
            // lend() left it: when a later move took the slot of an expert an earlier move had just placed there, the
            // copy back read the slot's previous bytes under the moved expert's id). The copies back are enqueued before
            // any move, so each expert's bytes are still where it was.
            std::vector<int> was;
            if(demote && host_pool){was.resize(expert_count);for(ExpertId e=0;e<expert_count;++e)was[e]=pool.residency(e);}
            const auto moves=pool.lend(slots,dropped);
            // s0ma change 64: an expert lend() drops, or whose slot a moved expert takes, survives in RAM when it has no
            // copy there: copied back on the copy stream before the moves overwrite or cudaFree releases its bytes
            if(demote && host_pool){
                auto rescue=[&](ExpertId x,size_t slot){
                    if(host.count(x))return;
                    std::vector<SlotPool::Allocation> held;
                    const int hs=admit_host(x,false,&held);
                    if(hs<0)return;
                    ck(cudaMemcpyAsync(static_cast<char*>(host_arena->data())+hoff(size_t(hs)),sptr(slot),records.at(x).bytes,
                        cudaMemcpyDeviceToHost,copy));
                    cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,copy));
                    demoting[x]=done;rescuing.push_back({x,done,std::move(held)});++counters.demotions;++counters.rescued;
                };
                for(const auto& m:moves){
                    if(m.evicted<0)continue;
                    const auto x=ExpertId(m.evicted);
                    if(was[x]>=0 && pool.residency(x)<0)rescue(x,size_t(was[x]));   // evicted for good (not moved on)
                }
                for(auto id:dropped)if(was[id]>=0 && pool.residency(id)<0)rescue(id,size_t(was[id]));
                for(const auto& m:moves)if(m.evicted>=0 && !host.count(ExpertId(m.evicted)) && pool.residency(ExpertId(m.evicted))<0)++counters.lost_lend;
                for(auto id:dropped)if(!host.count(id))++counters.lost_lend;
            }
            auto* views=static_cast<DeviceExpert*>(entries->data());
            auto* gens=static_cast<uint32_t*>(generations->data());
            for(const auto& m:moves){
                const auto& r=records.at(m.id);
                ck(cudaMemcpyAsync(sptr(m.to),sptr(m.from),r.bytes,cudaMemcpyDeviceToDevice,copy));
                uint32_t generation=++gens[m.to];if(!generation)generation=++gens[m.to];
                auto* base=sptr(m.to);
                views[m.id]={base+r.gate.offset,base+r.gate_scale.offset,base+r.up.offset,base+r.up_scale.offset,base+r.down.offset,base+r.down_scale.offset,
                             cfg.ready_flags?ready+m.to:nullptr,generation,int32_t(m.to)};
                ck(cudaMemcpyAsync(table+m.id,views+m.id,sizeof(DeviceExpert),cudaMemcpyHostToDevice,mapping));
                if(cfg.ready_flags)ck(cudaMemcpyAsync(ready+m.to,gens+m.to,sizeof(uint32_t),cudaMemcpyHostToDevice,copy));
                ++counters.evictions;++counters.vram.evictions;
                if(prefetched.erase(ExpertId(m.evicted))){++counters.prefetch_wasted;counters.vram.wasted_bytes+=records.at(ExpertId(m.evicted)).bytes;}
            }
            for(auto id:dropped){++counters.evictions;++counters.vram.evictions;prefetched.erase(id);}
            ck(cudaStreamSynchronize(copy));ck(cudaStreamSynchronize(mapping));
            for(const auto& m:moves){ck(cudaEventRecord(slot_copy[m.to],copy));ck(cudaEventRecord(slot_mapping[m.to],mapping));known_ready[m.to]=true;}
            for(auto j:slots)known_ready[j]=false;
            lend_counters.move_ms+=ms(t0);t0=Clock::now();
            ck(cudaFree(lend_base[k]));lend_base[k]=nullptr;
            lend_counters.free_ms+=ms(t0);
            ++done;++lend_counters.lends;lend_counters.moved+=moves.size();lend_counters.dropped+=dropped.size();
        }
        return done;
    }
    size_t reclaim(size_t margin){
        size_t done=0;
        for(size_t k=0;k<lend_base.size();++k){
            if(lend_base[k])continue;
            size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
            if(free<lend_chunk_bytes+margin)break;
            void* p=nullptr;
            const auto t0=Clock::now();
            const auto rc=cudaMalloc(&p,lend_chunk_bytes);
            lend_counters.malloc_ms+=double(ns(Clock::now()-t0))/1e6;
            if(rc!=cudaSuccess){cudaGetLastError();++lend_counters.failed;break;}
            lend_base[k]=static_cast<uint8_t*>(p);
            for(size_t i=0;i<lend_per;++i){const size_t j=lend_first+k*lend_per+i;known_ready[j]=false;pool.set_lent(j,false);}
            ++done;++lend_counters.reclaims;
        }
        return done;
    }
    int admit_host(ExpertId id,bool speculative,std::vector<SlotPool::Allocation>* hold=nullptr){
        if(!host_pool)return -1;
        if(pageable_host && ram_pressure.load(std::memory_order_acquire)){++counters.ram_admission_blocked;return -1;}
        struct Timed{Stats& c;Clock::time_point t;~Timed(){c.admit_ns+=ns(Clock::now()-t);}} timed{counters,Clock::now()};   // s0ma change 65
        std::vector<SlotPool::Allocation> a;
        try{a=host_pool->acquire({id},true);}catch(const std::runtime_error&){
            const int cls=host_pool->class_of(id);
            const uint8_t c=cls>=0?uint8_t(cls):uint8_t(0);
            if(pageable_host && placed && (!ram_low_bytes || mem_available_bytes()>=ram_target_bytes+(512ULL<<20)) && activate_class_chunk(c)){
                try{a=host_pool->acquire({id},true);}catch(const std::runtime_error&){++counters.ram_admission_blocked;return -1;}
            } else {++counters.ram_admission_blocked;return -1;}
        }
        if(policy_audit.is_open())audit_ram.insert(audit_ram.end(),a.begin(),a.end());
        auto v=a.front();
        if(!v.hit){
            if(!host_arena)host_arena=std::make_shared<HostBuffer>(host_total,true);
            if(v.evicted>=0 && placed && pool.residency(ExpertId(v.evicted))<0)++counters.lost_ram;   // s0ma change 65
            if(v.evicted>=0){host.erase(ExpertId(v.evicted));++counters.ram.evictions;if(host_prefetched.erase(ExpertId(v.evicted)))counters.ram.wasted_bytes+=records.at(ExpertId(v.evicted)).bytes;}
            host[id]=hoff(v.slot);++counters.ram.promotions;
            if(speculative)host_prefetched.insert(id);
        }
        if(hold)hold->insert(hold->end(),a.begin(),a.end());else host_pool->release(a);
        return int(v.slot);
    }
    void order(const SlotPool::Allocation& a,cudaStream_t consumer) {
        if(known_ready[a.slot])return;
        auto map=slot_mapping[a.slot];auto rc=cudaEventQuery(map);
        if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(consumer,map,0));else ck(rc);
        if(!cfg.ready_flags){rc=cudaEventQuery(slot_copy[a.slot]);if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(consumer,slot_copy[a.slot],0));else ck(rc);}
    }
    // s0ma change 142: the consumer of a split upload waits for its mapping and its head only
    void order_head(const SlotPool::Allocation& a,cudaStream_t consumer) {
        auto map=slot_mapping[a.slot];auto rc=cudaEventQuery(map);
        if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(consumer,map,0));else ck(rc);
        rc=cudaEventQuery(slot_head[a.slot]);if(rc==cudaErrorNotReady)ck(cudaStreamWaitEvent(consumer,slot_head[a.slot],0));else ck(rc);
    }
    // returns true when the upload was split (change 142: demand uploads from RAM, split on, a record that splits)
    bool upload(const SlotPool::Allocation& a,void* src,size_t bytes,bool is_prefetch,bool copy_bytes,cudaStream_t cs,bool may_split=false) {
        if(!cs)cs=copy;
        size_t chunk=cfg.h2d_chunk_bytes?cfg.h2d_chunk_bytes:bytes;
        const size_t hb=may_split && !slot_head.empty() && copy_bytes && !is_prefetch?head_bytes(records.at(a.id)):0;
        if(!slot_split.empty())slot_split[a.slot]=hb?1:0;
        if(hb){   // the head, its event, then the rest
            for(size_t off=0;off<hb;off+=chunk)ck(cudaMemcpyAsync(sptr(a.slot)+off,static_cast<char*>(src)+off,std::min(chunk,hb-off),cudaMemcpyHostToDevice,cs));
            ck(cudaEventRecord(slot_head[a.slot],cs));
            for(size_t off=hb;off<bytes;off+=chunk)ck(cudaMemcpyAsync(sptr(a.slot)+off,static_cast<char*>(src)+off,std::min(chunk,bytes-off),cudaMemcpyHostToDevice,cs));
            ++split_uploads;
        }
        else if(copy_bytes)for(size_t off=0;off<bytes;off+=chunk)ck(cudaMemcpyAsync(sptr(a.slot)+off,static_cast<char*>(src)+off,std::min(chunk,bytes-off),cudaMemcpyHostToDevice,cs));
        counters.h2d_bytes+=bytes;counters.layers[expert_layer(a.id)].h2d_bytes+=bytes;
        if(is_prefetch)counters.prefetch_h2d_bytes+=bytes;
        if(cfg.ready_flags)ck(cudaMemcpyAsync(ready+a.slot,static_cast<uint32_t*>(generations->data())+a.slot,sizeof(uint32_t),cudaMemcpyHostToDevice,cs));
        ck(cudaEventRecord(slot_copy[a.slot],cs));
        ck(cudaEventRecord(cs==pcopy?pcopy_idle:copy_idle,cs));
        return hb!=0;
    }
};
OffloadStore::OffloadStore(std::vector<Record> r,Config c):impl_(new Impl(std::move(r),c)){}
OffloadStore::~OffloadStore()=default;
OffloadStore::Lease OffloadStore::need_now(std::vector<ExpertId> ids,cudaStream_t stream) {
    auto f=impl_->submit([this,ids=std::move(ids),stream]{return impl_->load(ids,stream,false);});
    impl_->spin_for(f);   // s0ma change 83
    return f.get();
}
OffloadStore::Lease OffloadStore::need_streamed(std::vector<ExpertId> ids,cudaStream_t stream,ReadyCallback ready) {
    if(!ready)throw std::invalid_argument("empty ready callback");
    return impl_->submit([this,ids=std::move(ids),stream,ready=std::move(ready)]{return impl_->load(ids,stream,false,ready);}).get();
}
OffloadStore::Lease OffloadStore::need_streamed_batches(std::vector<ExpertId> ids,cudaStream_t stream,ReadyBatchCallback ready,bool drift_demand) {
    if(!ready)throw std::invalid_argument("empty ready batch callback");
    auto f=impl_->submit([this,ids=std::move(ids),stream,ready=std::move(ready),drift_demand]{return impl_->load(ids,stream,false,{},ready,true,drift_demand);});
    impl_->spin_for(f);   // s0ma change 83
    return f.get();
}
void OffloadStore::stream_prefill(std::vector<ExpertId> ids,cudaStream_t stream,ReadyCallback ready,size_t window) {
    if(!ready)throw std::invalid_argument("empty prefill callback");
    std::set<ExpertId> seen;std::vector<ExpertId> unique;
    for(auto id:ids)if(seen.insert(id).second)unique.push_back(id);
    if(!window)window=std::min(impl_->cfg.staging_slots,impl_->cfg.slots);
    if(!window || window>impl_->cfg.slots)throw std::invalid_argument("prefill ring window");
    for(size_t first=0;first<unique.size();first+=window){
        size_t end=std::min(first+window,unique.size());
        auto lease=need_streamed({unique.begin()+first,unique.begin()+end},stream,ready);
        retire(std::move(lease),stream);
    }
}
OffloadStore::PrefetchTicket OffloadStore::prefetch(std::vector<ExpertId> ids,PrefetchPriority priority){return prefetch_impl(std::move(ids),priority,false);}
OffloadStore::PrefetchTicket OffloadStore::prefetch_ram(std::vector<ExpertId> ids,PrefetchPriority priority){return prefetch_impl(std::move(ids),priority,true);}
OffloadStore::PrefetchTicket OffloadStore::prefetch_ram_capped(std::vector<ExpertId> ids,size_t max_uploads,PrefetchPriority priority){return prefetch_impl(std::move(ids),priority,true,max_uploads);}
void OffloadStore::read_ahead(std::vector<ExpertId> ids){
    if(!impl_->spec_n || ids.empty())return;
    check_error();
    impl_->submit([this,ids=std::move(ids)]{
        std::vector<ExpertId> nvme;
        for(auto id:ids)if(impl_->records.count(id) && !impl_->host.count(id) && impl_->pool.residency(id)<0)nvme.push_back(id);
        impl_->spec_enqueue(nvme);
    },int(PrefetchPriority::NextLayer));
}
OffloadStore::PrefetchTicket OffloadStore::prefetch_impl(std::vector<ExpertId> ids,PrefetchPriority priority,bool ram_only,size_t max_uploads) {
    if(unsigned(priority)>2)throw std::invalid_argument("prefetch priority");
    struct State {
        std::promise<PrefetchResult> promise;
        PrefetchResult result;
        std::exception_ptr error;
        std::shared_ptr<std::atomic<bool>> cancelled=std::make_shared<std::atomic<bool>>(false);
        size_t uploads_left=SIZE_MAX;   // s0ma change 141 (chunks run one after another on the worker)
    };
    check_error();
    auto state=std::make_shared<State>();state->result.requested=ids.size();state->uploads_left=max_uploads;
    PrefetchTicket ticket{++impl_->ticket_serial,state->promise.get_future().share(),state->cancelled};
    if(ids.empty()){state->promise.set_value(state->result);return ticket;}
    for(size_t first=0;first<ids.size();first+=impl_->cfg.prefetch_batch) {
        size_t end=std::min(ids.size(),first+impl_->cfg.prefetch_batch);bool last=end==ids.size();
        std::vector<ExpertId> chunk(ids.begin()+first,ids.begin()+end);
        impl_->submit([this,chunk=std::move(chunk),state,last,ram_only]()mutable{
            if(state->cancelled->load() || state->error){state->result.cancelled+=chunk.size();impl_->counters.prefetch_cancelled+=chunk.size();}
            else try{
                if(ram_only){auto end=std::remove_if(chunk.begin(),chunk.end(),[this](ExpertId id){impl_->records.at(id);return !impl_->host.count(id) && impl_->pool.residency(id)<0;});size_t n=chunk.end()-end;
                    impl_->spec_enqueue(std::vector<ExpertId>(end,chunk.end()));   // s0ma change 8 (no-op unless DS41_MOE_SPEC_NVME)
                    chunk.erase(end,chunk.end());state->result.cancelled+=n;impl_->counters.prefetch_cancelled+=n;
                    if(state->uploads_left!=SIZE_MAX){   // s0ma change 141: the VRAM-resident ones out too, then the cap
                        auto vram=std::remove_if(chunk.begin(),chunk.end(),[this](ExpertId id){return impl_->pool.residency(id)>=0;});
                        chunk.erase(vram,chunk.end());
                        if(chunk.size()>state->uploads_left){size_t over=chunk.size()-state->uploads_left;chunk.resize(state->uploads_left);
                            state->result.cancelled+=over;impl_->counters.prefetch_cancelled+=over;}
                        state->uploads_left-=chunk.size();}}
                if(auto e=impl_->error())std::rethrow_exception(e);if(!chunk.empty())impl_->load(chunk,nullptr,true);state->result.submitted+=chunk.size();}catch(...){state->error=std::current_exception();}
            if(last){if(state->error)state->promise.set_exception(state->error);else state->promise.set_value(state->result);}
        },int(priority));
    }
    return ticket;
}
OffloadStore::PrefetchTicket OffloadStore::refill_host(std::vector<ExpertId> ids,uint64_t idle_ns,size_t byte_budget){
    check_error();
    struct State{std::promise<PrefetchResult> promise;PrefetchResult result;std::exception_ptr error;size_t budget;Clock::time_point deadline;std::shared_ptr<std::atomic<bool>> cancelled=std::make_shared<std::atomic<bool>>(false);};
    auto state=std::make_shared<State>();state->budget=byte_budget;state->result.requested=ids.size();
    state->deadline=Clock::now()+std::chrono::nanoseconds(std::min<uint64_t>(idle_ns,60'000'000'000ULL));
    PrefetchTicket ticket{++impl_->ticket_serial,state->promise.get_future().share(),state->cancelled};
    if(ids.empty()){state->promise.set_value(state->result);return ticket;}
    for(size_t j=0;j<ids.size();++j){auto id=ids[j];bool last=j+1==ids.size();
        impl_->submit([this,id,last,state]{
            bool skip=state->cancelled->load() || bool(state->error) || !impl_->cfg.dynamic_host || !impl_->host_pool;
            try{
                if(auto e=impl_->error())std::rethrow_exception(e);
                const auto& record=impl_->records.at(id);size_t bytes=0;for(const auto& e:record.extents)bytes+=e.bytes;
                auto now=Clock::now();auto cost=std::chrono::nanoseconds(uint64_t(std::ceil(bytes/impl_->cfg.refill_gbps))+250'000);
                {std::lock_guard<std::mutex> lock(impl_->mutex);skip=skip || !impl_->demand.empty();}
                auto rc=cudaEventQuery(impl_->copy_idle);if(rc!=cudaSuccess && rc!=cudaErrorNotReady)ck(rc);
                skip=skip || rc==cudaErrorNotReady || impl_->host.count(id) || bytes>state->budget || now<impl_->refill_next || now+cost>state->deadline;
                if(!skip){
                    int slot=impl_->admit_host(id,true);if(slot<0)skip=true;
                    else {
                        try{impl_->reader.read({&record},{static_cast<char*>(impl_->host_arena->data())+impl_->hoff(size_t(slot))});}
                        catch(...){impl_->fail(std::current_exception());throw;}
                        state->budget-=bytes;impl_->counters.refill_bytes+=bytes;impl_->counters.nvme_bytes+=bytes;
                        impl_->counters.layers[expert_layer(id)].nvme_bytes+=bytes;
                        impl_->refill_next=now+cost;++state->result.submitted;
                    }
                }
            }catch(...){state->error=std::current_exception();skip=true;}
            if(skip){++state->result.cancelled;++impl_->counters.refill_skipped;}
            if(last){if(state->error)state->promise.set_exception(state->error);else state->promise.set_value(state->result);}
        },int(PrefetchPriority::Session));
    }
    return ticket;
}
size_t OffloadStore::warm_host(std::vector<ExpertId> ids,size_t byte_budget){
    check_error();
    return impl_->submit([this,ids=std::move(ids),byte_budget]{return impl_->warm_host(ids,byte_budget);}).get();
}
void OffloadStore::cancel(const PrefetchTicket& ticket)noexcept {if(ticket.cancelled)ticket.cancelled->store(true);}
std::future<void> OffloadStore::prefetch(std::vector<ExpertId> ids) {
    auto ticket=prefetch(std::move(ids),PrefetchPriority::NextLayer);
    return impl_->submit([ticket]{ticket.completion.get();},int(PrefetchPriority::NextLayer));
}
void OffloadStore::retire(Lease lease,cudaStream_t stream) {retire_async(std::move(lease),stream).get();}
std::future<void> OffloadStore::retire_async(Lease lease,cudaStream_t stream) {
    if(lease.owner!=reinterpret_cast<uintptr_t>(impl_.get()))throw std::logic_error("lease belongs to another store");
    // Record the event on the calling thread after graph submission, then
    // register it with the scheduler before accepting a later need call.
    cudaEvent_t done;ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));ck(cudaEventRecord(done,stream));
    auto accepted=std::make_shared<bool>(false);
    auto guard=std::shared_ptr<CUevent_st>(done,[accepted](cudaEvent_t e){if(!*accepted)cudaEventDestroy(e);});
    return impl_->submit([this,lease=std::move(lease),done,guard,accepted]{
        auto it=impl_->live.find(lease.serial);
        if(it==impl_->live.end()){throw std::logic_error("lease already retired or from another store");}
        impl_->retired.push_back({std::move(it->second),done,true});*accepted=true;impl_->live.erase(it);
    });
}
void OffloadStore::pin_vram(std::vector<ExpertId> ids) {
    impl_->submit([this,ids=std::move(ids)]{
        auto lease=impl_->load(ids,nullptr,false,{}, {},false);ck(cudaStreamSynchronize(impl_->copy));
        ck(cudaStreamSynchronize(impl_->mapping));
        for(auto a:lease.allocations){impl_->pool.pin(a.id);impl_->known_ready[a.slot]=true;}
        impl_->pool.release(lease.allocations);impl_->live.erase(lease.serial);
    }).get();
}
void OffloadStore::pin_host(std::vector<ExpertId> ids) {
    impl_->submit([this,ids=std::move(ids)]{
        std::set<ExpertId> distinct(ids.begin(),ids.end());
        for(auto id:distinct)impl_->records.at(id);
        // s0ma change 63: the seeds are read 64 records at a time, each straight into its own RAM slot (as warm_host
        // reads), not one record at a time. Same records, same slots: each is pinned before its batch is read, so no
        // slot is reused within a batch.
        std::vector<const Record*> refs;std::vector<void*> fixed;
        auto flush=[&]{
            if(refs.empty())return;
            try{impl_->reader.stream_mixed(refs,{},fixed,{},{},impl_->cfg.io_chunk_bytes);}catch(...){impl_->fail(std::current_exception());throw;}
            refs.clear();fixed.clear();
        };
        size_t seeded_n=0;
        for(auto id:distinct){
            bool hit=impl_->host.count(id);
            int slot=impl_->admit_host(id,false);
            if(slot<0 && impl_->pageable_host){
                const int cls=impl_->host_pool->class_of(id);
                const uint8_t c=cls>=0?uint8_t(cls):uint8_t(0);
                const uint64_t avail=Impl::mem_available_bytes();
                const bool can_grow=!impl_->cfg.dynamic_host || !impl_->ram_low_bytes || avail>=impl_->ram_target_bytes+(256ULL<<20);
                if(can_grow && impl_->activate_class_chunk(c)){
                    slot=impl_->admit_host(id,false);
                } else if(impl_->cfg.dynamic_host){
                    flush();
                    size_t active_n=0, parked_n=0;
                    for(const auto& ch:impl_->host_chunks)++(ch.active?active_n:parked_n);
                    std::cerr<<std::fixed<<std::setprecision(1)
                             <<"host paging: paused startup seeding at "<<seeded_n<<"/"<<distinct.size()
                             <<" experts (MemAvailable "<<double(avail)/(1ULL<<30)<<" GiB < target "
                             <<double(impl_->ram_target_bytes)/(1ULL<<30)<<" GiB; "<<active_n
                             <<" active pinned chunks, "<<parked_n<<" parked; rest served on demand from NVMe)\n";
                    return;
                }
            }
            if(slot<0)throw std::runtime_error("pinned host budget exceeded");
            impl_->host_pool->pin(id);++seeded_n;
            if(!hit){refs.push_back(&impl_->records.at(id));fixed.push_back(static_cast<char*>(impl_->host_arena->data())+impl_->hoff(size_t(slot)));}
            if(refs.size()==64)flush();
        }
        flush();
    }).get();
}
OffloadStore::HostLease OffloadStore::borrow_host(std::vector<ExpertId> ids) {
    return impl_->submit([this,ids=std::move(ids)]{
        HostLease lease;
        std::set<ExpertId> seen;
        for(auto id:ids) {
            if(!seen.insert(id).second)continue;
            const auto& record=impl_->records.at(id); // validate nonresident IDs too
            HostView view;view.id=id;view.record=record;
            auto h=impl_->host.find(id);
            if(h!=impl_->host.end()) {
                if(auto d=impl_->demoting.find(id);d!=impl_->demoting.end())ck(cudaEventSynchronize(d->second));
                lease.backing_=impl_->host_arena;
                lease.retention_.push_back(impl_->host_pool->retain(id));
                view.data=static_cast<const uint8_t*>(lease.backing_->data())+h->second;
                view.device_data=static_cast<const uint8_t*>(lease.backing_->device_data())+h->second;
            }
            lease.views.push_back(std::move(view));
        }
        return lease;
    }).get();
}
void OffloadStore::cache_policy(CachePolicy options) {
    impl_->submit([this,options]{
        if(impl_->placed || !impl_->live.empty() || !impl_->retired.empty())throw std::logic_error("cache policy requires pre-placement store");
        impl_->policy_options=options;impl_->apply_options();
    }).get();
}
void OffloadStore::place(const Placement& input) {
    Placement p=input;
    if(impl_->policy_options.decay256 || impl_->policy_options.drift_0_50)p.decay_interval=256;
    // s0ma change 22: the VRAM cache's LFU knobs for A/B benches (placement only, so tokens are unchanged):
    // DS41_VRAM_RECENT=N (slots used in the last N touches of their layer are not evicted first; published 2) and
    // DS41_VRAM_DECAY=N (counts decay every N touches of a layer; published 256 with decay256/drift, else 32).
    if(long n=Impl::env_knob("DS41_VRAM_RECENT");n>=0)p.recent_window=unsigned(n);
    if(long n=Impl::env_knob("DS41_VRAM_DECAY");n>=0)p.decay_interval=unsigned(n);
    // Placement is a startup operation; fixed allocations cannot grow here.
    impl_->submit([this,p]{
        if(!impl_->live.empty() || !impl_->retired.empty())throw std::logic_error("placement requires quiescent startup store");
        if(p.vram_pins.size()>impl_->cfg.slots || p.host_residents.size()>impl_->host_slot_count)
            throw std::runtime_error("placement exceeds configured tier capacity");
        std::set<ExpertId> selected;std::array<size_t,43> pins{};size_t planned=p.vram_pins.size();
        for(auto n:p.dynamic_slots_per_layer)planned+=n;
        if(planned>impl_->cfg.slots)throw std::runtime_error("placement dynamic/pin slot budget exceeded");
        for(auto id:p.vram_pins){impl_->records.at(id);if(!selected.insert(id).second)throw std::invalid_argument("duplicate placement ID");++pins[expert_layer(id)];}
        for(auto id:p.host_residents){impl_->records.at(id);if(!selected.insert(id).second)throw std::invalid_argument("overlapping placement ID");}
        for(unsigned l=0;l<43;++l)if(p.dynamic_slots_per_layer[l]>(l<40?384u:128u)-pins[l])throw std::invalid_argument("layer dynamic budget exceeds experts");
        if(impl_->placed && impl_->policy_options.drift_0_50)throw std::logic_error("drift placement already initialized");
        if(impl_->policy_options.drift_0_50 && (!impl_->host_pool || !impl_->cfg.dynamic_host))
            throw std::invalid_argument("drift requires dynamic host pool");
        impl_->pool.policy(p);impl_->apply_options();
        if(impl_->policy_options.drift_0_50) {
            impl_->drift=std::make_unique<DriftPolicy>(p,impl_->pool,*impl_->host_pool);
        }
        impl_->placed=true;
        if(impl_->host_pool && p.hard_layer_budgets){Placement h;h.hard_layer_budgets=true;h.dynamic_slots_per_layer=p.host_slots_per_layer;h.recent_window=impl_->cfg.host_recent_window;h.decay_interval=impl_->cfg.host_decay_interval;h.distinct_lfu=impl_->cfg.distinct_lfu;impl_->host_pool->policy(h);}
    }).get();
    pin_host(p.host_residents);
    if(impl_->cfg.dynamic_host)impl_->submit([this,p]{for(auto id:p.host_residents)impl_->host_pool->unpin(id);}).get();
    pin_vram(p.vram_pins);
    // s0ma change 63: experts loaded into the empty dynamic VRAM slots, 64 at a time, as pin_vram loads (from the drive,
    // no RAM admission) but left unpinned. Before the lendable slots join, so none lands in a slot a prompt frees.
    // A load that had to evict (no empty slot of its class left) stops the preload there.
    if(!p.vram_preload.empty()){
        std::set<ExpertId> taken(p.vram_pins.begin(),p.vram_pins.end());
        taken.insert(p.host_residents.begin(),p.host_residents.end());
        std::set<ExpertId> seen;
        for(auto id:p.vram_preload)
            if(taken.count(id) || !seen.insert(id).second || !impl_->records.count(id))
                throw std::invalid_argument("vram_preload: an id pinned, seeded, repeated or without a record");
        size_t loaded=0,evicted=0;
        for(size_t i=0;i<p.vram_preload.size() && !evicted;i+=64){
            std::vector<ExpertId> chunk(p.vram_preload.begin()+i,p.vram_preload.begin()+std::min(i+64,p.vram_preload.size()));
            evicted=impl_->submit([this,chunk]{
                auto lease=impl_->load(chunk,nullptr,false,{},{},false);
                ck(cudaStreamSynchronize(impl_->copy));ck(cudaStreamSynchronize(impl_->mapping));
                size_t ev=0;
                for(auto a:lease.allocations){impl_->known_ready[a.slot]=true;if(!a.hit && a.evicted>=0)++ev;}
                impl_->pool.release(lease.allocations);impl_->live.erase(lease.serial);
                return ev;
            }).get();
            loaded+=chunk.size();
        }
        impl_->preloaded=loaded;impl_->preload_evicted=evicted;
    }
    // s0ma change 51: the lendable slots join the pool once the pins are placed
    impl_->submit([this]{for(size_t j=0;j<impl_->lend_n;++j)impl_->pool.set_lent(impl_->lend_first+j,false);}).get();
}
OffloadStore::Admission OffloadStore::admit_begin(const std::vector<ExpertId>& ids,const std::vector<uint32_t>& credit,size_t budget){
    if(credit.size()!=ids.size())throw std::invalid_argument("admit_begin: a credit for each id");
    check_error();
    return impl_->submit([this,ids,credit,budget]{
        auto& I=*impl_;Admission a;
        if(!I.cfg.dynamic_host||!I.host_pool)return a;
        std::vector<SlotPool::Allocation> held;
        for(size_t j=0;j<ids.size();++j){
            const auto id=ids[j];const auto& r=I.records.at(id);
            if(I.host.count(id)||I.pool.residency(id)>=0)continue;
            if(a.bytes+r.bytes>budget)break;
            const int slot=I.admit_host(id,true,&held);
            if(slot<0)break;
            I.host_pool->boost(id,credit[j]);
            a.ids.push_back(id);a.dst.push_back(static_cast<char*>(I.host_arena->data())+I.hoff(size_t(slot)));a.bytes+=r.bytes;
            I.counters.refill_bytes+=r.bytes;
        }
        a.token=++I.admit_serial;I.admitting.emplace(a.token,std::move(held));
        return a;
    }).get();
}
OffloadStore::Admission OffloadStore::admit_vram_begin(const std::vector<ExpertId>& ids,const std::vector<uint32_t>& credit,size_t budget){
    if(credit.size()!=ids.size())throw std::invalid_argument("admit_vram_begin: a credit for each id");
    check_error();
    return impl_->submit([this,ids,credit,budget]{
        auto& I=*impl_;Admission a;
        auto* views=static_cast<DeviceExpert*>(I.entries->data());
        auto* gens=static_cast<uint32_t*>(I.generations->data());
        std::vector<SlotPool::Allocation> held;
        for(size_t j=0;j<ids.size();++j){
            const auto id=ids[j];const auto& r=I.records.at(id);
            if(I.pool.residency(id)>=0)continue;
            if(a.bytes+r.bytes>budget)break;
            std::vector<SlotPool::Allocation> got;
            try{got=I.pool.acquire({id},true);}catch(const std::runtime_error&){break;}   // no unleased slot of its class
            const auto s=got.front();
            if(s.evicted>=0){
                const auto x=ExpertId(s.evicted);
                ++I.counters.evictions;++I.counters.vram.evictions;++I.vram_admit.victims;
                if(!I.host.count(x))++I.vram_admit.victims_dropped;
                if(I.prefetched.erase(x)){++I.counters.prefetch_wasted;I.counters.vram.wasted_bytes+=I.records.at(x).bytes;}
            }
            I.pool.boost(id,credit[j]);
            I.known_ready[s.slot]=false;
            uint32_t generation=++gens[s.slot];if(!generation)generation=++gens[s.slot];
            auto* base=I.sptr(s.slot);
            views[id]={base+r.gate.offset,base+r.gate_scale.offset,base+r.up.offset,base+r.up_scale.offset,base+r.down.offset,base+r.down_scale.offset,
                       I.cfg.ready_flags?I.ready+s.slot:nullptr,generation,int32_t(s.slot)};
            ck(cudaMemcpyAsync(I.table+id,views+id,sizeof(DeviceExpert),cudaMemcpyHostToDevice,I.mapping));
            held.push_back(s);a.ids.push_back(id);a.dst.push_back(base);a.bytes+=r.bytes;
        }
        ck(cudaStreamSynchronize(I.mapping));
        for(auto s:held)ck(cudaEventRecord(I.slot_mapping[s.slot],I.mapping));
        a.token=++I.admit_serial;I.admitting_vram.emplace(a.token,std::move(held));
        return a;
    }).get();
}
void OffloadStore::admit_vram_end(Admission a){
    impl_->submit([this,token=a.token]{
        auto& I=*impl_;
        auto it=I.admitting_vram.find(token);
        if(it==I.admitting_vram.end())throw std::logic_error("admit_vram_end: unknown admission");
        for(auto s:it->second){
            if(I.cfg.ready_flags)ck(cudaMemcpyAsync(I.ready+s.slot,static_cast<uint32_t*>(I.generations->data())+s.slot,sizeof(uint32_t),cudaMemcpyHostToDevice,I.copy));
            ck(cudaEventRecord(I.slot_copy[s.slot],I.copy));
            ++I.vram_admit.experts;I.vram_admit.bytes+=I.records.at(s.id).bytes;
        }
        ck(cudaStreamSynchronize(I.copy));
        for(auto s:it->second)I.known_ready[s.slot]=true;
        if(!it->second.empty())I.pool.release(it->second);
        I.admitting_vram.erase(it);
    }).get();
}
OffloadStore::VramAdmitStats OffloadStore::vram_admit_stats(){return impl_->submit([this]{return impl_->vram_admit;}).get();}
void OffloadStore::admit_end(Admission a){
    impl_->submit([this,token=a.token]{
        auto it=impl_->admitting.find(token);
        if(it==impl_->admitting.end())throw std::logic_error("admit_end: unknown admission");
        if(!it->second.empty())impl_->host_pool->release(it->second);
        impl_->admitting.erase(it);
    }).get();
}
void OffloadStore::log_nvme_misses(bool on){impl_->miss_on.store(on);}
std::pair<size_t,size_t> OffloadStore::preload_result() const{return {impl_->preloaded,impl_->preload_evicted};}
std::pair<uint64_t,uint64_t> OffloadStore::demand_totals() const{
    return {impl_->demand_host_hits.load(std::memory_order_relaxed),impl_->demand_nvme.load(std::memory_order_relaxed)};
}
std::vector<ExpertId> OffloadStore::take_ram_hits(){std::vector<ExpertId> out;std::lock_guard<std::mutex> l(impl_->miss_m);out.swap(impl_->ram_log);return out;}
std::vector<ExpertId> OffloadStore::take_nvme_misses(){std::vector<ExpertId> out;std::lock_guard<std::mutex> l(impl_->miss_m);out.swap(impl_->miss_log);return out;}
size_t OffloadStore::lend(size_t chunks){check_error();return impl_->submit([this,chunks]{return impl_->lend(chunks);}).get();}
size_t OffloadStore::reclaim(size_t margin){check_error();return impl_->submit([this,margin]{return impl_->reclaim(margin);}).get();}
OffloadStore::LendInfo OffloadStore::lend_info(){return impl_->submit([this]{auto x=impl_->lend_counters;x.lent=0;
    for(auto b:impl_->lend_base)if(!b)++x.lent;return x;}).get();}
OffloadStore::Lease OffloadStore::borrow_vram(std::vector<ExpertId> ids,cudaStream_t consumer){
    return impl_->submit([this,ids=std::move(ids),consumer]{
        std::vector<ExpertId> hits;for(auto id:ids){impl_->records.at(id);if(impl_->pool.residency(id)>=0)hits.push_back(id);}
        auto allocations=impl_->pool.borrow(hits);
        try{for(auto a:allocations)impl_->order(a,consumer);auto serial=++impl_->serial;impl_->live.emplace(serial,allocations);return Lease{serial,std::move(allocations),reinterpret_cast<uintptr_t>(impl_.get())};}
        catch(...){impl_->pool.release(allocations);throw;}
    }).get();
}
void OffloadStore::reset_history(){impl_->submit([this]{impl_->pool.reset_history();if(impl_->host_pool)impl_->host_pool->reset_history();}).get();}
void OffloadStore::report_error(std::exception_ptr error)noexcept{impl_->fail(error);}
void OffloadStore::check_error(){if(auto e=impl_->error())std::rethrow_exception(e);}
std::vector<uint8_t> OffloadStore::residency_snapshot(){return impl_->submit([this]{std::vector<uint8_t> result(expert_count);for(auto [id,record]:impl_->records)result[id]=(impl_->pool.residency(id)>=0?1:0)|(impl_->host.count(id)?2:0);return result;}).get();}
const DeviceExpert* OffloadStore::table()const{return impl_->table;}
int OffloadStore::residency(ExpertId id){return impl_->submit([this,id]{return impl_->pool.residency(id);}).get();}
cudaEvent_t OffloadStore::rest_event(ExpertId id){   // s0ma change 142: called on the worker, from a ready callback
    auto& I=*impl_;if(I.slot_split.empty())return nullptr;
    const int slot=I.pool.residency(id);if(slot<0 || !I.slot_split[size_t(slot)])return nullptr;
    auto rc=cudaEventQuery(I.slot_copy[size_t(slot)]);if(rc==cudaSuccess)return nullptr;if(rc!=cudaErrorNotReady)ck(rc);
    return I.slot_copy[size_t(slot)];
}
Stats OffloadStore::stats(){return impl_->submit([this]{auto s=impl_->counters;s.spec_reads=impl_->spec_reads;s.spec_hits=impl_->spec_hits;
    s.spec_waits=impl_->spec_waits;s.spec_dropped=impl_->spec_dropped;s.spec_queued=impl_->spec_queued;s.split_uploads=impl_->split_uploads;return s;}).get();}
} // namespace ds41
