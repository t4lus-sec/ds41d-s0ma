#include "ds41/store.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <cstring>
#include <limits>
#include <tuple>
#include <stdexcept>
#include <unordered_set>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef near
#undef far
#undef small
#undef interface
#undef ERROR
#undef DELETE
#else
#include <sys/mman.h>
#endif
#ifdef DS41_CUDA
#include <cuda_runtime.h>
#endif

namespace ds41 {
static unsigned layer_of(ExpertId e){return e<40*384?e/384:40+(e-40*384)/128;}
// s0ma change 31: DS41_MOE_LAYER_BUDGETS=0|vram|ram turns off the placement's per-layer soft budgets (an over-budget
// layer's experts are evicted first) in both pools, the VRAM one or the RAM one: eviction is then the pool's LFU
// alone, as the probe's replay models it. Only which expert is evicted changes, never what is computed.
static bool layer_budgets_off(bool host) {
    static const int mode = [] {
        const char *v = std::getenv("DS41_MOE_LAYER_BUDGETS");
        if (!v || !*v || std::string(v) == "1") return 0;
        if (std::string(v) == "0") return 3;
        if (std::string(v) == "vram") return 1;
        if (std::string(v) == "ram") return 2;
        throw std::invalid_argument("DS41_MOE_LAYER_BUDGETS takes 1, 0, vram or ram");
    }();
    return mode & (host ? 2 : 1);
}
// s0ma change 46: DS41_MOE_RAM_DUP_FIRST=1: a RAM copy of an expert that is also in VRAM (a RAM hit keeps its copy)
// is an eviction candidate even when recently used, so the RAM tier's room goes to experts that live nowhere else
// (fewer NVMe misses) before those copies. Placement only: which expert is evicted, never what is computed.
static bool ram_dup_first() {
    static const bool on = [] { const char *v = std::getenv("DS41_MOE_RAM_DUP_FIRST"); return v && std::string(v) == "1"; }();
    return on;
}
bool SlotPool::dup_first(ExpertId id) const {
    return ram_dup_first() && exclusive_ && host_ && peer_ && id < expert_count && peer_->residency_[id] >= 0;
}
SlotPool::SlotPool(size_t slots, unsigned recent, unsigned decay, bool distinct)
    : slots_(slots), residency_(expert_count,-1), frequency_(expert_count), last_use_(expert_count), recent_(recent), decay_(decay),distinct_(distinct) {
    retention_epochs_=std::make_shared<RetentionEpochs>();
    for(auto& e:*retention_epochs_)e.store(0);
    dirty_.fill(true);
    if (!slots) throw std::invalid_argument("empty slot pool");
}
void SlotPool::policy(const Placement& p) {
    dirty_.fill(true);
    recent_=p.recent_window;decay_=p.decay_interval;distinct_=p.distinct_lfu;
    layer_budgets_=p.dynamic_slots_per_layer;
    hard_=p.hard_layer_budgets;
    slot_layers_.clear();
    if(hard_){
        std::array<size_t,43> pins{};for(auto id:p.vram_pins)++pins.at(expert_layer(id));
        for(unsigned l=0;l<43;++l)for(size_t j=0;j<pins[l]+layer_budgets_[l];++j)slot_layers_.push_back(l);
        if(slot_layers_.size()!=slots_.size())throw std::invalid_argument("hard layer capacities must cover every slot");
        for(size_t j=0;j<slots_.size();++j)if(slots_[j].id>=0 && expert_layer(slots_[j].id)!=slot_layers_[j])throw std::logic_error("hard policy requires compatible empty/startup pool");
    }
    budgets_=std::any_of(layer_budgets_.begin(),layer_budgets_.end(),[](size_t n){return n!=0;});
}
void SlotPool::classes(std::vector<uint8_t> slot_class,std::vector<uint8_t> expert_class){
    if(slot_class.size()!=slots_.size())throw std::invalid_argument("slot classes must cover every slot");
    if(expert_class.size()!=expert_count)throw std::invalid_argument("expert classes must cover every expert");
    for(const auto& s:slots_)if(s.id>=0)throw std::logic_error("slot classes require an empty pool");
    slot_class_=std::move(slot_class);expert_class_=std::move(expert_class);classed_=true;dirty_.fill(true);
    empty_hint_.fill(0);
    uniform_=true;
    for(unsigned l=0;l<43;++l){
        unsigned first=expert_id(l,0),end=first+(l<40?384:128);
        layer_class_[l]=expert_class_[first];
        for(unsigned e=first;e<end;++e)if(expert_class_[e]!=layer_class_[l])uniform_=false;
    }
}
int SlotPool::class_of(ExpertId id)const{return classed_?int(expert_class_[id]):-1;}
bool SlotPool::fits(size_t slot,ExpertId e)const{return !classed_ || slot_class_[slot]==expert_class_[e];}
void SlotPool::reset_history(){dirty_.fill(true);std::fill(frequency_.begin(),frequency_.end(),0);std::fill(last_use_.begin(),last_use_.end(),0);layer_clocks_.fill(0);clock_=0;}
void SlotPool::touch(const std::vector<ExpertId>& ids){
    std::vector<ExpertId> unique;std::unordered_set<ExpertId> seen;
    for(auto e:ids){if(e>=expert_count)throw std::out_of_range("expert id");if(seen.insert(e).second)unique.push_back(e);}
        ++clock_;
        std::array<bool,43> layers{};
        for(auto e:unique)layers[layer_of(e)]=true;
        for(unsigned layer=0;layer<layers.size();++layer)if(layers[layer]){
            dirty_[layer]=true;
            auto clock=++layer_clocks_[layer];
            unsigned decay=late_[layer]?(host_?128u:512u):decay_;
            if(decay && clock%decay==0){
                unsigned first=layer<40?layer*384:40*384+(layer-40)*128;
                unsigned end=first+(layer<40?384:128);
                for(unsigned e=first;e<end;++e)frequency_[e]/=2;
            }
        }
        for (auto e : (distinct_?unique:ids)) { if (frequency_[e] != UINT32_MAX) ++frequency_[e]; last_use_[e] = layer_clocks_[layer_of(e)]; }
 }
std::shared_ptr<const void> SlotPool::retain(ExpertId id)const{
    int s=residency(id);if(s<0)throw std::logic_error("retain requires residency");
    if(!fast_)return slots_[s].retention;
    // The guard follows the last shared_ptr copy, including after pool destruction.
    auto epochs=retention_epochs_;auto layer=layer_of(id);
    auto token=slots_[s].retention;
    auto guard=std::shared_ptr<const void>(token.get(),[token,epochs,layer](const void*) mutable {
        token.reset();(*epochs)[layer].fetch_add(1,std::memory_order_release);
    });
    (*epochs)[layer].fetch_add(1,std::memory_order_release);
    return guard;
}
std::vector<SlotPool::Allocation> SlotPool::acquire(const std::vector<ExpertId>& input, bool prefetch) {
    std::vector<ExpertId> ids;
    std::unordered_set<ExpertId> wanted;
    for (auto e : input) {
        if (e >= expert_count) throw std::out_of_range("expert id");
        if (wanted.insert(e).second) ids.push_back(e);
    }
    // Transactional capacity check: reject before changing state.
    // s0ma change 66: (soft pools) one pass from the end (the dynamic slots; pins fill the low ones) that stops once every
    // class has enough: the same verdict without counting all ~7,000 slots on every load.
    const auto usable=[&](const Slot& s){return s.id < 0 || wanted.count(s.id) || (!s.pinned && !s.leases && s.retention.use_count()<=1);};
    if(!hard_){
        std::array<size_t,256> need{};size_t short_by=0;
        for(auto e:ids)if(need[classed_?expert_class_[e]:0]++==0)++short_by;
        for(size_t j=slots_.size();j-- >0 && short_by;){
            const auto& s=slots_[j];
            if(s.draining || s.lent || !usable(s))continue;
            auto& n=need[hint_class(j)];
            if(n && --n==0)--short_by;
        }
        if(short_by)throw std::runtime_error(classed_?"need set exceeds unleased slot capacity of its size class; split the batch":
                                                       "need set exceeds unleased slot capacity; split the batch");
    }
    size_t available = 0;
    if(hard_)for (const auto& s : slots_) {
        if (s.draining || s.lent) continue;
        if (usable(s)) ++available;
    }
    if(hard_){
        std::array<size_t,43> need{},avail{};
        for(auto e:ids)++need[expert_layer(e)];
        for(size_t j=0;j<slots_.size();++j){const auto& s=slots_[j];if(s.draining || s.lent)continue;if(s.id<0 || wanted.count(s.id) || (!s.pinned && !s.leases && s.retention.use_count()<=1))++avail[slot_layers_[j]];}
        for(unsigned l=0;l<43;++l)if(need[l]>avail[l])throw std::runtime_error("need set exceeds hard layer capacity");
    }
    if (hard_ && ids.size() > available) throw std::runtime_error("need set exceeds unleased slot capacity; split the batch");
    if(hard_ && classed_){
        std::array<size_t,256> need{},avail{};
        for(auto e:ids)++need[expert_class_[e]];
        for(size_t j=0;j<slots_.size();++j){const auto& s=slots_[j];if(s.draining || s.lent)continue;if(s.id<0 || wanted.count(s.id) || (!s.pinned && !s.leases && s.retention.use_count()<=1))++avail[slot_class_[j]];}
        for(size_t c=0;c<need.size();++c)if(need[c]>avail[c])throw std::runtime_error("need set exceeds unleased slot capacity of its size class; split the batch");
    }
    for(auto e:ids)dirty_[layer_of(e)]=true;
    if(!prefetch)touch(input);
    // s0ma change 66: the per-layer counts are only read by a victim search, so they are counted when the first one is
    // needed (from the slots as they are then, which is what the running count would hold)
    std::array<size_t,43> layer_counts{};
    bool counted=false;
    std::vector<Allocation> result;
    for (auto e : ids) {
        int slot = residency(e);
        bool hit = slot >= 0;
        int64_t evicted=-1;
        if (!hit) {
            // s0ma change 66: the lowest allocatable empty slot of its class, searched from that class's hint
            auto& hint=empty_hint_[classed_?expert_class_[e]:0];
            for (size_t s = hard_ ? 0 : hint; s < slots_.size(); ++s) if (slots_[s].id < 0 && !slots_[s].draining && !slots_[s].lent && (!hard_ || slot_layers_[s]==layer_of(e)) && fits(s,e)) { slot = s; break; }
            if(!hard_)hint=slot>=0?size_t(slot):slots_.size();
            if (slot < 0 && !counted) {counted=true;for(const auto& s:slots_)if(s.id>=0 && !s.pinned)++layer_counts[layer_of(s.id)];}
            if (slot < 0) {
                if(fast_ && distinct_ && !hard_ && uniform_)slot=fast_victim(wanted,layer_counts,class_of(e));
                else slot=scan_victim(wanted,layer_counts,hard_?int(layer_of(e)):-1,class_of(e));
            }
            if (slot < 0) throw std::logic_error("capacity precheck disagreed");
            evicted=slots_[slot].id;
            if(evicted>=0){dirty_[layer_of(evicted)]=true;++epochs_[layer_of(evicted)];if(counted)--layer_counts[layer_of(evicted)];residency_[evicted]=-1;}
            dirty_[layer_of(e)]=true;++epochs_[layer_of(e)];
            if(counted)++layer_counts[layer_of(e)];residency_[e]=slot;slots_[slot].id=e;slots_[slot].retention=std::make_shared<const ExpertId>(e);
        }
        auto& s = slots_[slot]; dirty_[layer_of(e)]=true; ++s.leases; s.stamp = ++stamp_;
        result.push_back({e, size_t(slot), hit,evicted});
    }
    return result;
}
int SlotPool::scan_victim(const std::unordered_set<ExpertId>& wanted,const std::array<size_t,43>& layer_counts,int layer,int cls)const {
    int slot=-1;
    for (unsigned pass = 0; pass != 2 && slot < 0; ++pass) {
        for (size_t s = 0; s < slots_.size(); ++s) {
            const auto& c = slots_[s];
            if (c.id < 0 || c.lent) continue;
            if (cls >= 0 && classed_ && slot_class_[s] != unsigned(cls)) continue;
            if (c.pinned || c.leases || c.retention.use_count()>1 || wanted.count(c.id) || (layer>=0 && slot_layers_[s]!=unsigned(layer))) continue;
            if (!pass && recent_ && last_use_[c.id] && last_use_[c.id] + recent_ >= layer_clocks_[layer_of(c.id)] &&
                !dup_first(ExpertId(c.id))) continue;
            bool over=budgets_ && !layer_budgets_off(host_) && layer_counts[layer_of(c.id)]>layer_budgets_[layer_of(c.id)];
            bool prior_over=slot>=0 && budgets_ && !layer_budgets_off(host_) && layer_counts[layer_of(slots_[slot].id)]>layer_budgets_[layer_of(slots_[slot].id)];
            if (slot<0 || (over && !prior_over) || (over==prior_over &&
                less_slot(s,size_t(slot))))slot=s;
        }
    }
    return slot;
}
std::vector<SlotPool::Allocation> SlotPool::reserve(size_t target,const std::unordered_set<ExpertId>& wanted,int cls) {
    std::vector<Allocation> out;
    if(hard_)throw std::logic_error("reserve requires soft layer budgets");
    if(!classed_)cls=-1;
    size_t idle=0;
    for(size_t j=0;j<slots_.size();++j)if(slots_[j].id<0 && !slots_[j].lent && (cls<0 || slot_class_[j]==unsigned(cls)))++idle; // empty or draining
    if(idle>=target)return out;
    std::array<size_t,43> layer_counts{};
    for(const auto& s:slots_)if(s.id>=0 && !s.pinned)++layer_counts[layer_of(s.id)];
    while(idle<target) {
        int slot=fast_ && distinct_ && uniform_?fast_victim(wanted,layer_counts,cls):scan_victim(wanted,layer_counts,-1,cls);
        if(slot<0)break;
        auto e=ExpertId(slots_[slot].id);
        dirty_[layer_of(e)]=true;++epochs_[layer_of(e)];--layer_counts[layer_of(e)];residency_[e]=-1;
        slots_[slot].id=-1;slots_[slot].draining=true;slots_[slot].retention.reset();
        out.push_back({e,size_t(slot),false,int64_t(e)});
        ++idle;
    }
    return out;
}
void SlotPool::drained(size_t slot) {
    if(slot>=slots_.size() || !slots_[slot].draining || slots_[slot].id>=0)throw std::logic_error("drained requires a draining slot");
    slots_[slot].draining=false;
    auto& h=empty_hint_[hint_class(slot)];if(slot<h)h=slot;   // s0ma change 66
}
void SlotPool::exclusive(bool enabled) { exclusive_=enabled;dirty_.fill(true); }
void SlotPool::boost(ExpertId id,uint32_t count) {
    if(id>=expert_count)throw std::out_of_range("expert id");
    const auto l=layer_of(id);
    frequency_[id]=std::max(frequency_[id],count);last_use_[id]=layer_clocks_[l];dirty_[l]=true;
}
void SlotPool::set_lent(size_t slot,bool lent) {
    if(slot>=slots_.size())throw std::out_of_range("slot");
    auto& s=slots_[slot];
    if(lent && (s.id>=0 || s.leases || s.draining))throw std::logic_error("set_lent requires an empty, unleased slot (lend() moves experts)");
    s.lent=lent;dirty_.fill(true);
    if(!lent){auto& h=empty_hint_[hint_class(slot)];if(slot<h)h=slot;}   // s0ma change 66
}
std::vector<SlotPool::Move> SlotPool::lend(const std::vector<size_t>& targets,std::vector<ExpertId>& dropped) {
    if(hard_)throw std::logic_error("lending slots requires soft layer budgets");
    for(auto j:targets){
        if(j>=slots_.size())throw std::out_of_range("slot");
        if(busy(j))throw std::logic_error("lend requires unleased, unpinned, settled slots");
    }
    // All targets leave the victim search first, so an expert never moves into a slot that is also being lent.
    for(auto j:targets)slots_[j].lent=true;
    std::array<size_t,43> layer_counts{};
    for(const auto& s:slots_)if(s.id>=0 && !s.pinned && !s.lent)++layer_counts[layer_of(s.id)];
    std::vector<Move> moves;
    const std::unordered_set<ExpertId> none;
    for(auto j:targets){
        auto& from=slots_[j];
        if(from.id<0)continue;
        const auto e=ExpertId(from.id);
        int v=scan_victim(none,layer_counts,-1,class_of(e));
        dirty_[layer_of(e)]=true;++epochs_[layer_of(e)];
        if(v>=0 && std::make_tuple(score(ExpertId(slots_[v].id)),slots_[v].stamp)<std::make_tuple(score(e),from.stamp)){
            auto& to=slots_[v];
            const auto x=ExpertId(to.id);
            dirty_[layer_of(x)]=true;++epochs_[layer_of(x)];--layer_counts[layer_of(x)];residency_[x]=-1;
            to.id=e;to.stamp=from.stamp;to.retention=std::make_shared<const ExpertId>(e);
            residency_[e]=v;++layer_counts[layer_of(e)];
            moves.push_back({e,j,size_t(v),int64_t(x)});
        } else { residency_[e]=-1;dropped.push_back(e); }
        from.id=-1;from.retention.reset();
    }
    return moves;
}
std::vector<SlotPool::Allocation> SlotPool::borrow(const std::vector<ExpertId>& ids){
    for(auto id:ids)if(id>=expert_count)throw std::out_of_range("expert id");
    std::unordered_set<ExpertId> seen;std::vector<Allocation> result;
    for(auto id:ids)if(seen.insert(id).second){int slot=residency(id);if(slot>=0){result.push_back({id,size_t(slot),true,-1});}}
    for(auto a:result){++slots_[a.slot].leases;dirty_[layer_of(a.id)]=true;}
    return result;
}
void SlotPool::release(const std::vector<Allocation>& lease) {
    for (const auto& a : lease) {
        if (a.slot >= slots_.size() || slots_[a.slot].id != a.id || !slots_[a.slot].leases)
            throw std::logic_error("invalid or duplicate lease release");
    }
    for (const auto& a : lease) {--slots_[a.slot].leases;dirty_[layer_of(a.id)]=true;}
}
void SlotPool::pin(ExpertId id) { int s = residency(id); if (s < 0) throw std::logic_error("pin requires resident expert"); slots_[s].pinned = true; dirty_[layer_of(id)]=true; }
void SlotPool::unpin(ExpertId id) { int s = residency(id); if (s >= 0) {slots_[s].pinned = false;dirty_[layer_of(id)]=true;} }
int SlotPool::residency(ExpertId id) const {return id<expert_count?residency_[id]:-1;}
void SlotPool::fast_minima(bool enabled) { fast_=enabled;dirty_.fill(true); }
void SlotPool::decay_interval(unsigned interval) { decay_=interval;dirty_.fill(true); }
void SlotPool::peer(const SlotPool* pool,bool host) { peer_=pool;host_=host;dirty_.fill(true); }
void SlotPool::switch_target_layer(const Placement& p,unsigned l) {
    if(l>=40 || late_[l])return;
    late_[l]=true;dirty_[l]=true;
    if(!host_)for(auto id:p.vram_pins)if(layer_of(id)==l){unpin(id);++layer_budgets_[l];}
    budgets_=std::any_of(layer_budgets_.begin(),layer_budgets_.end(),[](size_t n){return n!=0;});
}
uint64_t SlotPool::score(ExpertId id)const {
    uint64_t f=frequency_[id];
    if(exclusive_ && host_ && peer_ && peer_->residency_[id]>=0)return 0;
    if(late_[layer_of(id)] && peer_) {
        if(host_){if(peer_->residency_[id]>=0)f/=2;}
        else if(peer_->residency_[id]<0)f*=2;
    }
    // s0ma change 66: in the exclusive RAM tier a copy of a VRAM resident (score 0) goes before any expert that lives
    // nowhere else, even one never used (count 0): before, those tied at 0 and the older stamp lost, so seeds no one
    // had used yet were evicted ahead of duplicates and left only on the drive.
    if(exclusive_ && host_ && peer_)return f+1;
    return f;
}
bool SlotPool::less_slot(size_t a,size_t b)const {
    return std::make_tuple(score(slots_[a].id),slots_[a].stamp,a)<
           std::make_tuple(score(slots_[b].id),slots_[b].stamp,b);
}
int SlotPool::fast_victim(const std::unordered_set<ExpertId>& wanted,const std::array<size_t,43>& counts,int cls) {
    for(unsigned l=0;l<43;++l) {
        auto retention=(*retention_epochs_)[l].load(std::memory_order_acquire);
        bool peer_change=(late_[l] || exclusive_) && peer_ && peer_epochs_[l]!=peer_->epochs_[l];
        if(!dirty_[l] && !peer_change && retention==seen_retention_epochs_[l])continue;
        best_any_[l]=best_old_[l]=-1;
        unsigned first=expert_id(l,0),end=first+(l<40?384:128);
        for(unsigned e=first;e<end;++e) {
            int j=residency_[e];if(j<0)continue;const auto& c=slots_[j];
            if(c.lent)continue;
            if(c.pinned || c.leases || c.retention.use_count()>1 || wanted.count(e))continue;
            if(best_any_[l]<0 || less_slot(j,best_any_[l]))best_any_[l]=j;
            if(recent_ && last_use_[e] && last_use_[e]+recent_>=layer_clocks_[l] && !dup_first(e))continue;
            if(best_old_[l]<0 || less_slot(j,best_old_[l]))best_old_[l]=j;
        }
        dirty_[l]=false;seen_retention_epochs_[l]=retention;
        if(peer_)peer_epochs_[l]=peer_->epochs_[l];
    }
    for(unsigned pass=0;pass<2;++pass) {
        int best=-1;bool best_over=false;
        for(unsigned l=0;l<43;++l) {
            if(cls>=0 && classed_ && layer_class_[l]!=unsigned(cls))continue;   // a layer's residents are all its class
            int j=pass?best_any_[l]:best_old_[l];if(j<0)continue;
            bool over=budgets_ && !layer_budgets_off(host_) && counts[l]>layer_budgets_[l];
            if(best<0 || (over && !best_over) || (over==best_over && less_slot(j,best))){best=j;best_over=over;}
        }
        if(best>=0)return best;
    }
    return -1;
}
DriftPolicy::DriftPolicy(const Placement& p,SlotPool& v,SlotPool& h):placement_(p),vram_(v),ram_(h) {
    if(p.hard_layer_budgets || !p.distinct_lfu || p.recent_window!=2 || p.decay_interval!=256)
        throw std::invalid_argument("drift-0-50 requires soft recent2 distinct decay256");
    for(auto e:p.vram_pins)pins_.at(e)=true;
    vram_.peer(&ram_,false);ram_.peer(&vram_,true);
}
void DriftPolicy::before(const std::vector<ExpertId>& ids) {
    if(ids.empty())throw std::invalid_argument("empty drift demand");
    unsigned l=expert_layer(ids.front());
    for(auto e:ids)if(e>=expert_count || expert_layer(e)!=l)throw std::invalid_argument("drift demand must represent one layer");
    if(l>=40)return;
    if(pending_ || l!=next_layer_)throw std::invalid_argument("drift requires complete width-one token-major traversal");
    if(l==0 && !active_ && window_.size()==128 && requests_ && 100*hits_<50*requests_) {
        for(unsigned layer=0;layer<40;++layer){vram_.switch_target_layer(placement_,layer);ram_.switch_target_layer(placement_,layer);}
        active_=true;
    }
    pending_=true;
}
void DriftPolicy::after(const std::vector<ExpertId>& ids) {
    unsigned l=expert_layer(ids.front());if(l>=40)return;
    if(!pending_ || l!=next_layer_)throw std::logic_error("unpaired drift completion");
    std::unordered_set<ExpertId> seen;
    for(auto e:ids)if(seen.insert(e).second){++token_requests_;if(pins_[e])++token_hits_;}
    pending_=false;
    if(++next_layer_==40) {
        next_layer_=0;++age_;
        window_.push_back({token_hits_,token_requests_});hits_+=token_hits_;requests_+=token_requests_;
        token_hits_=token_requests_=0;
        if(window_.size()>128){hits_-=window_.front().first;requests_-=window_.front().second;window_.pop_front();}
    }
}
HostBuffer::HostBuffer(size_t bytes, bool reg) : registered_(reg) {
    constexpr size_t huge = 2 * 1024 * 1024;
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - 2 * huge) throw std::invalid_argument("host buffer size");
    bytes_ = (bytes + huge - 1) / huge * huge;
#ifdef _WIN32
    void* raw = VirtualAlloc(nullptr, bytes_ + huge, MEM_RESERVE, PAGE_READWRITE);
    if (!raw) throw std::runtime_error("VirtualAlloc reserve failed (" + std::to_string(GetLastError()) + ")");
    auto base = reinterpret_cast<uintptr_t>(raw);
    auto aligned = (base + huge - 1) / huge * huge;
    data_ = reinterpret_cast<void*>(aligned);
    if (reg) {
        if (!VirtualAlloc(data_, bytes_, MEM_COMMIT, PAGE_READWRITE)) {
            DWORD err = GetLastError();
            VirtualFree(raw, 0, MEM_RELEASE);
            data_ = nullptr;
            throw std::runtime_error("VirtualAlloc commit failed (" + std::to_string(err) + ")");
        }
        std::memset(data_, 0, bytes_);
    }
    device_ = data_;
    if (reg) {
#ifdef DS41_CUDA
        auto rc = cudaHostRegister(data_, bytes_, cudaHostRegisterMapped);
        if (rc == cudaSuccess) rc = cudaHostGetDevicePointer(&device_, data_, 0);
        if (rc != cudaSuccess) {
            cudaHostUnregister(data_);
            (void)cudaGetLastError();
            VirtualFree(raw, 0, MEM_RELEASE);
            data_ = nullptr;
            throw std::runtime_error(cudaGetErrorString(rc));
        }
#else
        VirtualFree(raw, 0, MEM_RELEASE);
        data_ = nullptr;
        throw std::runtime_error("CUDA registration requested from CPU-only build");
#endif
    }
#else
    void* raw = mmap(nullptr, bytes_ + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) throw std::runtime_error(std::strerror(errno));
    auto base = reinterpret_cast<uintptr_t>(raw);
    auto aligned = (base + huge - 1) / huge * huge;
    if (aligned > base) munmap(raw, aligned - base);
    size_t tail = base + bytes_ + huge - aligned - bytes_;
    if (tail) munmap(reinterpret_cast<void*>(aligned + bytes_), tail);
    data_ = reinterpret_cast<void*>(aligned);
    if (reg) {
        madvise(data_, bytes_, MADV_HUGEPAGE);
        // Fault before registration, while THP can still coalesce. Report actual
        // AnonHugePages externally; MADV_HUGEPAGE is a request, not a guarantee.
        std::memset(data_, 0, bytes_);
    }
    device_ = data_;
    if (reg) {
#ifdef DS41_CUDA
        auto rc = cudaHostRegister(data_, bytes_, cudaHostRegisterMapped);
        if (rc == cudaSuccess) rc = cudaHostGetDevicePointer(&device_, data_, 0);
        if (rc != cudaSuccess) { cudaHostUnregister(data_); munmap(data_, bytes_); data_ = nullptr; throw std::runtime_error(cudaGetErrorString(rc)); }
#else
        munmap(data_, bytes_); data_ = nullptr;
        throw std::runtime_error("CUDA registration requested from CPU-only build");
#endif
    }
#endif
}
void HostBuffer::register_range(size_t offset, size_t len) const {
    if (registered_) return;
    if (!data_ || !len || (offset & 4095ULL) || (len & 4095ULL) || offset > bytes_ || len > bytes_ - offset)
        throw std::invalid_argument("host buffer register_range bounds/alignment");
    char* p = static_cast<char*>(data_) + offset;
#ifdef _WIN32
    if (!VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE))
        throw std::runtime_error("VirtualAlloc commit range failed (" + std::to_string(GetLastError()) + ")");
    std::memset(p, 0, len);
#ifdef DS41_CUDA
    auto rc = cudaHostRegister(p, len, cudaHostRegisterMapped);
    if (rc != cudaSuccess) {
        (void)cudaGetLastError();
        VirtualFree(p, len, MEM_DECOMMIT);
        throw std::runtime_error(cudaGetErrorString(rc));
    }
#endif
#else
    madvise(p, len, MADV_HUGEPAGE);
    std::memset(p, 0, len);
#ifdef DS41_CUDA
    auto rc = cudaHostRegister(p, len, cudaHostRegisterMapped);
    if (rc != cudaSuccess) {
        (void)cudaGetLastError();
        madvise(p, len, MADV_DONTNEED);
        throw std::runtime_error(cudaGetErrorString(rc));
    }
#endif
#endif
}
void HostBuffer::unregister_range(size_t offset, size_t len) const noexcept {
    if (registered_ || !data_ || !len || offset > bytes_ || len > bytes_ - offset) return;
    char* p = static_cast<char*>(data_) + offset;
#ifdef DS41_CUDA
    if (cudaHostUnregister(p) != cudaSuccess) (void)cudaGetLastError();
#endif
#ifdef _WIN32
    VirtualFree(p, len, MEM_DECOMMIT);
#else
    madvise(p, len, MADV_DONTNEED);
#endif
}
HostBuffer::~HostBuffer() {
#ifdef DS41_CUDA
    if (registered_ && data_) cudaHostUnregister(data_);
#endif
#ifdef _WIN32
    if (data_) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(data_, &mbi, sizeof(mbi)) && mbi.AllocationBase)
            VirtualFree(mbi.AllocationBase, 0, MEM_RELEASE);
    }
#else
    if (data_) munmap(data_, bytes_);
#endif
}
} // namespace ds41
