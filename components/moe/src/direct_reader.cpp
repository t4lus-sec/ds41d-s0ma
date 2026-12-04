#include "ds41/store.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <stdexcept>
#include <unordered_map>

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

namespace ds41 {
namespace {
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) return std::wstring(s.begin(), s.end());
    std::wstring out(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n);
    return out;
}
[[noreturn]] void fail_win(const char* what, DWORD err) {
    throw std::runtime_error(std::string(what) + ": Win32 error " + std::to_string(err));
}
} // namespace

struct DirectReader::Impl {
    HANDLE iocp = nullptr;
    unsigned depth = 0;
    std::unordered_map<std::string, HANDLE> files;
    ~Impl() {
        for (const auto& [_, h] : files) {
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        if (iocp) CloseHandle(iocp);
    }
};

DirectReader::DirectReader(unsigned depth) : impl_(new Impl) {
    if (!depth || depth > 4096) throw std::invalid_argument("io queue depth");
    impl_->depth = depth;
    impl_->iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (!impl_->iocp) fail_win("CreateIoCompletionPort", GetLastError());
}
DirectReader::~DirectReader() = default;
void DirectReader::read(const std::vector<const Record*>& records, const std::vector<void*>& destinations) {
    if (records.size() != destinations.size()) throw std::invalid_argument("read destinations");
    stream(records, destinations, {});
}
void DirectReader::stream(const std::vector<const Record*>& records, const std::vector<void*>& buffers,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t)>& recycle, size_t chunk_bytes) {
    stream_mixed(records, buffers, {}, ready, recycle, chunk_bytes);
}
void DirectReader::stream_mixed(const std::vector<const Record*>& records, const std::vector<void*>& buffers,
                          const std::vector<void*>& fixed,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t)>& recycle, size_t chunk_bytes) {
    stream_mixed_chunked(records, buffers, fixed, ready, {}, recycle, chunk_bytes);
}
void DirectReader::stream_mixed_chunked(const std::vector<const Record*>& records, const std::vector<void*>& buffers,
                          const std::vector<void*>& fixed,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t,size_t,uint64_t,uint32_t)>& chunk,
                          const std::function<void(size_t)>& recycle, size_t chunk_bytes) {
    if (records.empty()) return;
    if ((!fixed.empty() && fixed.size() != records.size()) ||
        (buffers.empty() && (fixed.empty() || std::any_of(fixed.begin(), fixed.end(), [](void* p) { return !p; }))) ||
        (chunk_bytes && (chunk_bytes % 4096 || chunk_bytes > INT32_MAX)))
        throw std::invalid_argument("direct read ring/chunk size");
    for (auto ptr : buffers) if (reinterpret_cast<uintptr_t>(ptr) % 4096) throw std::invalid_argument("unaligned ring buffer");
    for (auto ptr : fixed) if (reinterpret_cast<uintptr_t>(ptr) % 4096) throw std::invalid_argument("unaligned fixed buffer");
    auto base = [&](size_t r, size_t b) { return b < buffers.size() ? buffers[b] : fixed[r]; };
    struct Request { HANDLE h; uint64_t offset, dst_offset; uint32_t bytes, required; size_t record; };
    std::vector<Request> work;
    std::vector<std::vector<size_t>> requests(records.size());
    auto& i = *impl_;
    for (size_t r = 0; r < records.size(); ++r) {
        if (!records[r] || records[r]->extents.empty()) throw std::invalid_argument("record without extents");
        for (const auto& e : records[r]->extents) {
            if (e.file_offset % 4096 || e.bytes % 4096 || e.dst_offset % 4096 ||
                e.dst_offset > records[r]->bytes || e.bytes > records[r]->bytes - e.dst_offset ||
                !e.bytes || e.bytes > INT32_MAX || e.required_bytes > e.bytes)
                throw std::invalid_argument("unaligned/oversized O_DIRECT extent");
            auto found = i.files.find(e.path);
            if (found == i.files.end()) {
                std::wstring wpath = utf8_to_wide(e.path);
                HANDLE h = CreateFileW(
                    wpath.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
                if (h == INVALID_HANDLE_VALUE) fail_win("CreateFileW NO_BUFFERING", GetLastError());
                LARGE_INTEGER sz{};
                if (!GetFileSizeEx(h, &sz)) { DWORD err = GetLastError(); CloseHandle(h); fail_win("GetFileSizeEx expert shard", err); }
                if (e.expected_file_bytes && uint64_t(sz.QuadPart) != e.expected_file_bytes) {
                    CloseHandle(h);
                    throw std::runtime_error("expert shard still downloading or wrong size: " + e.path);
                }
                if (!CreateIoCompletionPort(h, i.iocp, 0, 0)) {
                    DWORD err = GetLastError();
                    CloseHandle(h);
                    fail_win("CreateIoCompletionPort attach", err);
                }
                SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
                found = i.files.emplace(e.path, h).first;
            }
            uint64_t required = e.required_bytes ? e.required_bytes : e.bytes;
            for (uint64_t off = 0; off < e.bytes;) {
                uint64_t bytes = std::min(e.bytes - off, chunk_bytes ? uint64_t(chunk_bytes) : e.bytes);
                uint64_t need = required > off ? std::min(bytes, required - off) : 0;
                requests[r].push_back(work.size());
                work.push_back({found->second, e.file_offset + off, e.dst_offset + off, uint32_t(bytes), uint32_t(need), r});
                off += bytes;
            }
        }
    }
    struct Op { OVERLAPPED ov{}; size_t index = 0; unsigned slot = 0; };
    static_assert(offsetof(Op, ov) == 0, "OVERLAPPED must be first member");
    std::vector<Op> ops(i.depth);
    std::deque<unsigned> free_ops;
    for (unsigned s = 0; s < i.depth; ++s) free_ops.push_back(s);
    std::vector<OVERLAPPED_ENTRY> entries(std::min<unsigned>(i.depth, 64));

    std::vector<size_t> remaining(records.size()), buffer_of(records.size());
    std::deque<size_t> queued, free_bufs;
    for (size_t b = 0; b < buffers.size(); ++b) free_bufs.push_back(b);
    size_t next = 0, submitted = 0, completed = 0;
    DWORD error = 0;
    std::exception_ptr callback_error;
    while (true) {
        while (!error && !callback_error && next < records.size() && ((!fixed.empty() && fixed[next]) || !free_bufs.empty())) {
            bool retained = !fixed.empty() && fixed[next];
            size_t b = retained ? buffers.size() + next : free_bufs.front();
            if (!retained) free_bufs.pop_front();
            try { if (!retained && recycle) recycle(b); } catch (...) { callback_error = std::current_exception(); break; }
            buffer_of[next] = b;
            remaining[next] = requests[next].size();
            for (auto w : requests[next]) queued.push_back(w);
            ++next;
        }
        std::vector<size_t> done, landed;
        while (!error && !callback_error && !queued.empty() && !free_ops.empty()) {
            auto index = queued.front(); queued.pop_front();
            unsigned slot = free_ops.front(); free_ops.pop_front();
            const auto& w = work[index];
            auto& op = ops[slot];
            std::memset(&op.ov, 0, sizeof(op.ov));
            op.ov.Offset = static_cast<DWORD>(w.offset & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(w.offset >> 32);
            op.index = index;
            op.slot = slot;
            void* dst = static_cast<char*>(base(w.record, buffer_of[w.record])) + w.dst_offset;
            BOOL r = ReadFile(w.h, dst, w.bytes, nullptr, &op.ov);
            if (!r) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ++submitted;
                } else if (err == ERROR_HANDLE_EOF && w.required == 0) {
                    free_ops.push_back(slot);
                    ++submitted;
                    ++completed;
                    if (chunk) landed.push_back(index);
                    if (!--remaining[w.record]) done.push_back(w.record);
                } else {
                    free_ops.push_back(slot);
                    error = err;
                    break;
                }
            } else {
                // Without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, a completion packet is queued to IOCP.
                ++submitted;
            }
        }
        for (auto index : landed) {
            const auto& w = work[index];
            if (!error && !callback_error) try { chunk(w.record, buffer_of[w.record], w.dst_offset, w.bytes); } catch (...) { callback_error = std::current_exception(); }
        }
        for (auto r : done) {
            size_t b = buffer_of[r];
            if (!error && !callback_error) try { if (ready) ready(r, b); } catch (...) { callback_error = std::current_exception(); }
            if (b < buffers.size()) free_bufs.push_back(b);
        }
        if (completed == submitted) {
            if (!error && !callback_error && (next < records.size() || !queued.empty())) continue;
            break;
        }
        ULONG removed = 0;
        if (!GetQueuedCompletionStatusEx(i.iocp, entries.data(), ULONG(entries.size()), &removed, INFINITE, FALSE)) {
            fail_win("GetQueuedCompletionStatusEx", GetLastError());
        }
        done.clear();
        landed.clear();
        for (ULONG k = 0; k < removed; ++k) {
            auto* op = reinterpret_cast<Op*>(entries[k].lpOverlapped);
            const size_t index = op->index;
            const unsigned slot = op->slot;
            const auto& w = work.at(index);
            DWORD transferred = 0;
            BOOL ro = GetOverlappedResult(w.h, &op->ov, &transferred, FALSE);
            free_ops.push_back(slot);
            if (ro) {
                if (transferred < w.required || transferred > w.bytes) {
                    if (!error) error = ERROR_READ_FAULT;
                } else if (chunk) {
                    landed.push_back(index);
                }
            } else {
                DWORD err = GetLastError();
                if (err == ERROR_HANDLE_EOF && w.required == 0) {
                    if (chunk) landed.push_back(index);
                } else if (!error) {
                    error = err;
                }
            }
            if (!--remaining[w.record]) done.push_back(w.record);
            ++completed;
        }
        for (auto index : landed) {
            const auto& w = work[index];
            if (!error && !callback_error) try { chunk(w.record, buffer_of[w.record], w.dst_offset, w.bytes); } catch (...) { callback_error = std::current_exception(); }
        }
        for (auto r : done) {
            size_t b = buffer_of[r];
            if (!error && !callback_error) try { if (ready) ready(r, b); } catch (...) { callback_error = std::current_exception(); }
            if (b < buffers.size()) free_bufs.push_back(b);
        }
    }
    if (error) fail_win("IOCP direct read (no buffered fallback)", error);
    if (callback_error) std::rethrow_exception(callback_error);
    if (completed != work.size()) throw std::runtime_error("incomplete direct read");
}
} // namespace ds41

#else
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ds41 {
static void fail(const char* what) { throw std::runtime_error(std::string(what) + ": " + std::strerror(errno)); }
struct DirectReader::Impl {
    int fd = -1;
    io_uring_params p{};
    void *sq = MAP_FAILED, *cq = MAP_FAILED;
    io_uring_sqe* sqes = reinterpret_cast<io_uring_sqe*>(MAP_FAILED);
    size_t sq_bytes = 0, cq_bytes = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    std::unordered_map<std::string, int> files;
    ~Impl() {
        for (const auto& [_, f] : files) close(f);
        if (sqes != MAP_FAILED) munmap(sqes, p.sq_entries * sizeof(io_uring_sqe));
        if (cq != MAP_FAILED && cq != sq) munmap(cq, cq_bytes);
        if (sq != MAP_FAILED) munmap(sq, sq_bytes);
        if (fd >= 0) close(fd);
    }
};
DirectReader::DirectReader(unsigned depth) : impl_(new Impl) {
    if (!depth || depth > 4096) throw std::invalid_argument("io queue depth");
    auto& i = *impl_;
    i.fd = syscall(__NR_io_uring_setup, depth, &i.p);
    if (i.fd < 0) fail("io_uring_setup");
    i.sq_bytes = i.p.sq_off.array + i.p.sq_entries * sizeof(unsigned);
    i.cq_bytes = i.p.cq_off.cqes + i.p.cq_entries * sizeof(io_uring_cqe);
    bool single = i.p.features & IORING_FEAT_SINGLE_MMAP;
    if (single) i.sq_bytes = std::max(i.sq_bytes, i.cq_bytes);
    i.sq = mmap(nullptr, i.sq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, i.fd, IORING_OFF_SQ_RING);
    if (i.sq == MAP_FAILED) fail("mmap sq");
    i.cq = single ? i.sq : mmap(nullptr, i.cq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, i.fd, IORING_OFF_CQ_RING);
    if (i.cq == MAP_FAILED) fail("mmap cq");
    i.sqes = static_cast<io_uring_sqe*>(mmap(nullptr, i.p.sq_entries*sizeof(io_uring_sqe), PROT_READ | PROT_WRITE, MAP_SHARED, i.fd, IORING_OFF_SQES));
    if (i.sqes == MAP_FAILED) fail("mmap sqes");
    auto sq = static_cast<char*>(i.sq); auto cq = static_cast<char*>(i.cq);
    i.sq_head = reinterpret_cast<unsigned*>(sq + i.p.sq_off.head); i.sq_tail = reinterpret_cast<unsigned*>(sq + i.p.sq_off.tail);
    i.sq_mask = reinterpret_cast<unsigned*>(sq + i.p.sq_off.ring_mask); i.array = reinterpret_cast<unsigned*>(sq + i.p.sq_off.array);
    i.cq_head = reinterpret_cast<unsigned*>(cq + i.p.cq_off.head); i.cq_tail = reinterpret_cast<unsigned*>(cq + i.p.cq_off.tail);
    i.cq_mask = reinterpret_cast<unsigned*>(cq + i.p.cq_off.ring_mask); i.cqes = reinterpret_cast<io_uring_cqe*>(cq + i.p.cq_off.cqes);
}
DirectReader::~DirectReader() = default;
void DirectReader::read(const std::vector<const Record*>& records, const std::vector<void*>& destinations) {
    if(records.size()!=destinations.size())throw std::invalid_argument("read destinations");
    stream(records,destinations,{});
}
void DirectReader::stream(const std::vector<const Record*>& records,const std::vector<void*>& buffers,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t)>& recycle,size_t chunk_bytes) {
    stream_mixed(records,buffers,{},ready,recycle,chunk_bytes);
}
void DirectReader::stream_mixed(const std::vector<const Record*>& records,const std::vector<void*>& buffers,
                          const std::vector<void*>& fixed,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t)>& recycle,size_t chunk_bytes) {
    stream_mixed_chunked(records,buffers,fixed,ready,{},recycle,chunk_bytes);
}
void DirectReader::stream_mixed_chunked(const std::vector<const Record*>& records,const std::vector<void*>& buffers,
                          const std::vector<void*>& fixed,
                          const std::function<void(size_t,size_t)>& ready,
                          const std::function<void(size_t,size_t,uint64_t,uint32_t)>& chunk,
                          const std::function<void(size_t)>& recycle,size_t chunk_bytes) {
    if(records.empty())return;
    if((!fixed.empty() && fixed.size()!=records.size()) || (buffers.empty() && (fixed.empty() || std::any_of(fixed.begin(),fixed.end(),[](void* p){return !p;}))) || (chunk_bytes && (chunk_bytes%4096 || chunk_bytes>INT32_MAX)))
        throw std::invalid_argument("direct read ring/chunk size");
    for(auto ptr:buffers)if(reinterpret_cast<uintptr_t>(ptr)%4096)throw std::invalid_argument("unaligned ring buffer");
    for(auto ptr:fixed)if(reinterpret_cast<uintptr_t>(ptr)%4096)throw std::invalid_argument("unaligned fixed buffer");
    auto base=[&](size_t r,size_t b){return b<buffers.size()?buffers[b]:fixed[r];};
    struct Request { int fd; uint64_t offset,dst_offset; uint32_t bytes,required; size_t record; };
    std::vector<Request> work;
    std::vector<std::vector<size_t>> requests(records.size());
    auto& i=*impl_;
    // Validate the complete plan before issuing writes into caller-owned memory.
    for(size_t r=0;r<records.size();++r) {
        if(!records[r] || records[r]->extents.empty())throw std::invalid_argument("record without extents");
        for(const auto& e:records[r]->extents) {
            if(e.file_offset%4096 || e.bytes%4096 || e.dst_offset%4096 ||
               e.dst_offset>records[r]->bytes || e.bytes>records[r]->bytes-e.dst_offset ||
               !e.bytes || e.bytes>INT32_MAX || e.required_bytes>e.bytes)
                throw std::invalid_argument("unaligned/oversized O_DIRECT extent");
            auto found=i.files.find(e.path);
            if(found==i.files.end()) {
                int fd=open(e.path.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
                if(fd<0)fail("open O_DIRECT");
                struct stat st{};
                if(fstat(fd,&st)<0){close(fd);fail("fstat expert shard");}
                if(e.expected_file_bytes && uint64_t(st.st_size)!=e.expected_file_bytes){close(fd);throw std::runtime_error("expert shard still downloading or wrong size: "+e.path);}
                found=i.files.emplace(e.path,fd).first;
            }
            uint64_t required=e.required_bytes?e.required_bytes:e.bytes;
            for(uint64_t off=0;off<e.bytes;) {
                uint64_t bytes=std::min(e.bytes-off,chunk_bytes?uint64_t(chunk_bytes):e.bytes);
                uint64_t need=required>off?std::min(bytes,required-off):0;
                requests[r].push_back(work.size());
                work.push_back({found->second,e.file_offset+off,e.dst_offset+off,uint32_t(bytes),uint32_t(need),r});
                off+=bytes;
            }
        }
    }
    std::vector<size_t> remaining(records.size()),buffer_of(records.size());
    std::deque<size_t> queued,free;
    for(size_t b=0;b<buffers.size();++b)free.push_back(b);
    size_t next=0,submitted=0,completed=0;
    int error=0;std::exception_ptr callback_error;
    while(true) {
        while(!error && !callback_error && next<records.size() && ((!fixed.empty() && fixed[next]) || !free.empty())) {
            bool retained=!fixed.empty() && fixed[next];
            size_t b=retained?buffers.size()+next:free.front();if(!retained)free.pop_front();
            try {if(!retained && recycle)recycle(b);}catch(...){callback_error=std::current_exception();break;}
            buffer_of[next]=b;remaining[next]=requests[next].size();
            for(auto w:requests[next])queued.push_back(w);
            ++next;
        }
        unsigned head=__atomic_load_n(i.sq_head,__ATOMIC_ACQUIRE),tail=*i.sq_tail,count=0;
        while(!error && !callback_error && !queued.empty() && tail-head<i.p.sq_entries && submitted-completed<i.p.cq_entries) {
            auto index=queued.front();queued.pop_front();const auto& w=work[index];
            unsigned slot=tail&*i.sq_mask;auto& e=i.sqes[slot];std::memset(&e,0,sizeof(e));
            e.opcode=IORING_OP_READ;e.fd=w.fd;e.off=w.offset;
            e.addr=reinterpret_cast<uint64_t>(static_cast<char*>(base(w.record,buffer_of[w.record]))+w.dst_offset);
            e.len=w.bytes;e.user_data=index;i.array[slot]=slot;++tail;++submitted;++count;
        }
        __atomic_store_n(i.sq_tail,tail,__ATOMIC_RELEASE);
        for(unsigned pending=count;pending;) {
            int rc=syscall(__NR_io_uring_enter,i.fd,pending,0,0,nullptr,0);
            if(rc<0 && errno==EINTR)continue;
            if(rc<=0)fail("io_uring_submit");
            pending-=rc;
        }
        if(completed==submitted)break;
        unsigned ch=*i.cq_head,ct=__atomic_load_n(i.cq_tail,__ATOMIC_ACQUIRE);
        if(ch==ct) {
            int rc=syscall(__NR_io_uring_enter,i.fd,0,1,IORING_ENTER_GETEVENTS,nullptr,0);
            if(rc<0 && errno!=EINTR)fail("io_uring_wait");
            continue;
        }
        std::vector<size_t> done,landed;
        while(ch!=ct) {
            const auto& c=i.cqes[ch&*i.cq_mask];const auto& w=work.at(c.user_data);
            if(c.res<0 || uint32_t(c.res)<w.required || uint32_t(c.res)>w.bytes)error=c.res<0?-c.res:EIO;
            else if(chunk)landed.push_back(c.user_data);
            if(!--remaining[w.record])done.push_back(w.record);
            ++ch;++completed;
        }
        __atomic_store_n(i.cq_head,ch,__ATOMIC_RELEASE);
        for(auto index:landed) {
            const auto& w=work[index];
            if(!error && !callback_error)try {chunk(w.record,buffer_of[w.record],w.dst_offset,w.bytes);}catch(...){callback_error=std::current_exception();}
        }
        // Publish CQ consumption before user code. A throwing callback must not
        // leave stale completions in the ring on the next call.
        for(auto r:done) {
            size_t b=buffer_of[r];
            if(!error && !callback_error)try {if(ready)ready(r,b);}catch(...){callback_error=std::current_exception();}
            if(b<buffers.size())free.push_back(b);
        }
    }
    if(error){errno=error;fail("io_uring read (no buffered fallback)");}
    if(callback_error)std::rethrow_exception(callback_error);
    if(completed!=work.size())throw std::runtime_error("incomplete direct read");
}
} // namespace ds41
#endif
