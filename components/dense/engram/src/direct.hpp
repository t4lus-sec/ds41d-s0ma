#pragma once
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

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
#include <deque>
#include <unordered_map>

namespace engram {
using FileHandle = HANDLE;
inline FileHandle invalid_handle() { return INVALID_HANDLE_VALUE; }
inline void close_handle(FileHandle h) { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline void winfail(const char* w, DWORD err) {
 throw std::runtime_error(std::string(w) + ": Win32 error " + std::to_string(err));
}
inline std::wstring utf8_to_wide(const std::string& s) {
 if (s.empty()) return {};
 int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
 if (n <= 0) return std::wstring(s.begin(), s.end());
 std::wstring out(size_t(n), L'\0');
 MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n);
 return out;
}
struct Page { FileHandle fd; uint64_t offset; uint32_t required; };
struct Run { FileHandle fd; uint64_t offset; uint32_t required; uint32_t slot; uint32_t len; };
inline std::vector<Run> runs_of(const std::vector<Page>& pages, unsigned max_pages) {
 std::vector<Run> out; out.reserve(pages.size());
 for (size_t i = 0; i < pages.size(); ++i) {
  const auto& p = pages[i];
  if (!out.empty()) {
   auto& r = out.back();
   if (r.fd == p.fd && r.offset + r.len == p.offset && r.slot + r.len / 4096 == i && r.len / 4096 < max_pages && r.required == r.len) {
    r.len += 4096; r.required += p.required; continue;
   }
  }
  out.push_back({p.fd, p.offset, p.required, uint32_t(i), 4096});
 }
 return out;
}
class Ring {
 HANDLE iocp_ = nullptr;
 unsigned depth_ = 0;
 std::unordered_map<HANDLE, HANDLE> local_;
 HANDLE local_handle(HANDLE src) {
  auto it = local_.find(src);
  if (it != local_.end()) return it->second;
  HANDLE h = ReOpenFile(
      src, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS);
  if (h == INVALID_HANDLE_VALUE) winfail("ReOpenFile Engram NO_BUFFERING", GetLastError());
  if (!CreateIoCompletionPort(h, iocp_, 0, 0)) {
   DWORD err = GetLastError();
   CloseHandle(h);
   winfail("CreateIoCompletionPort Engram attach", err);
  }
  SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
  local_.emplace(src, h);
  return h;
 }
 void cleanup() {
  for (auto& [_, h] : local_) { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
  local_.clear();
  if (iocp_) { CloseHandle(iocp_); iocp_ = nullptr; }
 }
public:
 explicit Ring(unsigned depth) : depth_(depth ? depth : 1) {
  iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
  if (!iocp_) winfail("CreateIoCompletionPort Engram", GetLastError());
 }
 ~Ring() { cleanup(); }
 Ring(const Ring&) = delete;
 void read(const std::vector<Page>& pages, void* data, unsigned qd) {
  std::vector<Run> work; work.reserve(pages.size());
  for (size_t i = 0; i < pages.size(); ++i) work.push_back({pages[i].fd, pages[i].offset, pages[i].required, uint32_t(i), 4096});
  read(work, data, qd);
 }
 void read(const std::vector<Run>& work, void* data, unsigned qd) {
  if (work.empty()) return;
  const unsigned cap = std::max(1u, qd ? qd : depth_);
  struct Op { OVERLAPPED ov{}; size_t idx = 0; unsigned slot = 0; HANDLE h = nullptr; };
  static_assert(offsetof(Op, ov) == 0, "OVERLAPPED must be first member");
  std::vector<Op> ops(cap);
  std::deque<unsigned> free_ops;
  for (unsigned s = 0; s < cap; ++s) free_ops.push_back(s);
  std::vector<OVERLAPPED_ENTRY> entries(std::min(cap, 64u));
  size_t next = 0, submitted = 0, done = 0;
  DWORD error = 0;
  while (done < work.size()) {
   while (!error && next < work.size() && !free_ops.empty()) {
    unsigned slot = free_ops.front(); free_ops.pop_front();
    const auto& w = work[next];
    HANDLE lh = local_handle(w.fd);
    auto& op = ops[slot];
    std::memset(&op.ov, 0, sizeof(op.ov));
    op.ov.Offset = static_cast<DWORD>(w.offset & 0xFFFFFFFFULL);
    op.ov.OffsetHigh = static_cast<DWORD>(w.offset >> 32);
    op.idx = next;
    op.slot = slot;
    op.h = lh;
    void* dst = static_cast<char*>(data) + size_t(w.slot) * 4096;
    BOOL r = ReadFile(lh, dst, w.len, nullptr, &op.ov);
    if (!r) {
     DWORD err = GetLastError();
     if (err == ERROR_IO_PENDING) {
      ++submitted;
     } else if (err == ERROR_HANDLE_EOF && w.required == 0) {
      free_ops.push_back(slot);
      ++submitted;
      ++done;
     } else {
      free_ops.push_back(slot);
      error = err;
      break;
     }
    } else {
     ++submitted;
    }
    ++next;
   }
   if (done == submitted) break;
   ULONG removed = 0;
   if (!GetQueuedCompletionStatusEx(iocp_, entries.data(), ULONG(entries.size()), &removed, INFINITE, FALSE)) {
    winfail("GetQueuedCompletionStatusEx Engram", GetLastError());
   }
   for (ULONG k = 0; k < removed; ++k) {
    auto* op = reinterpret_cast<Op*>(entries[k].lpOverlapped);
    const size_t idx = op->idx;
    const unsigned slot = op->slot;
    HANDLE lh = op->h;
    if (idx >= work.size()) throw std::runtime_error("bad IOCP op index");
    DWORD transferred = 0;
    BOOL ro = GetOverlappedResult(lh, &op->ov, &transferred, FALSE);
    free_ops.push_back(slot);
    if (ro) {
     if (transferred < work[idx].required || transferred > work[idx].len) {
      if (!error) error = ERROR_READ_FAULT;
     }
    } else {
     DWORD err = GetLastError();
     if (!(err == ERROR_HANDLE_EOF && work[idx].required == 0) && !error) error = err;
    }
    ++done;
   }
  }
  if (error) winfail("NO_BUFFERING read (no fallback)", error);
  if (done != work.size()) throw std::runtime_error("incomplete direct batch");
 }
};
} // namespace engram

#else
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace engram {
using FileHandle = int;
inline FileHandle invalid_handle() { return -1; }
inline void close_handle(FileHandle fd) { if (fd >= 0) close(fd); }
inline void sysfail(const char* w){throw std::runtime_error(std::string(w)+": "+strerror(errno));}
struct Page { int fd; uint64_t offset; uint32_t required; };
// s0ma change 118: one read of `len` bytes (whole 4 KiB pages) at `offset` into stage page `slot` onwards; `required`
// bytes of it must arrive (less than len only at a file's end)
struct Run { int fd; uint64_t offset; uint32_t required; uint32_t slot; uint32_t len; };
// Pages in stage order (page i lands at stage page i) merged into runs: consecutive pages of one file that are also
// consecutive in the stage become one read of up to max_pages pages. The same bytes land in the same places.
inline std::vector<Run> runs_of(const std::vector<Page>& pages,unsigned max_pages){
 std::vector<Run> out;out.reserve(pages.size());
 for(size_t i=0;i<pages.size();++i){
  const auto& p=pages[i];
  if(!out.empty()){auto& r=out.back();
   if(r.fd==p.fd&&r.offset+r.len==p.offset&&r.slot+r.len/4096==i&&r.len/4096<max_pages&&r.required==r.len){
    r.len+=4096;r.required+=p.required;continue;}}
  out.push_back({p.fd,p.offset,p.required,uint32_t(i),4096});
 }
 return out;
}
class Ring {
 int fd=-1;io_uring_params p{};void *sq=MAP_FAILED,*cq=MAP_FAILED;io_uring_sqe* es=(io_uring_sqe*)MAP_FAILED;
 size_t sb=0,cb=0;unsigned *sh=nullptr,*st=nullptr,*sm=nullptr,*arr=nullptr,*ch=nullptr,*ct=nullptr,*cm=nullptr;io_uring_cqe* ce=nullptr;
 void cleanup(){if(es!=MAP_FAILED)munmap(es,p.sq_entries*sizeof(*es));if(cq!=MAP_FAILED&&cq!=sq)munmap(cq,cb);if(sq!=MAP_FAILED)munmap(sq,sb);if(fd>=0)close(fd);}
 public:
 explicit Ring(unsigned depth){try{
  fd=syscall(__NR_io_uring_setup,depth,&p);if(fd<0)sysfail("io_uring_setup");sb=p.sq_off.array+p.sq_entries*4;cb=p.cq_off.cqes+p.cq_entries*sizeof(*ce);
  if(p.features&IORING_FEAT_SINGLE_MMAP)sb=std::max(sb,cb);
  sq=mmap(nullptr,sb,PROT_READ|PROT_WRITE,MAP_SHARED,fd,IORING_OFF_SQ_RING);if(sq==MAP_FAILED)sysfail("sq mmap");
  cq=(p.features&IORING_FEAT_SINGLE_MMAP)?sq:mmap(nullptr,cb,PROT_READ|PROT_WRITE,MAP_SHARED,fd,IORING_OFF_CQ_RING);if(cq==MAP_FAILED)sysfail("cq mmap");
  es=(io_uring_sqe*)mmap(nullptr,p.sq_entries*sizeof(*es),PROT_READ|PROT_WRITE,MAP_SHARED,fd,IORING_OFF_SQES);if(es==MAP_FAILED)sysfail("sqe mmap");
  auto a=(char*)sq,b=(char*)cq;sh=(unsigned*)(a+p.sq_off.head);st=(unsigned*)(a+p.sq_off.tail);sm=(unsigned*)(a+p.sq_off.ring_mask);arr=(unsigned*)(a+p.sq_off.array);ch=(unsigned*)(b+p.cq_off.head);ct=(unsigned*)(b+p.cq_off.tail);cm=(unsigned*)(b+p.cq_off.ring_mask);ce=(io_uring_cqe*)(b+p.cq_off.cqes);
 }catch(...){cleanup();throw;}}
 ~Ring(){cleanup();} Ring(const Ring&)=delete;
 // Queue is deliberately limited to configured QD even when kernel rounds SQ size up.
 void read(const std::vector<Page>& pages,void* data,unsigned qd){
  std::vector<Run> work;work.reserve(pages.size());
  for(size_t i=0;i<pages.size();++i)work.push_back({pages[i].fd,pages[i].offset,pages[i].required,uint32_t(i),4096});
  read(work,data,qd);
 }
 void read(const std::vector<Run>& work,void* data,unsigned qd){
  size_t next=0,done=0;int error=0;
  while(done<work.size()){
   unsigned tail=*st,head=__atomic_load_n(sh,__ATOMIC_ACQUIRE),count=0;
   while(!error&&next<work.size()&&next-done<qd&&tail-head<p.sq_entries){unsigned slot=tail&*sm;auto&e=es[slot];memset(&e,0,sizeof(e));e.opcode=IORING_OP_READ;e.fd=work[next].fd;e.off=work[next].offset;e.addr=(uint64_t)((char*)data+size_t(work[next].slot)*4096);e.len=work[next].len;e.user_data=next;arr[slot]=slot;++tail;++count;++next;}
   __atomic_store_n(st,tail,__ATOMIC_RELEASE);
   for(unsigned pending=count;pending;){int r=syscall(__NR_io_uring_enter,fd,pending,0,0,nullptr,0);if(r<0&&errno==EINTR)continue;if(r<=0)sysfail("io_uring_submit");pending-=r;}
   if(done==next)break;
   unsigned h=*ch,t=__atomic_load_n(ct,__ATOMIC_ACQUIRE);
   if(h==t){int r=syscall(__NR_io_uring_enter,fd,0,1,IORING_ENTER_GETEVENTS,nullptr,0);if(r<0&&errno!=EINTR)sysfail("io_uring_wait");continue;}
   while(h!=t){auto c=ce[h&*cm];if(c.user_data>=work.size())throw std::runtime_error("bad CQ user_data");if(c.res<0||uint32_t(c.res)<work[c.user_data].required||uint32_t(c.res)>work[c.user_data].len)error=c.res<0?-c.res:EIO;++done;++h;}
   __atomic_store_n(ch,h,__ATOMIC_RELEASE);
  }
  if(error){errno=error;sysfail("O_DIRECT read (no fallback)");}if(done!=work.size())throw std::runtime_error("incomplete direct batch");
 }
};
}
#endif
