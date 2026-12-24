// A CUDA driver library that computes nothing: device memory is host memory, copies are real, kernels do not run.
//
// NGX unpacks DLSS's weights on the CPU and uploads them with plain copies; the model compilers (engine/compile_m.py,
// extract_k.py) read only the network launches' arguments and those uploads, never a result (packaging/model_tools.py,
// stub_ptx). So the CUDA bridge (tools/wine_nvcuda_bridge.c, D4R_ZLUDA_LIBCUDA) can record a model's test frame on
// top of this library, without ZLUDA, HIP or a GPU. The frame's picture is meaningless (capture --stubbed).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#define API extern "C" __declspec(dllexport) int
using ptr = unsigned long long;
namespace {
enum { OK = 0, INVALID = 1, NOT_FOUND = 500 };
std::mutex lock;
std::map<void*, std::vector<unsigned char>> arrayDescs;
std::map<ptr, std::vector<unsigned char>> textures, surfaces;   // the objects' resource descriptors (NGX tells one kind from the other by which query fails)
std::map<std::pair<void*, std::string>, void*> functions;
std::vector<void*> contexts;
void* const DEFAULT_CONTEXT = reinterpret_cast<void*>(0x1000);
void* alloc(size_t bytes) { return VirtualAlloc(nullptr, bytes ? bytes : 1, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
void* handle() { return calloc(1, 64); }
template <typename T> int put(T* to, T value) { if (to) *to = value; return to ? OK : INVALID; }
LUID adapter()
{
    LUID luid{};
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return luid;
    IDXGIAdapter1* a = nullptr;
    SIZE_T most = 0;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) == S_OK; ++i)
    {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && d.DedicatedVideoMemory > most)
            most = d.DedicatedVideoMemory, luid = d.AdapterLuid;
        a->Release();
    }
    factory->Release();
    return luid;
}
}

API cuInit(unsigned) { return OK; }
API cuDriverGetVersion(int* v) { return put(v, 12080); }
API cuDeviceGetCount(int* n) { return put(n, 1); }
API cuDeviceGet(int* d, int) { return put(d, 0); }
API cuDeviceGetName(char* s, int n, int) { snprintf(s, n, "d4r recorder"); return OK; }
API cuDeviceTotalMem(size_t* n, int) { return put(n, size_t(16) << 30); }
API cuDeviceTotalMem_v2(size_t* n, int) { return put(n, size_t(16) << 30); }
API cuDeviceComputeCapability(int* major, int* minor, int) { put(major, 8); return put(minor, 9); }
API cuDeviceGetUuid(void* u, int) { memset(u, 0, 16); return OK; }
API cuDeviceGetPCIBusId(char* s, int n, int) { snprintf(s, n, "0000:03:00.0"); return OK; }
API cuDeviceGetLuid(char* l, unsigned* mask, int) { const LUID a = adapter(); memcpy(l, &a, 8); return put(mask, 1u); }
API cuDeviceGetAttribute(int* v, int a, int)
{
    switch (a)
    {
    case 1: case 2: case 3: return put(v, 1024);            // threads a block, its x and y
    case 4: return put(v, 64);
    case 5: case 6: case 7: return put(v, 65535);
    case 8: return put(v, 49152);                           // shared memory
    case 9: return put(v, 65536);
    case 10: return put(v, 32);                             // warp
    case 11: return put(v, 2147483647);
    case 12: return put(v, 65536);
    case 13: return put(v, 2500000);
    case 14: return put(v, 512);                            // texture alignment
    case 16: return put(v, 64);
    case 18: case 20: case 32: case 35: return put(v, 0);    // integrated, compute mode, ECC, TCC: none
    case 33: return put(v, 3);
    case 34: case 50: return put(v, 0);
    case 51: return put(v, 32);                             // texture pitch alignment
    case 75: return put(v, 8);                              // compute capability
    case 76: return put(v, 9);
    default: return put(v, (a >= 21 && a <= 29) || (a >= 42 && a <= 49) || (a >= 52 && a <= 74) || (a >= 77 && a <= 78) ? 32768 : 1);   // image sizes
    }
}

API cuCtxCreate_v2(void** c, unsigned, int) { std::lock_guard g(lock); void* n = handle(); contexts.push_back(n); return put(c, n); }
API cuCtxDestroy_v2(void*) { return OK; }
API cuCtxPushCurrent_v2(void* c) { std::lock_guard g(lock); contexts.push_back(c); return OK; }
API cuCtxPopCurrent_v2(void** c) { std::lock_guard g(lock); void* n = contexts.empty() ? DEFAULT_CONTEXT : contexts.back(); if (!contexts.empty()) contexts.pop_back(); if (c) *c = n; return OK; }
API cuCtxSetCurrent(void* c) { std::lock_guard g(lock); if (contexts.empty()) contexts.push_back(c); else contexts.back() = c; return OK; }
API cuCtxGetCurrent(void** c) { std::lock_guard g(lock); return put(c, contexts.empty() ? DEFAULT_CONTEXT : contexts.back()); }
API cuCtxGetDevice(int* d) { return put(d, 0); }
API cuCtxSynchronize() { return OK; }
API cuCtxGetStreamPriorityRange(int* a, int* b) { put(a, 0); return put(b, -1); }
API cuCtxGetLimit(size_t* v, int) { return put(v, size_t(1) << 20); }
API cuCtxSetLimit(int, size_t) { return OK; }

API cuMemAlloc_v2(ptr* p, size_t n) { return put(p, reinterpret_cast<ptr>(alloc(n))); }
API cuMemAllocPitch_v2(ptr* p, size_t* pitch, size_t w, size_t h, unsigned) { const size_t s = (w + 511) & ~size_t(511); put(pitch, s); return put(p, reinterpret_cast<ptr>(alloc(s * h))); }
API cuMemAllocPitch(ptr* p, size_t* pitch, size_t w, size_t h, unsigned e) { return cuMemAllocPitch_v2(p, pitch, w, h, e); }
API cuMemFree_v2(ptr p) { if (p) VirtualFree(reinterpret_cast<void*>(p), 0, MEM_RELEASE); return OK; }
API cuMemHostAlloc(void** p, size_t n, unsigned) { return put(p, alloc(n)); }
API cuMemFreeHost(void* p) { if (p) VirtualFree(p, 0, MEM_RELEASE); return OK; }
API cuMemGetInfo(size_t* f, size_t* t) { put(f, size_t(12) << 30); return put(t, size_t(16) << 30); }
API cuMemGetInfo_v2(size_t* f, size_t* t) { return cuMemGetInfo(f, t); }
API cuPointerGetAttribute(void* v, int a, ptr) { if (a == 2) *static_cast<unsigned*>(v) = 2; else if (a == 1) *static_cast<void**>(v) = DEFAULT_CONTEXT; return OK; }

#define COPY(name, to_t, from_t, ...) API name(to_t to, from_t from, size_t n __VA_OPT__(,) __VA_ARGS__) { memmove((void*)to, (const void*)from, n); return OK; }
COPY(cuMemcpyHtoD, ptr, const void*) COPY(cuMemcpyHtoD_v2, ptr, const void*) COPY(cuMemcpyHtoDAsync_v2, ptr, const void*, void*)
COPY(cuMemcpyDtoH_v2, void*, ptr) COPY(cuMemcpyDtoHAsync, void*, ptr, void*) COPY(cuMemcpyDtoHAsync_v2, void*, ptr, void*)
COPY(cuMemcpyDtoD, ptr, ptr) COPY(cuMemcpyDtoD_v2, ptr, ptr) COPY(cuMemcpyDtoDAsync, ptr, ptr, void*) COPY(cuMemcpyDtoDAsync_v2, ptr, ptr, void*)
template <typename T> int fill(ptr p, T v, size_t n) { for (size_t i = 0; i < n; ++i) reinterpret_cast<T*>(p)[i] = v; return OK; }
#define SET(bits, T) \
    API cuMemsetD##bits(ptr p, T v, size_t n) { return fill<T>(p, v, n); } API cuMemsetD##bits##_v2(ptr p, T v, size_t n) { return fill<T>(p, v, n); } \
    API cuMemsetD##bits##Async(ptr p, T v, size_t n, void*) { return fill<T>(p, v, n); } \
    API cuMemsetD2D##bits(ptr p, size_t s, T v, size_t w, size_t h) { for (size_t y = 0; y < h; ++y) fill<T>(p + y * s, v, w); return OK; } \
    API cuMemsetD2D##bits##_v2(ptr p, size_t s, T v, size_t w, size_t h) { return cuMemsetD2D##bits(p, s, v, w, h); }
SET(8, unsigned char) SET(16, unsigned short) SET(32, unsigned)

// CUDA_MEMCPY2D: x, y, type (1 host, 2 device, 3 array, 4 unified), host, device, array, pitch; twice, then the size
struct Side { size_t x, y; unsigned type; const void* host; ptr device; void* array; size_t pitch; };
struct Copy2D { Side from, to; size_t width, height; };
API cuMemcpy2D_v2(const Copy2D* c)
{
    auto at = [](const Side& s) -> unsigned char* {   // (arrays hold nothing that a launch's arguments point into)
        auto base = s.type == 1 ? static_cast<unsigned char*>(const_cast<void*>(s.host)) : s.type == 3 ? nullptr : reinterpret_cast<unsigned char*>(s.device);
        return base ? base + s.y * s.pitch + s.x : nullptr;
    };
    unsigned char *from = at(c->from), *to = at(c->to);
    if (!to) return OK;
    for (size_t y = 0; y < c->height; ++y)
        if (from) memmove(to + y * (c->to.pitch ? c->to.pitch : c->width), from + y * (c->from.pitch ? c->from.pitch : c->width), c->width);
        else memset(to + y * (c->to.pitch ? c->to.pitch : c->width), 0, c->width);
    return OK;
}

int makeArray(void** a, const void* d, size_t n) { std::lock_guard g(lock); void* h = handle(); arrayDescs[h].assign(static_cast<const unsigned char*>(d), static_cast<const unsigned char*>(d) + n); return put(a, h); }
API cuArrayCreate_v2(void** a, const void* d) { return makeArray(a, d, 24); }
API cuArray3DCreate_v2(void** a, const void* d) { return makeArray(a, d, 40); }
API cuArrayGetDescriptor_v2(void* to, void* a)
{
    std::lock_guard g(lock);
    auto i = arrayDescs.find(a);
    if (i == arrayDescs.end()) return INVALID;
    const auto& d = i->second;
    memcpy(to, d.data(), 16);                                       // width, height
    memcpy(static_cast<char*>(to) + 16, d.data() + (d.size() == 40 ? 24 : 16), 8);   // format, channels
    return OK;
}
API cuArrayDestroy(void*) { return OK; }
API cuMipmappedArrayDestroy(void*) { return OK; }
API cuDestroyExternalMemory(void*) { return OK; }
int makeObject(std::map<ptr, std::vector<unsigned char>>& objects, ptr* o, const void* d) { std::lock_guard g(lock); const ptr h = reinterpret_cast<ptr>(handle()); objects[h].assign(static_cast<const unsigned char*>(d), static_cast<const unsigned char*>(d) + 144); return put(o, h); }
int describe(std::map<ptr, std::vector<unsigned char>>& objects, void* d, ptr o) { std::lock_guard g(lock); auto i = objects.find(o); if (i == objects.end()) return INVALID; memcpy(d, i->second.data(), 144); return OK; }
API cuTexObjectCreate(ptr* o, const void* d, const void*, const void*) { return makeObject(textures, o, d); }
API cuTexObjectDestroy(ptr) { return OK; }
API cuTexObjectGetResourceDesc(void* d, ptr o) { return describe(textures, d, o); }
API cuSurfObjectCreate(ptr* o, const void* d) { return makeObject(surfaces, o, d); }
API cuSurfObjectDestroy(ptr) { return OK; }
API cuSurfObjectGetResourceDesc(void* d, ptr o) { return describe(surfaces, d, o); }

API cuModuleLoad(void** m, const char*) { return put(m, handle()); }
API cuModuleLoadData(void** m, const void*) { return put(m, handle()); }
API cuModuleLoadDataEx(void** m, const void*, unsigned, void*, void*) { return put(m, handle()); }
API cuModuleUnload(void*) { return OK; }
API cuModuleGetFunction(void** f, void* m, const char* name) { std::lock_guard g(lock); void*& h = functions[{m, name}]; if (!h) h = handle(); return put(f, h); }
API cuModuleGetGlobal(ptr*, size_t*, void*, const char* name) { fprintf(stderr, "recorder: module global %s asked for\n", name); return NOT_FOUND; }
API cuModuleGetGlobal_v2(ptr* p, size_t* n, void* m, const char* name) { return cuModuleGetGlobal(p, n, m, name); }
API cuLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) { return OK; }
API cuFuncSetAttribute(void*, int, int) { return OK; }
API cuFuncGetAttribute(int* v, int a, void*) { return put(v, a == 0 ? 1024 : a == 5 ? 80 : 0); }
API cuOccupancyMaxActiveBlocksPerMultiprocessor(int* n, void*, int, size_t) { return put(n, 8); }
API cuOccupancyMaxPotentialBlockSize(int* g, int* b, void*, void*, size_t, int) { put(g, 512); return put(b, 256); }

API cuStreamCreate(void** s, unsigned) { return put(s, handle()); }
API cuStreamCreateWithPriority(void** s, unsigned, int) { return put(s, handle()); }
API cuStreamDestroy(void*) { return OK; }
API cuStreamDestroy_v2(void*) { return OK; }
API cuStreamSynchronize(void*) { return OK; }
API cuStreamQuery(void*) { return OK; }
API cuStreamWaitEvent(void*, void*, unsigned) { return OK; }
API cuStreamGetFlags(void*, unsigned* f) { return put(f, 0u); }
API cuStreamGetPriority(void*, int* p) { return put(p, 0); }
API cuEventCreate(void** e, unsigned) { return put(e, handle()); }
API cuEventDestroy(void*) { return OK; }
API cuEventDestroy_v2(void*) { return OK; }
API cuEventRecord(void*, void*) { return OK; }
API cuEventRecordWithFlags(void*, void*, unsigned) { return OK; }
API cuEventSynchronize(void*) { return OK; }
API cuEventQuery(void*) { return OK; }
API cuEventElapsedTime(float* ms, void*, void*) { return put(ms, 0.0f); }
API cuGetErrorString(int e, const char** s) { return put(s, e ? "recorder: error" : "no error"); }
