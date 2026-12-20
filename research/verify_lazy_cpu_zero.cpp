#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static size_t private_kib() {
    std::ifstream input("/proc/self/smaps_rollup");
    std::string line;
    size_t total=0;
    while (std::getline(input,line)) {
        if (line.rfind("Private_Clean:",0)==0 || line.rfind("Private_Dirty:",0)==0) {
            total += std::stoull(line.substr(line.find(':')+1));
        }
    }
    return total;
}
int main() {
    constexpr size_t length=256*1024*1024+123;
    auto * buffer=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),length);
    if (!buffer) return 2;
    auto * p=static_cast<uint8_t *>(ggml_backend_buffer_get_base(buffer));
    std::memset(p,0xA5,length);
    const auto resident_before=private_kib();
    const auto started=std::chrono::steady_clock::now();
    ggml_backend_buffer_clear(buffer,0);
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    const auto resident_after=private_kib();
    bool exact=std::all_of(p,p+length,[](uint8_t v){return v==0;});
    ggml_backend_buffer_clear(buffer,0x37);
    exact=exact && std::all_of(p,p+length,[](uint8_t v){return v==0x37;});
    ggml_backend_buffer_clear(buffer,0);
    exact=exact && std::all_of(p,p+length,[](uint8_t v){return v==0;});
    ggml_backend_buffer_free(buffer);
    // An external buffer must preserve neighboring bytes and clear exactly.
    void * allocation=nullptr;
    if (posix_memalign(&allocation,64,length+128)!=0) return 3;
    auto * external=static_cast<uint8_t *>(allocation);
    std::memset(external,0x42,length+128);
    auto * wrapped=ggml_backend_cpu_buffer_from_ptr(external+64,length);
    ggml_backend_buffer_clear(wrapped,0);
    exact=exact && std::all_of(external,external+64,[](uint8_t v){return v==0x42;});
    exact=exact && std::all_of(external+64,external+64+length,[](uint8_t v){return v==0;});
    exact=exact && std::all_of(external+64+length,external+128+length,[](uint8_t v){return v==0x42;});
    ggml_backend_buffer_free(wrapped);
    free(allocation);
    std::cout<<"{\"bytes\":"<<length<<",\"private_before_kib\":"<<resident_before<<",\"private_after_kib\":"<<resident_after<<",\"clear_seconds\":"<<seconds<<",\"exact\":"<<(exact?"true":"false")<<"}\n";
    return exact?0:1;
}
