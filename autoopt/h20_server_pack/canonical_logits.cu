// Validation only. Both classes below are the original implementations of the two entry points.
#include "e2e.cuh"
#include <cstring>
#include <fstream>
#include <iostream>

template<class T> std::vector<T> read_input(const char* file, size_t offset, size_t count) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(offset + sizeof(T)*count))
        throw std::runtime_error(std::string("unexpected input size: ") + file);
    in.seekg(offset);
    std::vector<T> data(count);
    in.read(reinterpret_cast<char*>(data.data()),count*sizeof(T));
    if (!in) throw std::runtime_error("failed to read input");
    return data;
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("expected images.idx images.f32 model.f32");
    constexpr int n = 10000;
    auto bytes = read_input<unsigned char>(argv[1],16,n*784);
    auto pixels = read_input<float>(argv[2],0,n*784);
    auto weights = read_input<float>(argv[3],0,2930);
    E2EPipeline<2,4,8,16,16,8,128> guide(weights,n,true,1);
    FusedNetH2<2,4,8,16,16,8,128> unified(weights);
    float* input = nullptr;
    float* logits = nullptr;
    e2e_check(cudaMalloc(&input,pixels.size()*sizeof(float)), "float input");
    e2e_check(cudaMalloc(&logits,n*10*sizeof(float)), "logits");
    e2e_check(cudaMemcpy(input,pixels.data(),pixels.size()*sizeof(float),cudaMemcpyHostToDevice), "f32 H2D");
    e2e_check(cudaMemcpy(guide.dX,bytes.data(),bytes.size(),cudaMemcpyHostToDevice), "u8 H2D");
    std::vector<float> reference(n*10), candidate(n*10);
    std::vector<unsigned char> p(n),q(n);
    guide.launch(0,n,guide.dPred,logits,0);
    e2e_check(cudaMemcpy(reference.data(),logits,reference.size()*sizeof(float),cudaMemcpyDeviceToHost),"guide logits");
    e2e_check(cudaMemcpy(p.data(),guide.dPred,n,cudaMemcpyDeviceToHost),"guide predictions");
    unified.launch(input,guide.dPred,logits,n);
    e2e_check(cudaMemcpy(candidate.data(),logits,candidate.size()*sizeof(float),cudaMemcpyDeviceToHost),"unified logits");
    e2e_check(cudaMemcpy(q.data(),guide.dPred,n,cudaMemcpyDeviceToHost),"unified predictions");
    size_t different=0, nonfinite=0;
    for (size_t i=0;i<reference.size();++i) {
        different += std::memcmp(&reference[i],&candidate[i],sizeof(float))!=0;
        nonfinite += !std::isfinite(reference[i]) || !std::isfinite(candidate[i]);
    }
    std::cout << "{\"logits\":" << reference.size() << ",\"different_f32_bits\":" << different
              << ",\"nonfinite\":" << nonfinite << ",\"predictions_equal\":" << (p==q?"true":"false") << "}\n";
    e2e_check(cudaFree(input),"free input"); e2e_check(cudaFree(logits),"free logits");
    return different || nonfinite || p!=q ? 1 : 0;
} catch(const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
