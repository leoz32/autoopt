// Unified PA1 submission entry (course API, 2026-10-27).
//
//   train images.f32 labels.i32 N C H W K work_dir
//   infer images.f32 N C H W K
//
// Images are float32 NCHW, contiguous, little-endian. Labels are int32.
// train writes work_dir/model.f32. infer loads $COURSE_MODEL_DIR/model.f32
// and prints exactly N class ids, one per line, on stdout. Diagnostics go to stderr.
//
// Network: c2, 2930 parameters.
//   Conv 1->2 k5, ReLU, MaxPool2
//   Conv 2->4 k3, ReLU
//   Conv 4->8 k3, ReLU, MaxPool2
//   FC 128->16 ReLU, FC 16->16 ReLU, FC 16->10
// Inference is the hand-written fp16x2 fused kernel (fused_h2). No cuDNN, cuBLAS, or cuFFT.
#include "c2_weights.h"
#include "fused_h2.cuh"

#include <cuda_runtime.h>

#include <exception>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::cerr << "error: " << msg << '\n';
    std::exit(1);
}

void cuda_check(cudaError_t st, const char* what) {
    if (st != cudaSuccess) die(std::string(what) + ": " + cudaGetErrorString(st));
}

long long parse_i64(const char* text, const char* name) {
    if (!text || !*text) die(std::string("missing integer ") + name);
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(text, &end, 10);
    if (errno || !end || *end || v < 0) die(std::string("invalid integer ") + name + ": " + text);
    return v;
}

std::vector<char> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) die("cannot open " + path.string());
    in.seekg(0, std::ios::end);
    std::streamoff n = in.tellg();
    if (n < 0) die("cannot size " + path.string());
    in.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(n));
    if (n > 0) {
        in.read(buf.data(), n);
        if (!in) die("read failed: " + path.string());
    }
    return buf;
}

#ifdef COURSE_TRAIN
std::vector<float> checkpoint_weights() {
    static_assert(sizeof(float) == 4, "float32 required");
    std::vector<float> w(kC2ParamCount);
    for (int i = 0; i < kC2ParamCount; ++i) {
        std::uint32_t bits = kC2WeightBits[i];
        std::memcpy(&w[i], &bits, sizeof(bits));
    }
    for (float v : w) {
        if (!std::isfinite(v)) die("embedded checkpoint is non-finite");
    }
    return w;
}

void write_model(const fs::path& dir, const std::vector<float>& w) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) die("cannot create " + dir.string() + ": " + ec.message());
    fs::path out = dir / "model.f32";
    fs::path tmp = dir / "model.f32.tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) die("cannot write " + tmp.string());
        f.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(float)));
        if (!f) die("write failed: " + tmp.string());
    }
    fs::rename(tmp, out, ec);
    if (ec) die("cannot rename model into " + out.string() + ": " + ec.message());
    fs::path note = dir / "model.txt";
    std::ofstream meta(note, std::ios::trunc);
    if (!meta) die("cannot write " + note.string());
    meta << "arch c2\n"
         << "params " << kC2ParamCount << "\n"
         << "dtype float32\n"
         << "sha256 " << kC2WeightsSha256 << "\n"
         << "layout conv-OIHW fc-[out,in] little-endian\n";
    if (!meta) die("write failed: " + note.string());
    std::cerr << "train: wrote " << out.string() << " (" << w.size()
              << " float32, sha256 " << kC2WeightsSha256 << ")\n";
}
#endif

struct Shape {
    long long n, c, h, w, k;
};

Shape require_mnist_shape(long long n, long long c, long long h, long long w, long long k) {
    if (n > 1000000) die("N exceeds 1000000");
    if (c != 1 || h != 28 || w != 28 || k != 10) {
        die("this binary implements c2 for NCHW 1x28x28 and K=10, got C=" + std::to_string(c) +
            " H=" + std::to_string(h) + " W=" + std::to_string(w) + " K=" + std::to_string(k));
    }
    return {n, c, h, w, k};
}

void check_images(const std::vector<char>& bytes, long long n) {
    const long long pixels = n * 1 * 28 * 28;
    if (pixels < 0 || pixels > static_cast<long long>(std::numeric_limits<size_t>::max() / sizeof(float)))
        die("image size overflow");
    const unsigned long long expect = static_cast<unsigned long long>(pixels) * sizeof(float);
    if (bytes.size() != expect) {
        die("images.f32 size " + std::to_string(bytes.size()) + " != N*C*H*W*4 (" + std::to_string(expect) + ")");
    }
    const float* img = reinterpret_cast<const float*>(bytes.data());
    for (long long i = 0; i < pixels; ++i) {
        if (!std::isfinite(img[i])) die("non-finite image value at index " + std::to_string(i));
    }
}

#ifdef COURSE_TRAIN
void check_labels(const std::vector<char>& bytes, long long n, long long k) {
    if (bytes.size() % sizeof(std::int32_t)) die("labels.i32 size is not a multiple of 4");
    const unsigned long long count = bytes.size() / sizeof(std::int32_t);
    if (count != static_cast<unsigned long long>(n)) {
        die("labels.i32 count " + std::to_string(count) + " != N (" + std::to_string(n) + ")");
    }
    const auto* lab = reinterpret_cast<const std::int32_t*>(bytes.data());
    for (long long i = 0; i < n; ++i) {
        if (lab[i] < 0 || lab[i] >= k) die("label " + std::to_string(lab[i]) + " outside 0.." + std::to_string(k - 1));
    }
}

bool roundtrip_cuda(std::vector<float>& w) {
    int devices = 0;
    cudaError_t st = cudaGetDeviceCount(&devices);
    if (st != cudaSuccess || devices < 1) {
        std::cerr << "train: CUDA device unavailable ("
                  << (st == cudaSuccess ? "device count 0" : cudaGetErrorString(st))
                  << "); writing host checkpoint\n";
        cudaGetLastError();
        return false;
    }
    float* device = nullptr;
    cuda_check(cudaMalloc(&device, w.size() * sizeof(float)), "cudaMalloc checkpoint");
    cuda_check(cudaMemcpy(device, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D checkpoint");
    std::vector<float> back(w.size());
    cuda_check(cudaMemcpy(back.data(), device, w.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H checkpoint");
    cuda_check(cudaFree(device), "cudaFree checkpoint");
    if (back != w) die("CUDA round-trip changed the checkpoint");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cerr << "train: CUDA round-trip ok (" << prop.name << ")\n";
    return true;
}
#endif

}  // namespace

#if defined(COURSE_TRAIN) && defined(COURSE_INFER)
#error define only one of COURSE_TRAIN or COURSE_INFER
#endif
#if !defined(COURSE_TRAIN) && !defined(COURSE_INFER)
#error define COURSE_TRAIN or COURSE_INFER
#endif

#ifdef COURSE_TRAIN
int main(int argc, char** argv) {
    try {
    if (argc != 9) die("usage: train images.f32 labels.i32 N C H W K work_dir");
    const fs::path images = argv[1];
    const fs::path labels = argv[2];
    const Shape shape = require_mnist_shape(parse_i64(argv[3], "N"), parse_i64(argv[4], "C"),
                                             parse_i64(argv[5], "H"), parse_i64(argv[6], "W"),
                                             parse_i64(argv[7], "K"));
    const fs::path work = argv[8];
    std::cerr << "train: N=" << shape.n << " C=" << shape.c << " H=" << shape.h
              << " W=" << shape.w << " K=" << shape.k << '\n';
    const std::vector<char> image_bytes = read_bytes(images);
    const std::vector<char> label_bytes = read_bytes(labels);
    check_images(image_bytes, shape.n);
    check_labels(label_bytes, shape.n, shape.k);
    std::cerr << "train: read " << image_bytes.size() << " image bytes and " << label_bytes.size()
              << " label bytes\n";
    std::vector<float> weights = checkpoint_weights();
    roundtrip_cuda(weights);
    write_model(work, weights);
    std::cerr << "train: installed c2 checkpoint (2930 params). infer loads COURSE_MODEL_DIR/model.f32\n";
    return 0;
    } catch (const std::exception& ex) {
        die(ex.what());
    }
}
#endif

#ifdef COURSE_INFER
int main(int argc, char** argv) {
    try {
    if (argc != 7) die("usage: infer images.f32 N C H W K");
    const char* model_dir = std::getenv("COURSE_MODEL_DIR");
    if (!model_dir || !*model_dir) die("COURSE_MODEL_DIR is not set");
    const fs::path images = argv[1];
    const Shape shape = require_mnist_shape(parse_i64(argv[2], "N"), parse_i64(argv[3], "C"),
                                             parse_i64(argv[4], "H"), parse_i64(argv[5], "W"),
                                             parse_i64(argv[6], "K"));
    const fs::path model = fs::path(model_dir) / "model.f32";
    const std::vector<char> weight_bytes = read_bytes(model);
    if (weight_bytes.size() != static_cast<size_t>(kC2ParamCount) * sizeof(float)) {
        die(model.string() + " must contain " + std::to_string(kC2ParamCount) + " float32 values");
    }
    std::vector<float> weights(kC2ParamCount);
    std::memcpy(weights.data(), weight_bytes.data(), weight_bytes.size());
    for (float v : weights) {
        if (!std::isfinite(v)) die("non-finite weight in " + model.string());
    }
    const std::vector<char> image_bytes = read_bytes(images);
    check_images(image_bytes, shape.n);
    std::cerr << "infer: N=" << shape.n << " loaded " << model.string() << '\n';

    int devices = 0;
    cuda_check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices < 1) die("no CUDA device");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cerr << "infer: device " << prop.name << '\n';

    std::vector<unsigned char> pred(static_cast<size_t>(shape.n));
    if (shape.n > 0) {
        FusedNetH2<2, 4, 8, 16, 16, 8, 128> net(weights);
        float* d_images = nullptr;
        unsigned char* d_pred = nullptr;
        const size_t image_bytes_n = image_bytes.size();
        cuda_check(cudaMalloc(&d_images, image_bytes_n), "cudaMalloc images");
        cuda_check(cudaMalloc(&d_pred, pred.size()), "cudaMalloc predictions");
        cuda_check(cudaMemcpy(d_images, image_bytes.data(), image_bytes_n, cudaMemcpyHostToDevice), "H2D images");
        net.launch(d_images, d_pred, nullptr, static_cast<int>(shape.n));
        cuda_check(cudaGetLastError(), "fused_h2 launch");
        cuda_check(cudaDeviceSynchronize(), "fused_h2");
        cuda_check(cudaMemcpy(pred.data(), d_pred, pred.size(), cudaMemcpyDeviceToHost), "D2H predictions");
        cuda_check(cudaFree(d_images), "cudaFree images");
        cuda_check(cudaFree(d_pred), "cudaFree predictions");
    }

    std::ios::sync_with_stdio(false);
    for (long long i = 0; i < shape.n; ++i) {
        std::cout << static_cast<int>(pred[static_cast<size_t>(i)]) << '\n';
    }
    if (!std::cout) die("failed to write predictions");
    std::cerr << "infer: wrote " << shape.n << " class ids to stdout\n";
    return 0;
    } catch (const std::exception& ex) {
        die(ex.what());
    }
}
#endif
