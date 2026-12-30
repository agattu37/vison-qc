#include "padim.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <omp.h>
#ifdef __CUDACC__
#include "score.cu"
#endif

using namespace padim;
using Clock = std::chrono::steady_clock;

template<class F>
void time_batch(const char* name, int batch, F run) {
    for (int i=0; i<5; ++i) run();
    std::vector<double> ms(50);
    for (double& t : ms) {
        auto start = Clock::now();
        run();
        t = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    std::sort(ms.begin(),ms.end());
    double total = std::accumulate(ms.begin(),ms.end(),0.);
    std::cout << name << ',' << batch << ',' << (ms[24]+ms[25])/2
              << ',' << ms[47] << ',' << 50000.*batch/total << std::endl;
}

void check(double value, double ref) {
    if (!std::isfinite(value) || !std::isfinite(ref) ||
        std::abs(value-ref) > 2e-4*(1+std::abs(ref)))
        throw std::runtime_error("distance mismatch: " + std::to_string(value)
                                 + " vs " + std::to_string(ref));
}

#ifdef __CUDACC__
void require(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Device {
    float* ptr = nullptr;
    explicit Device(size_t count) { require(cudaMalloc(&ptr,count*sizeof(float))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(ptr); }
    void upload(const Buffer& v) {
        require(cudaMemcpy(ptr,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));
    }
};

Buffer gpu(const Model& m, const Buffer& x, int b, const Buffer& ref, bool bench) {
    int p = m.patches, d = m.dim;
    auto w = weights(m);
    Device input(x.size()), mean(m.mean.size()), L(w.size()), W(w.size()), out(ref.size());
    mean.upload(m.mean);
    L.upload(m.lower);
    W.upload(w);
    Buffer result(ref.size());
    auto upload = [&] { input.upload(x); require(cudaDeviceSynchronize()); };
    auto download = [&] {
        require(cudaMemcpy(result.data(),out.ptr,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
    };
    upload();
    for (bool cached : {false,true}) {
        auto run = [&] {
            int blocks = (b*p+warps-1)/warps;
            if (cached)
                distances<true><<<blocks,32*warps>>>(input.ptr,mean.ptr,W.ptr,out.ptr,b,d,p);
            else
                distances<false><<<blocks,32*warps>>>(input.ptr,mean.ptr,L.ptr,out.ptr,b,d,p);
            require(cudaGetLastError());
            require(cudaDeviceSynchronize());
        };
        run();
        download();
        for (size_t i=0; i<ref.size(); ++i) check(result[i],ref[i]);
        if (bench) time_batch(cached ? "cuda_cached" : "cuda_solve",b,run);
    }
    if (bench) {
        time_batch("upload",b,upload);
        time_batch("download",b,download);
    }
    return result;
}
#endif

void experiment(int b, int d, int n, bool bench) {
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-1,1);
    Model m{n,d,Buffer(n*d),Buffer(n*d*d)};
    for (float& v : m.mean) v = sample(rng);
    for (int p=0; p<n; ++p)
        for (int i=0; i<d; ++i)
            for (int j=0; j<=i; ++j)
                m.lower[(p*d+i)*d+j] = i==j ? 1+.3f*sample(rng) : .05f*sample(rng);
    m.validate();

    // Construct x = mean + Lz so the expected distance is known independently.
    Buffer x(b*d*n), expected(b*n), out(b*n);
    for (int p=0; p<n; ++p) {
        for (int k=0; k<b; ++k) {
            double z[limit], norm = 0;
            for (int i=0; i<d; ++i) {
                z[i] = (!bench && k==0 && p==0) ? 0 : sample(rng);
                norm += z[i]*z[i];
                double v = m.mean[p*d+i];
                for (int j=0; j<=i; ++j)
                    v += m.lower[(p*d+i)*d+j]*z[j];
                x[(k*d+i)*n+p] = float(v);
            }
            expected[k*n+p] = float(std::sqrt(norm));
        }
    }
    if (bench && b==128 && std::getenv("EXPORT_FIXTURE")) {
        auto save = [](const char* name, const Buffer& v) {
            std::ofstream f(name,std::ios::binary);
            f.exceptions(std::ios::failbit | std::ios::badbit);
            f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
        };
        save("features.bin",x); save("mean.bin",m.mean);
        save("chol.bin",m.lower); save("expected.bin",expected);
        save("weights.bin",weights(m));
    }
    auto run = [&] { score(m,x.data(),b,out.data()); };
    run();
    for (size_t i=0; i<out.size(); ++i) check(out[i],expected[i]);
    if (bench) time_batch("openmp",b,run);
    else {
        auto w = weights(m);
        for (int k=0; k<b; ++k)
            for (int p=0; p<n; ++p) {
                double norm = 0;
                for (int i=0; i<d; ++i) {
                    double y = 0;
                    for (int j=0; j<=i; ++j)
                        y += w[(p*d+j)*d+i]*(x[(k*d+j)*n+p]-m.mean[p*d+j]);
                    norm += y*y;
                }
                check(std::sqrt(norm),expected[k*n+p]);
            }
    }
#ifdef __CUDACC__
    gpu(m,x,b,expected,bench);
#endif
}

#ifndef EXTENSION
#include "input.hpp"

int main(int argc, char** argv) try {
    std::cerr << "OpenMP threads: " << omp_get_max_threads() << '\n';
#ifdef __CUDACC__
    cudaDeviceProp info{};
    require(cudaGetDeviceProperties(&info,0));
    std::cerr << info.name << '\n';
#endif
    if (argc==9 && std::string(argv[1])=="--score") { from_files(argv); return 0; }
    if (argc!=1 && !(argc==2 && std::string(argv[1])=="--test"))
        throw std::invalid_argument("expected --test or --score B D P mean L x output");
    for (int d : {1,31,32,33,100,128}) experiment(3,d,7,false);
    std::cerr << "All six shapes passed.\n";
    if (argc==2 && std::string(argv[1])=="--test") return 0;
    std::cout << "method,batch,p50_ms,p95_ms,images_per_second\n";
    for (int b : {1,8,32,128}) experiment(b,100,1024,true);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
