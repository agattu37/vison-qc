#pragma once
#include <fstream>
#include <limits>

Buffer read_floats(const char* path, size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != std::streamoff(count*sizeof(float)))
        throw std::runtime_error(std::string("missing or wrong size: ")+path);
    file.seekg(0);
    Buffer data(count);
    if (!file.read(reinterpret_cast<char*>(data.data()),count*sizeof(float)))
        throw std::runtime_error("short read");
    for (float v : data)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite input");
    return data;
}

void from_files(char** args) {
    int b = std::stoi(args[2]), d = std::stoi(args[3]), p = std::stoi(args[4]);
    constexpr int bound = std::numeric_limits<int>::max()-4;
    if (b<1 || d<1 || d>limit || p<1 || p>bound/d/d || b>bound/p/d)
        throw std::invalid_argument("invalid batch, channels or patch count");
    Model m{p,d,read_floats(args[5],p*d),read_floats(args[6],p*d*d)};
    m.validate();
    auto x = read_floats(args[7],b*d*p);
    Buffer out(b*p);
    score(m,x.data(),b,out.data());
#ifdef __CUDACC__
    out = gpu(m,x,b,out,false);
#endif
    for (float v : out)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite distance");
    std::ofstream file(args[8],std::ios::binary);
    file.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(float));
    file.close();
    if (!file) throw std::runtime_error("cannot write output");
}
