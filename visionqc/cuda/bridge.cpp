#include <pybind11/pybind11.h>
#include <cstdint>

struct CUstream_st;
extern "C" int launch(const float*, const float*, const float*, float*,
                      int, int, int, int, CUstream_st*);

namespace py = pybind11;

#include <pybind11/numpy.h>
#define EXTENSION
#include "main.cpp"

using Array = py::array_t<float,py::array::c_style | py::array::forcecast>;

void compare(Array actual, Array expected) {
    if (actual.ndim()!=expected.ndim()) throw std::invalid_argument("rank mismatch");
    for (int i=0; i<actual.ndim(); ++i)
        if (actual.shape(i)!=expected.shape(i)) throw std::invalid_argument("shape mismatch");
    for (py::ssize_t i=0; i<actual.size(); ++i)
        check(actual.data()[i],expected.data()[i]);
}

PYBIND11_MODULE(qc, m) {
    m.def("compare", &compare);
    m.def("measure", [](std::string label, int batch, py::function fn, py::object sync) {
        time_batch(label.c_str(), batch, [&] {
            auto result = fn();
            if (!sync.is_none()) sync();
        });
    });
#ifdef WITH_GPU
    m.def("score", [](py::object x, py::object mean, py::object weights) {
        auto torch = py::module_::import("torch");
        auto device = x.attr("device");
        auto size = [](py::object t, int i) { return t.attr("size")(i).cast<int>(); };
        auto ptr = [](py::object t) {
            return reinterpret_cast<float*>(t.attr("data_ptr")().cast<std::uintptr_t>());
        };
        for (auto t : {x,mean,weights}) {
            if (!t.attr("is_cuda").cast<bool>() || !t.attr("device").equal(device)
                || !t.attr("dtype").is(torch.attr("float32")) || !t.attr("is_contiguous")()
                || t.attr("numel")().cast<long long>() >= 2147483644)
                throw std::invalid_argument("expected contiguous CUDA float32 tensors on one device");
        }
        int b=size(x,0), d=size(x,1), p=size(x,2);
        auto shape = [](py::object t) { return py::tuple(t.attr("shape")); };
        if (b<1 || d<1 || d>128 || p<1 || !shape(x).equal(py::make_tuple(b,d,p))
            || !shape(mean).equal(py::make_tuple(p,d)) || !shape(weights).equal(py::make_tuple(p,d,d)))
            throw std::invalid_argument("expected [B,D,P], [P,D], [P,D,D]");
        auto stream = torch.attr("cuda").attr("current_stream")(device);
        auto out = x.attr("new_empty")(py::make_tuple(b,p));
        for (auto t : {x,mean,weights}) t.attr("record_stream")(stream);
        auto handle = stream.attr("cuda_stream").cast<std::uintptr_t>();
        if (launch(ptr(x),ptr(mean),ptr(weights),ptr(out),b,d,p,1,
                   reinterpret_cast<CUstream_st*>(handle)))
            throw std::runtime_error("kernel launch failed");
        return out;
    });
#endif
}
