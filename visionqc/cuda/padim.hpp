#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace padim {
using Buffer = std::vector<float>;
constexpr int limit = 128;

struct Model {
    int patches, dim;
    Buffer mean, lower;

    void validate() const {
        if (dim < 1 || dim > limit || patches < 1 ||
            mean.size() != size_t(patches)*dim || lower.size() != mean.size()*dim)
            throw std::invalid_argument("invalid model shape");
        for (int p=0; p<patches; ++p)
            for (int i=0; i<dim; ++i)
                if (!(lower[(size_t(p)*dim+i)*dim+i] > 0))
                    throw std::invalid_argument("expected positive Cholesky diagonal");
    }
};

// VisionQC stores embeddings in [batch, channel, patch] order.
inline void score(const Model& m, const float* x, int batch, float* out) {
    const int d = m.dim, n = m.patches;
    #pragma omp parallel for schedule(static)
    for (int p=0; p<n; ++p) {
        const float* L = m.lower.data() + size_t(p)*d*d;
        float y[limit];
        for (int b=0; b<batch; ++b) {
            float norm = 0;
            for (int i=0; i<d; ++i) {
                float dot = 0;
                #pragma omp simd reduction(+:dot)
                for (int j=0; j<i; ++j)
                    dot += L[i*d+j]*y[j];
                y[i] = (x[(b*d+i)*n+p]-m.mean[p*d+i]-dot)/L[i*d+i];
                norm += y[i]*y[i];
            }
            out[b*n+p] = std::sqrt(norm);
        }
    }
}

// Solve Lw = e_j one column at a time. Consecutive warp lanes read
// consecutive entries of a column, so store each column contiguously.
inline Buffer weights(const Model& m) {
    Buffer w(m.lower.size());
    const int d = m.dim;
    #pragma omp parallel for schedule(static)
    for (int p=0; p<m.patches; ++p) {
        const float* L = m.lower.data() + size_t(p)*d*d;
        for (int j=0; j<d; ++j) {
            float* col = w.data() + (size_t(p)*d+j)*d;
            for (int i=j; i<d; ++i) {
                double v = (i==j);
                for (int k=j; k<i; ++k)
                    v -= double(L[i*d+k])*col[k];
                col[i] = float(v/L[i*d+i]);
            }
        }
    }
    return w;
}
}
