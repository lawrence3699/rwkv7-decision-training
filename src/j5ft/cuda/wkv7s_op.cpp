#include <torch/extension.h>

void cuda_forward(int B, int T, int H, int CH, float* w, float* q, float* k, float* v, float* a, float* b, float* s0, float* y, float* s, float* sa);
void cuda_backward(int B, int T, int H, int CH, float* w, float* q, float* k, float* v, float* a, float* b, float* dy, float* s, float* sa, float* dsT,
                   float* dw, float* dq, float* dk, float* dv, float* da, float* db, float* ds0);

static float* p(torch::Tensor& t) { return (float*)t.data_ptr(); }

void forward(int64_t CH, torch::Tensor& w, torch::Tensor& q, torch::Tensor& k, torch::Tensor& v, torch::Tensor& a, torch::Tensor& b,
             torch::Tensor& s0, torch::Tensor& y, torch::Tensor& s, torch::Tensor& sa) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_forward(B, T, H, (int)CH, p(w), p(q), p(k), p(v), p(a), p(b), p(s0), p(y), p(s), p(sa));
}
void backward(int64_t CH, torch::Tensor& w, torch::Tensor& q, torch::Tensor& k, torch::Tensor& v, torch::Tensor& a, torch::Tensor& b,
              torch::Tensor& dy, torch::Tensor& s, torch::Tensor& sa, torch::Tensor& dsT,
              torch::Tensor& dw, torch::Tensor& dq, torch::Tensor& dk, torch::Tensor& dv, torch::Tensor& da, torch::Tensor& db, torch::Tensor& ds0) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_backward(B, T, H, (int)CH, p(w), p(q), p(k), p(v), p(a), p(b), p(dy), p(s), p(sa), p(dsT), p(dw), p(dq), p(dk), p(dv), p(da), p(db), p(ds0));
}

TORCH_LIBRARY(j5wkv7s, m) {
    m.def("forward", forward);
    m.def("backward", backward);
}
