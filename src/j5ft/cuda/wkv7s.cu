// RWKV-7 WKV recurrence with a carried state, fp32, forward and hand-written backward (2026-11-27).
// The step, per batch row and head, with S the [value, key] state (rwkv7_recurrent of the official modeling code):
//     sa_i  = sum_j S_ij a_j                       a = -kk
//     S_ij  = S_ij w_j + sa_i b_j + v_i k_j        w = exp(w_log), b = kk * a_gate
//     y_i   = sum_j S_ij q_j                       q = r
// One CUDA block per (head, batch row), one thread per value channel i (forward) / key channel i (backward).
// The backward pass walks the sequence from the end and steps the state BACK ((S' - v k - sa b) / w), as the
// kernel of RWKV-LM does (RWKV-v7 train_temp/cuda/wkv7_cuda.cu); the forward pass stores the state every CH tokens
// and at the last token, and the backward pass reloads it there, so a stepped-back state is never more than CH - 1
// divisions old. Added here: an initial state, the final state, and the gradients through both.
#include <stdio.h>
#include <assert.h>
typedef const float * __restrict__ F_;
typedef float * __restrict__ O_;
typedef long long L;

__global__ void forward_kernel(int T, int H, int CH, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, F_ s0_, O_ y_, O_ s_, O_ sa_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
    int NC = (T + CH - 1) / CH;
    float state[C];
    {
        L base = ((L)(bb * H + hh) * C + i) * C;                 // s0 [B, H, value, key]
        #pragma unroll
        for (int j = 0; j < C; j++) state[j] = s0_[base + j];
    }
    __shared__ float q[C], k[C], w[C], a[C], b[C];
    for (int t = 0; t < T; t++) {
        L ind = ((L)(bb * T + t) * H + hh) * C + i;
        __syncthreads();
        q[i] = q_[ind]; w[i] = expf(w_[ind]); k[i] = k_[ind]; a[i] = a_[ind]; b[i] = b_[ind];
        __syncthreads();
        float sa = 0;
        #pragma unroll
        for (int j = 0; j < C; j++) sa += a[j] * state[j];
        sa_[ind] = sa;
        float v = v_[ind];
        float y = 0;
        #pragma unroll
        for (int j = 0; j < C; j++) {
            float& s = state[j];
            s = s * w[j] + sa * b[j] + k[j] * v;
            y += s * q[j];
        }
        y_[ind] = y;
        if ((t + 1) % CH == 0 || t == T - 1) {                   // stored as [key, value]
            L base = (((L)(bb * H + hh) * NC + t / CH) * C) * C + i;
            #pragma unroll
            for (int j = 0; j < C; j++) s_[base + (L)j * C] = state[j];
        }
    }
}

__global__ void backward_kernel(int T, int H, int CH, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, F_ s_, F_ sa_, F_ dsT_,
                                O_ dw_, O_ dq_, O_ dk_, O_ dv_, O_ da_, O_ db_, O_ ds0_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
    int NC = (T + CH - 1) / CH;
    float stateT[C], dstate[C], dstateT[C];                      // S[:, i] ; dS[i, :] ; dS[:, i]
    {
        L base = ((L)(bb * H + hh) * C) * C;                     // gradient of the final state, [B, H, value, key]
        #pragma unroll
        for (int j = 0; j < C; j++) {
            dstate[j] = dsT_[base + (L)i * C + j];
            dstateT[j] = dsT_[base + (L)j * C + i];
            stateT[j] = 0;
        }
    }
    __shared__ float w[C], q[C], k[C], v[C], a[C], b[C], dy[C], sa[C], dSb_shared[C];
    float qi, wi, ki, ai, bi, dyi;
    for (int t = T - 1; t >= 0; t--) {
        L ind = ((L)(bb * T + t) * H + hh) * C + i;
        __syncthreads();
        q[i] = qi = q_[ind];
        w[i] = wi = expf(w_[ind]);
        k[i] = ki = k_[ind];
        a[i] = ai = a_[ind];
        b[i] = bi = b_[ind];
        v[i] = v_[ind];
        dy[i] = dyi = dy_[ind];
        sa[i] = sa_[ind];
        __syncthreads();
        if ((t + 1) % CH == 0 || t == T - 1) {
            L base = (((L)(bb * H + hh) * NC + t / CH) * C + i) * C;
            #pragma unroll
            for (int j = 0; j < C; j++) stateT[j] = s_[base + j];
        }
        float dq = 0;
        #pragma unroll
        for (int j = 0; j < C; j++) dq += stateT[j] * dy[j];
        dq_[ind] = dq;
        float iwi = 1.0f / wi;
        #pragma unroll
        for (int j = 0; j < C; j++) {
            stateT[j] = (stateT[j] - ki * v[j] - bi * sa[j]) * iwi;      // the state before this token
            dstate[j] += dyi * q[j];
            dstateT[j] += qi * dy[j];
        }
        float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
        #pragma unroll
        for (int j = 0; j < C; j++) {
            dw += dstateT[j] * stateT[j];
            dk += dstateT[j] * v[j];
            dv += dstate[j] * k[j];
            dSb += dstate[j] * b[j];
            db += dstateT[j] * sa[j];
        }
        dw_[ind] = dw * wi;                                      // with respect to w_log
        dk_[ind] = dk;
        dv_[ind] = dv;
        db_[ind] = db;
        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();
        float da = 0;
        #pragma unroll
        for (int j = 0; j < C; j++) da += stateT[j] * dSb_shared[j];
        da_[ind] = da;
        #pragma unroll
        for (int j = 0; j < C; j++) {
            dstate[j] = dstate[j] * w[j] + dSb * a[j];
            dstateT[j] = dstateT[j] * wi + ai * dSb_shared[j];
        }
    }
    {
        L base = ((L)(bb * H + hh) * C + i) * C;                 // gradient of the initial state, [B, H, value, key]
        #pragma unroll
        for (int j = 0; j < C; j++) ds0_[base + j] = dstate[j];
    }
}

void cuda_forward(int B, int T, int H, int CH, float* w, float* q, float* k, float* v, float* a, float* b, float* s0, float* y, float* s, float* sa) {
    forward_kernel<<<dim3(H, B), dim3(_C_)>>>(T, H, CH, w, q, k, v, a, b, s0, y, s, sa);
}
void cuda_backward(int B, int T, int H, int CH, float* w, float* q, float* k, float* v, float* a, float* b, float* dy, float* s, float* sa, float* dsT,
                   float* dw, float* dq, float* dk, float* dv, float* da, float* db, float* ds0) {
    backward_kernel<<<dim3(H, B), dim3(_C_)>>>(T, H, CH, w, q, k, v, a, b, dy, s, sa, dsT, dw, dq, dk, dv, da, db, ds0);
}
