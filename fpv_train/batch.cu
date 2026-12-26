// Discrete observations and contact tests. Dynamics and losses live in PyTorch.
// All buffers are contiguous float32 on the active PyTorch CUDA stream.
#include "ray.cuh"
#include <math_constants.h>

namespace fpv_batch {
constexpr int visible = 16;
struct Gate {
    float x, y, z, c, s;
    __device__ float3 local(float3 p) const {
        float dx = p.x - x, dy = p.y - y;
        return {c * dx + s * dy, c * dy - s * dx, p.z - z};
    }
};
struct Rotation {
    float m[3][3];
};

__global__ void depthKernel(const float3* positions, const Rotation* attitude, const Gate* gates,
                            const float3* rays, int pixels, int samples, float w, float h, float* depth) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels)
        return;
    View view{};
    auto p = positions[b];
    view.p[0] = p.x;
    view.p[1] = p.y;
    view.p[2] = p.z;
    const auto& r = attitude[b].m;
    float best = CUDART_INF_F;
    for (int j = 0; j < samples; ++j) {
        auto ray = rays[i * samples + j];
        float3 d;
        d.x = r[0][0] * ray.x + r[0][1] * ray.y + r[0][2] * ray.z;
        d.y = r[1][0] * ray.x + r[1][1] * ray.y + r[1][2] * ray.z;
        d.z = r[2][0] * ray.x + r[2][1] * ray.y + r[2][2] * ray.z;
        if (d.z < 0)
            best = fminf(best, -p.z / d.z);
        for (int k = 0; k < visible; ++k) {
            auto g = gates[b * visible + k];
            Frame f{g.x, g.y, g.z, g.c, g.s, w, h};
            float y, z, shade;
            best = fpv_ray::intersect(f, .2f, view, d, best, y, z, shade);
        }
    }
    depth[b * pixels + i] = best;
}

// Match the game's ellipsoid support and swept collision test for each physics tick.
__device__ float3 support(const Rotation& r, Gate g, float3 radii) {
    float a = 0, b = 0, c = 0;
    float scale[3] = {radii.x, radii.y, radii.z};
    for (int i = 0; i < 3; i++) {
        float x = r.m[0][i] * scale[i], y = r.m[1][i] * scale[i], z = r.m[2][i] * scale[i];
        float u = g.c * x + g.s * y, v = g.c * y - g.s * x;
        a += u * u;
        b += v * v;
        c += z * z;
    }
    return {sqrtf(a), sqrtf(b), sqrtf(c)};
}
__device__ bool slab(float p, float q, float radius, float& enter, float& leave) {
    float delta = q - p;
    if (fabsf(delta) < 1e-10f)
        return fabsf(p) <= radius;
    float a = (-radius - p) / delta, b = (radius - p) / delta;
    enter = fmaxf(enter, fminf(a, b));
    leave = fminf(leave, fmaxf(a, b));
    return enter <= leave;
}
__device__ bool contact(Gate gate, float3 p, float3 q, const Rotation& r0, const Rotation& r1, float3 radii,
                        float w, float h) {
    auto a = gate.local(p), b = gate.local(q);
    float bound = .1f + fmaxf(radii.x, fmaxf(radii.y, radii.z));
    if (fminf(a.x, b.x) > bound || fmaxf(a.x, b.x) < -bound)
        return false;
    auto u = support(r0, gate, radii), v = support(r1, gate, radii);
    float rx = fmaxf(u.x, v.x), ry = fmaxf(u.y, v.y), rz = fmaxf(u.z, v.z);
    float t0 = 0, t1 = 1;
    if (!slab(a.x, b.x, .1f + rx, t0, t1))
        return false;
    for (int sign = -1; sign <= 1; sign += 2) {
        float y = sign * (w + .1f), z = sign * (h + .1f);
        float lo = t0, hi = t1;
        if (slab(a.y - y, b.y - y, .1f + ry, lo, hi) && slab(a.z, b.z, h + .2f + rz, lo, hi))
            return true;
        lo = t0;
        hi = t1;
        if (slab(a.y, b.y, w + ry, lo, hi) && slab(a.z - z, b.z - z, .1f + rz, lo, hi))
            return true;
    }
    return false;
}

// One thread per environment. The old and new attitudes bound each swept ellipsoid.
__global__ void eventsKernel(const float3* p0, const Rotation* r0, const float3* p1, const Rotation* r1,
                             const Gate* gates, const int* target, int batch, float3 radii, float w, float h,
                             int* events) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch)
        return;
    const auto* scene = gates + b * visible;
    const auto goal = scene[target[b]];
    // A collision takes precedence over crossing the target plane in the same tick.
    if (p0[b].z <= support(r0[b], goal, radii).z || p1[b].z <= support(r1[b], goal, radii).z) {
        events[b] = -1;
        return;
    }
    for (int k = 0; k < visible; k++) {
        if (contact(scene[k], p0[b], p1[b], r0[b], r1[b], radii, w, h)) {
            events[b] = -1;
            return;
        }
    }
    auto a = goal.local(p0[b]), q = goal.local(p1[b]);
    int result = 0;
    if (a.x < 0 && q.x >= 0) {
        float t = -a.x / (q.x - a.x);
        bool inside = fabsf(a.y + t * (q.y - a.y)) < w && fabsf(a.z + t * (q.z - a.z)) < h;
        result = inside ? 1 : -2;
    }
    events[b] = result;
}
} // namespace fpv_batch
using namespace fpv_batch;

extern "C" int render_depth(const float3* p, const Rotation* r, const Gate* gates, const float3* rays,
                            int batch, int pixels, int samples, float w, float h, float* out,
                            cudaStream_t stream) {
    depthKernel<<<dim3((pixels + 127) / 128, batch), 128, 0, stream>>>(p, r, gates, rays, pixels, samples, w,
                                                                       h, out);
    return cudaGetLastError();
}
extern "C" int classify_step(const float3* p0, const Rotation* r0, const float3* p1, const Rotation* r1,
                             const Gate* gates, const int* target, int batch, float rx, float ry, float rz,
                             float w, float h, int* out, cudaStream_t stream) {
    eventsKernel<<<(batch + 127) / 128, 128, 0, stream>>>(p0, r0, p1, r1, gates, target, batch, {rx, ry, rz},
                                                          w, h, out);
    return cudaGetLastError();
}
