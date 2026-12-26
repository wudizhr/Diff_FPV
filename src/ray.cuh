#pragma once
#include "camera.hpp"
#include <cuda_runtime.h>

namespace fpv_ray {
__device__ inline float inv(float v) {
    return 1.f / (fabsf(v) < 1e-9f ? copysignf(1e-9f, v) : v);
}

// Intersect the extruded frame as an outer box minus an open inner tunnel.
// A ray entering the opening can also hit an interior side before it exits.
__device__ inline float intersect(const Frame& f, float b, View v, float3 d, float best, float& y, float& z,
                                  float& shade) {
    float px = v.p[0] - f.x, py = v.p[1] - f.y;
    float x0 = px * f.cosYaw + py * f.sinYaw;
    float dx = d.x * f.cosYaw + d.y * f.sinYaw;
    float ix = inv(dx), xt = -x0 * ix, wx = fabsf(ix) * b * .5f;
    if (xt + wx < .005f || xt - wx > best)
        return best;
    float y0 = py * f.cosYaw - px * f.sinYaw, z0 = v.p[2] - f.z;
    float dy = d.y * f.cosYaw - d.x * f.sinYaw;
    float iy = inv(dy), iz = inv(d.z);
    float yt = -y0 * iy, zt = -z0 * iz, wy = fabsf(iy) * (f.halfW + b), wz = fabsf(iz) * (f.halfH + b);
    float near = fmaxf(xt - wx, fmaxf(yt - wy, zt - wz)), far = fminf(xt + wx, fminf(yt + wy, zt + wz));
    float t = fmaxf(.005f, near);
    if (t > far || t >= best)
        return best;
    float hy = y0 + t * dy, hz = z0 + t * d.z;
    bool inner = fabsf(hy) < f.halfW && fabsf(hz) < f.halfH;
    if (inner) {
        t = fminf(yt + fabsf(iy) * f.halfW, zt + fabsf(iz) * f.halfH);
        if (t > far || t >= best)
            return best;
    }
    if (t >= .005f) {
        y = y0 + t * dy;
        z = z0 + t * d.z;
        shade = inner ? .48f : (near == xt - wx ? 1.f : .68f);
        return t;
    }
    return best;
}

} // namespace fpv_ray
