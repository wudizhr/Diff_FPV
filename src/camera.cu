#include "camera.hpp"
#include "ray.cuh"
#include <cmath>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
__device__ float sat(float x) {
    return __saturatef(x);
}
__device__ float3 rgb(float r, float g, float b) {
    return make_float3(r, g, b);
}
__device__ float3 mix(float3 a, float3 b, float t) {
    t = sat(t);
    return rgb(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
__device__ uint32_t pack(float3 c) {
    return 0xff000000u | (uint32_t(c.x) << 16) | (uint32_t(c.y) << 8) | uint32_t(c.z);
}
__device__ float stripe(float x) {
    return fabsf(x - rintf(x));
}
// Decorative far skyline has no geometry. Infinity is retained in the depth buffer.
__device__ float3 skyline(float3 d) {
    float a = atan2f(d.y, d.x);
    float e = d.z * rsqrtf(d.x * d.x + d.y * d.y + 1e-12f);
    float3 sky = mix(rgb(173, 210, 232), rgb(14, 31, 64), 1 - expf(-3.1f * fmaxf(e, 0.f)));
    float light = (a + .64f) * (a + .64f) + (e - .345f) * (e - .345f);
    sky = mix(sky, rgb(238, 253, 255), .36f * expf(-10 * light) + sat((.0064f - light) * 1900));
    float fine = .012f * sinf(53 * a) + .006f * sinf(125 * a) + .003f * sinf(274 * a);
    float peaks = .105f + .055f * sinf(6 * a + 1) + .040f * sinf(13 * a) + .02f * sinf(22 * a) + fine;
    if (e < peaks)
        sky = mix(rgb(93, 139, 177), rgb(206, 228, 244), sat((peaks - e) * 1.9f) + .18f);
    if (e < .052f + .036f * sinf(9 * a - 1) + .022f * sinf(18 * a) + fine * .6f)
        sky = mix(rgb(58, 97, 135), rgb(146, 181, 209), 1 - e * 7);
    return sky;
}
__device__ float3 floorColor(float x, float y, float t, float focal, const Frame* gates, int count,
                             int target) {
    float dist = rsqrtf(1.f + t * t * .028f);
    float3 color = mix(rgb(51, 86, 119), rgb(17, 34, 54), dist);
    float pixel = fmaxf(.001f, t / focal);
    float grid = fminf(stripe(x * .5f), stripe(y * .5f)) * 2;
    float major = fminf(stripe(x * .1f), stripe(y * .1f)) * 10;
    float line = sat((.012f - grid) / pixel + .5f) * .19f + sat((.024f - major) / pixel + .5f) * .14f;
    color = mix(color, rgb(114, 189, 217), line * sat(25.f / t));
    float path = 0, edge = 0;
    if (t < 110.f)
        for (int i = 0; i < count; i++) {
            const Frame& f = gates[i];
            float rx = x - f.fromX, ry = y - f.fromY;
            float s = rx * f.dx + ry * f.dy, l = fabsf(ry * f.dx - rx * f.dy);
            if (s < 0 || s > f.length || l > 2.3f)
                continue;
            float strength = i == target ? 1.f : (i < target ? .24f : .60f);
            edge = fmaxf(edge, strength * sat((.028f - fabsf(l - 1.78f)) / pixel + .5f));
            float chevron = fabsf(remainderf(s + .72f * l + .8f, 3.5f));
            if (l < .53f)
                path = fmaxf(path, strength * sat((.11f - chevron) / pixel + .5f));
        }
    color = mix(color, rgb(76, 226, 227), edge * .53f + path * .85f);
    return mix(color, rgb(135, 176, 205), sat(t / 145.f));
}
__device__ float3 sampleRay(float u, float b, float focal, View v, const Frame* gates, int count, float bar,
                            float& zDepth) {
    // Unnormalised ray has optical-axis component 1, so t is metric Z depth.
    float3 d = rgb(v.forward[0] + u * v.right[0] + b * v.up[0], v.forward[1] + u * v.right[1] + b * v.up[1],
                   v.forward[2] + u * v.right[2] + b * v.up[2]);
    float t = d.z < 0 ? -v.p[2] / d.z : CUDART_INF_F;
    int hit = -1;
    float gy = 0, gz = 0, shade = 1;
    for (int i = 0; i < count; i++) {
        float near = fpv_ray::intersect(gates[i], bar, v, d, t, gy, gz, shade);
        if (near < t) {
            t = near;
            hit = i;
        }
    }
    // The virtual pad is centred below the fixed camera. It disappears on release.
    bool onPad = false;
    float px = 0, py = 0;
    if (v.padDrop > 0 && d.z < 0) {
        float plane = -v.padDrop / d.z;
        float radius = 1.6f * v.padDrop;
        px = d.x * plane / radius;
        py = d.y * plane / radius;
        onPad = plane <= t && px * px + py * py <= 1.f;
        if (onPad)
            t = plane;
    }
    zDepth = t;
    float intensity = 1.f / (1.f + t * .115f);
    float3 color;
    if (v.gray) {
        float gray = 255 * intensity;
        color = rgb(gray, gray, gray);
    } else if (onPad) {
        float r2 = px * px + py * py;
        bool h =
            (fabsf(px) < .44f && fabsf(fabsf(py) - .26f) < .065f) || (fabsf(px) < .065f && fabsf(py) < .26f);
        color = h ? rgb(230, 249, 255) : (r2 > .73f && r2 < .87f ? rgb(34, 251, 220) : rgb(28, 57, 77));
    } else if (hit >= 0) {
        const Frame& f = gates[hit];
        float a = fabsf(gy) - f.halfW, c = fabsf(gz) - f.halfH;
        float rim = fmaxf(a, c) / bar;
        bool active = hit == v.target;
        float3 accent = active ? rgb(34, 251, 220) : rgb(106, 178, 220);
        float3 white = rgb(230, 249, 255);
        bool vertical = a > c;
        float along = vertical ? fabsf(gz) : fabsf(gy);
        float end = (vertical ? f.halfH : f.halfW) - along;
        bool band = end < .31f || (end > .40f && end < .51f);
        if (vertical && fabsf(gz) < .40f)
            band = stripe((gz + rim * .16f) * 4) < .25f;
        float3 paint = (rim < .18f || band) ? accent : white;
        if (rim > .83f || (rim > .23f && rim < .31f))
            paint = rgb(25, 54, 78);
        color = mix(rgb(17, 44, 72), paint, shade * (active ? 1.f : .19f + 1.48f * intensity));
    } else if (t < 180.f)
        color = floorColor(v.p[0] + d.x * t, v.p[1] + d.y * t, t, focal, gates, count, v.target);
    else
        color = skyline(d);
    return color;
}

__global__ void pinhole(uint32_t* rgba, float* depth, int w, int h, View v, float focal, const Frame* gates,
                        int count, float bar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    float u = (x + .5f - w * .5f) / focal, b = (h * .5f - y - .5f) / focal;
    int index = y * w + x;
    float z;
    float3 color = sampleRay(u, b, focal, v, gates, count, bar, z);
    depth[index] = z;
    // Filter the display only. Keep metric depth exactly at the pixel centre.
    if (!v.gray && w <= 1280 && count <= 20) {
        for (int sx = -1; sx <= 1; sx += 2)
            for (int sy = -1; sy <= 1; sy += 2) {
                float3 tap =
                    sampleRay(u + .32f * sx / focal, b + .32f * sy / focal, focal, v, gates, count, bar, z);
                color.x += tap.x;
                color.y += tap.y;
                color.z += tap.z;
            }
        color = rgb(color.x * .2f, color.y * .2f, color.z * .2f);
    }
    rgba[index] = pack(color);
}
// Restrict the overlay to the projected bounds. Blend the strongest sample
// once per pixel, so joins and overlapping segments do not flare up.
__global__ void ghostTrail(uint32_t* pixels, const float* depth, int w, const Trail trail) {
    int x = trail.left + blockIdx.x * blockDim.x + threadIdx.x;
    int y = trail.top + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= trail.right || y >= trail.bottom)
        return;
    int i = y * w + x;
    float intensity = 0;
    for (int j = 0; j < trail.count; ++j) {
        const auto& a = trail.segments[j].a;
        const auto& b = trail.segments[j].b;
        float dx = b.x - a.x, dy = b.y - a.y;
        float u = x + .5f - a.x, v = y + .5f - a.y;
        float t = sat((u * dx + v * dy) / fmaxf(.0001f, dx * dx + dy * dy));
        float invZ = a.invZ + t * (b.invZ - a.invZ);
        if (invZ * depth[i] <= 1.f)
            continue;
        u -= t * dx;
        v -= t * dy;
        float alpha = a.opacity + t * (b.opacity - a.opacity);
        float radius = (.6f + 1.5f * alpha) * fminf(1.4f, .65f + 2.f * invZ);
        float r = sqrtf(u * u + v * v) / radius;
        float glow = .72f * sat(1.45f - r) + .28f * sat(1.f - r * .33f);
        intensity = fmaxf(intensity, glow * alpha * sat(2.f - invZ));
    }
    if (intensity > 0) {
        auto pixel = pixels[i];
        float3 bg = rgb((pixel >> 16) & 255, (pixel >> 8) & 255, pixel & 255);
        float3 amber = mix(rgb(255, 96, 16), rgb(255, 223, 135), (intensity - .63f) * 3.f);
        pixels[i] = pack(mix(bg, amber, intensity));
    }
}
// Overlay a ghost quad after the scene pass. It respects scene occlusion
// without entering the sensor depth buffer or the physical collision model.
__device__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ float ellipsoid(float3 o, float3 d, float3 center, float3 radii) {
    float3 a = rgb((o.x - center.x) / radii.x, (o.y - center.y) / radii.y, (o.z - center.z) / radii.z);
    float3 b = rgb(d.x / radii.x, d.y / radii.y, d.z / radii.z);
    float k = dot3(b, b), proj = -dot3(a, b);
    float discriminant = proj * proj - k * (dot3(a, a) - 1);
    if (proj <= 0 || discriminant < 0)
        return CUDART_INF_F;
    return (proj - sqrtf(discriminant)) / k;
}
__global__ void ghostQuad(uint32_t* pixels, const float* depth, int w, int h, View v, float focal) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float u = (x + .5f - w * .5f) / focal, b = (h * .5f - y - .5f) / focal;
    const float3 o = rgb(v.p[0], v.p[1], v.p[2]);
    const float3 d =
        rgb(v.forward[0] + u * v.right[0] + b * v.up[0], v.forward[1] + u * v.right[1] + b * v.up[1],
            v.forward[2] + u * v.right[2] + b * v.up[2]);
    // Only shade the small part of the screen intersecting the vehicle.
    const float t = -dot3(o, d) / dot3(d, d);
    float3 closest = rgb(o.x + t * d.x, o.y + t * d.y, o.z + t * d.z);
    if (t <= 0 || dot3(closest, closest) > .22f * .22f)
        return;
    int i = y * w + x;
    float hit = depth[i];
    float3 paint = rgb(0, 0, 0);
    const float3 amber = rgb(255, 141, 52), carbon = rgb(28, 34, 49), led = rgb(255, 239, 162);
    auto part = [&](float3 center, float3 radii, float3 color) {
        float z = ellipsoid(o, d, center, radii);
        if (z < hit) {
            hit = z;
            float3 n = rgb((o.x + z * d.x - center.x) / (radii.x * radii.x),
                           (o.y + z * d.y - center.y) / (radii.y * radii.y),
                           (o.z + z * d.z - center.z) / (radii.z * radii.z));
            const float light = sat(dot3(n, rgb(-.5f, .25f, .82f)) * rsqrtf(dot3(n, n)));
            paint = mix(rgb(color.x * .58f, color.y * .58f, color.z * .58f), color, light);
            paint = mix(paint, rgb(255, 244, 212), .42f * powf(light, 16.f));
        }
    };
    part(rgb(0, 0, 0), rgb(.105f, .048f, .04f), carbon);
    part(rgb(0, 0, .031f), rgb(.082f, .044f, .027f), amber);
    part(rgb(-.094f, 0, 0), rgb(.017f, .04f, .02f), carbon);
    for (int side = -1; side <= 1; side += 2) {
        part(rgb(-.109f, .018f * side, .005f), rgb(.007f, .014f, .007f), led);
        part(rgb(-.060f, .031f * side, .060f), rgb(.004f, .004f, .040f), carbon);
        part(rgb(-.060f, .031f * side, .101f), rgb(.005f, .005f, .006f), amber);
    }
    float rotor = CUDART_INF_F;
    for (int a = -1; a <= 1; a += 2) {
        for (int c = -1; c <= 1; c += 2) {
            float3 hub = rgb(.089f * a, .095f * c, 0);
            for (int j = 1; j <= 3; ++j)
                part(rgb(hub.x * j * .25f, hub.y * j * .25f, 0), rgb(.028f, .028f, .012f), carbon);
            part(hub, rgb(.022f, .022f, .025f), carbon);
            hub.z = .003f;
            part(hub, rgb(.024f, .024f, .013f), amber);
            hub.z = .021f;
            part(hub, rgb(.013f, .013f, .012f), led);
            hub.z = .026f;
            rotor = fminf(rotor, ellipsoid(o, d, hub, rgb(.068f, .068f, .004f)));
        }
    }
    if (hit == depth[i] && rotor >= hit)
        return;
    const auto pixel = pixels[i];
    float3 bg = rgb((pixel >> 16) & 255, (pixel >> 8) & 255, pixel & 255);
    if (hit == depth[i])
        paint = bg;
    if (rotor < hit)
        paint = mix(paint, amber, .32f);
    pixels[i] = pack(mix(bg, paint, sat((sqrtf(dot3(o, o)) - .45f) * 2.0f)));
}
} // namespace

Camera::Camera(int w, int h) : width(w), height(h) {
    size_t bytes = size_t(w) * h * 4;
    check(cudaMalloc(&gpu, bytes));
    check(cudaMalloc(&depth, bytes));
    check(cudaMallocHost(&host, bytes));
}
Camera::~Camera() {
    cudaFree(gpu);
    cudaFree(depth);
    cudaFree(gates);
    cudaFreeHost(host);
}
void Camera::track(const std::vector<Frame>& input, float thickness) {
    count = input.size();
    bar = thickness;
    if (count > capacity) {
        check(cudaFree(gates));
        gates = nullptr;
        check(cudaMalloc(&gates, count * sizeof(Frame)));
        capacity = count;
    }
    if (count)
        check(cudaMemcpy(gates, input.data(), count * sizeof(Frame), cudaMemcpyHostToDevice));
}
const uint32_t* Camera::render(View v, const View* opponentView, const Trail* trail) {
    float focal = .5f * width / std::tan(v.fov * .00872664626f);
    pinhole<<<dim3((width + 31) / 32, (height + 7) / 8), dim3(32, 8)>>>(gpu, depth, width, height, v, focal,
                                                                        gates, count, bar);
    check(cudaGetLastError());
    if (trail && trail->count) {
        dim3 grid((trail->right - trail->left + 31) / 32, (trail->bottom - trail->top + 7) / 8);
        ghostTrail<<<grid, dim3(32, 8)>>>(gpu, depth, width, *trail);
        check(cudaGetLastError());
    }
    if (opponentView) {
        ghostQuad<<<dim3((width + 31) / 32, (height + 7) / 8), dim3(32, 8)>>>(gpu, depth, width, height,
                                                                              *opponentView, focal);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(host, gpu, size_t(width) * height * 4, cudaMemcpyDeviceToHost));
    return host;
}
std::vector<float> Camera::readDepth() const {
    std::vector<float> out(size_t(width) * height);
    check(cudaMemcpy(out.data(), depth, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}
