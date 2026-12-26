#pragma once
#include <cstdint>
#include <vector>
struct View {
    float p[3], forward[3], right[3], up[3];
    float fov, padDrop;
    int target;
    bool gray;
};
struct Frame {
    float x, y, z, cosYaw, sinYaw, halfW, halfH;
    float fromX, fromY, dx, dy, length;
};
// Small fixed-size kernel argument, in screen pixels with reciprocal optical depth.
struct Trail {
    struct Point {
        float x, y, invZ, opacity;
    };
    struct Segment {
        Point a, b;
    };
    static constexpr int capacity = 40;
    Segment segments[capacity];
    int count, left, top, right, bottom;
};
class Camera {
    int width, height, count = 0, capacity = 0;
    float bar = 0;
    uint32_t *gpu = nullptr, *host = nullptr;
    float* depth = nullptr;
    Frame* gates = nullptr;

  public:
    Camera(int w, int h);
    ~Camera();
    Camera(const Camera&) = delete;
    void track(const std::vector<Frame>&, float thickness);
    const uint32_t* render(View, const View* opponentView = nullptr, const Trail* trail = nullptr);
    std::vector<float> readDepth() const;
};
