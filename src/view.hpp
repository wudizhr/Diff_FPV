#pragma once
#include "camera.hpp"
#include "sim.hpp"

inline View viewpoint(const Race& race, const Settings& cfg) {
    View v{};
    M basis = race.body.R * Eigen::AngleAxisd(-cfg.tilt * rad, V::UnitY()).toRotationMatrix();
    for (int i = 0; i < 3; i++) {
        v.p[i] = race.body.p[i];
        v.forward[i] = basis(i, 0);
        v.right[i] = -basis(i, 1);
        v.up[i] = basis(i, 2);
    }
    v.fov = cfg.fov;
    if (race.phase == Phase::OnPad)
        v.padDrop = std::min(race.body.p.z(), cfg.model.radii.maxCoeff() + .03);
    v.target = race.passed;
    v.gray = cfg.gray;
    return v;
}
inline std::vector<Frame> geometry(const Course& c) {
    std::vector<Frame> out;
    out.reserve(c.gates.size());
    V prev = c.spawn;
    for (auto& g : c.gates) {
        V d = g.center - prev;
        double len = std::max(1e-6, std::hypot(d.x(), d.y()));
        out.push_back({float(g.center.x()), float(g.center.y()), float(g.center.z()), float(cos(g.yaw)),
                       float(sin(g.yaw)), float(g.width / 2), float(g.height / 2), float(prev.x()),
                       float(prev.y()), float(d.x() / len), float(d.y() / len), float(len)});
        prev = g.center;
    }
    return out;
}

// Express the player's camera rays in the rival's body frame. Each endless
// course can have a different local origin after passing several gates.
inline View opponentView(View camera, const Race& player, const Race& rival) {
    const M rotation = rival.body.R.transpose();
    using Vector = Eigen::Map<Eigen::Vector3f>;
    Vector(camera.p) = (rotation * (player.worldPosition() - rival.worldPosition())).cast<float>();
    for (float* axis : {camera.forward, camera.right, camera.up}) {
        Vector vector(axis);
        vector = rotation.cast<float>() * vector;
    }
    return camera;
}

// Sample the last two seconds of the rival's 60 Hz history in its local frame.
inline Trail projectTrail(const View& view, int w, int h, const Race& player, const Race& rival,
                          const std::deque<V>& history) {
    constexpr int duration = 2 * fps, stride = (duration + Trail::capacity - 1) / Trail::capacity;
    constexpr float nearZ = .45f, margin = 10.f;
    Trail trail{};
    const auto lag = (std::max(player.ticks, rival.ticks) - rival.ticks) / steps;
    if (lag >= duration || history.size() < 2)
        return trail;
    trail.left = w;
    trail.top = h;
    const V offset = rival.worldOrigin - player.worldPosition();
    const float focal = w * .5f / std::tan(view.fov * rad * .5);
    using Vec = Eigen::Vector3f;
    Eigen::Map<const Vec> right(view.right), up(view.up), forward(view.forward);
    auto project = [&](const Vec& p, float alpha) {
        float invZ = 1.f / forward.dot(p);
        return Trail::Point{w * .5f + focal * right.dot(p) * invZ, h * .5f - focal * up.dot(p) * invZ, invZ,
                            alpha};
    };
    const int last = std::min<int>(history.size() - 1, duration - lag);
    Vec head = (history.back() + offset).cast<float>();
    for (int age = 0; age < last; age += stride) {
        int next = std::min(age + stride, last);
        Vec a = head, b = (history[history.size() - 1 - next] + offset).cast<float>();
        head = b;
        float za = forward.dot(a), zb = forward.dot(b);
        if (std::max(za, zb) < nearZ || std::min(za, zb) > 100.f)
            continue;
        if (za < nearZ)
            a += (b - a) * ((nearZ - za) / (zb - za));
        if (zb < nearZ)
            b += (a - b) * ((nearZ - zb) / (za - zb));
        auto from = project(a, 1.f - float(age + lag) / duration);
        auto to = project(b, 1.f - float(next + lag) / duration);
        float left = std::min(from.x, to.x) - margin, rightEdge = std::max(from.x, to.x) + margin;
        float top = std::min(from.y, to.y) - margin, bottom = std::max(from.y, to.y) + margin;
        if (rightEdge <= 0 || left >= w || bottom <= 0 || top >= h)
            continue;
        trail.segments[trail.count++] = {from, to};
        trail.left = std::min(trail.left, int(std::max(0.f, left)));
        trail.top = std::min(trail.top, int(std::max(0.f, top)));
        trail.right = std::max(trail.right, int(std::ceil(std::min(float(w), rightEdge))));
        trail.bottom = std::max(trail.bottom, int(std::ceil(std::min(float(h), bottom))));
    }
    return trail;
}
