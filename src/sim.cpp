// CTBR forward equations adapted from UniGapNav, csrc/dynamics_ctbr_kernel.cu.
// See LICENSE-UniGapNav. Single vehicle, no training noise or gradient storage.
#include "sim.hpp"
#include <random>
#include <stdexcept>

void Body::rotate(const Dynamics& d, const V& w, double h) {
    double aw = std::exp(-h / d.tauRate);
    omega = aw * omega + (1 - aw) * w;
    V r = omega * h;
    double t2 = r.squaredNorm(), t = std::sqrt(t2);
    double A = t > 1e-6 ? std::sin(t) / t : 1 - t2 / 6 + t2 * t2 / 120;
    double B = t > 1e-6 ? (1 - std::cos(t)) / t2 : 0.5 - t2 / 24 + t2 * t2 / 720;
    M K;
    K << 0, -r.z(), r.y(), r.z(), 0, -r.x(), -r.y(), r.x(), 0;
    R = R * (M::Identity() + A * K + B * K * K);
}

void Body::advance(const Dynamics& d, double cmd, const V& w, double h) {
    rotate(d, w, h);
    double ac = std::exp(-h / d.tauThrust);
    thrust = ac * thrust + (1 - ac) * cmd;
    V next = (thrust / d.mass) * R.col(2) - g * V::UnitZ() - d.drag * (v - d.wind);
    p += v * h + 0.5 * a * h * h;
    v += 0.5 * (a + next) * h;
    a = next;
}

double Rate::apply(double x) const {
    double x2 = x * x;
    return x * (center + (maximum - center) * std::abs(x) * (1 - expo + expo * x2 * x2));
}
double Axis::normalize(double raw, double deadband) const {
    double x = std::clamp((raw - mid) / (raw > mid ? high - mid : mid - low), -1., 1.);
    double y = std::max(0., std::abs(x) - deadband) / (1 - deadband);
    return std::copysign(y, invert ? -x : x);
}
double throttleCurve(double x, double expo) {
    double s = 2 * x - 1;
    return x + 0.5 * expo * (s * s * s - s);
}

Course generate(const Generator& cfg, unsigned seed) {
    std::mt19937 rng(seed);
    auto noise = [&]() { return 2. * rng() / rng.max() - 1; };
    Course c{{0, 0, cfg.height / 2 + 0.5}, 0, 0.20, {}, seed, true};
    double y = 0;
    for (int i = 0; i < cfg.count; i++) {
        if (i)
            y += noise() * cfg.lateral;
        c.gates.push_back(
            {{6.4 + i * cfg.spacing, y, c.spawn.z() + (i ? 0.35 * noise() : 0)}, 0, cfg.width, cfg.height});
    }
    for (int i = 1; i < cfg.count; i++) {
        V delta = c.gates[std::min(i + 1, cfg.count - 1)].center - c.gates[i - 1].center;
        c.gates[i].yaw = std::atan2(delta.y(), delta.x());
    }
    return c;
}

// Keep one future lateral offset so a gate's orientation is final when it first appears.
void Endless::append(Course& course) {
    const V& prev = course.gates.back().center;
    double dy = lateralStep;
    double z = cfg.height / 2 + .5 + .35 * noise();
    lateralStep = noise() * cfg.lateral;
    course.gates.push_back({{prev.x() + cfg.spacing, prev.y() + dy, z},
                            std::atan2(dy + lateralStep, 2 * cfg.spacing),
                            cfg.width,
                            cfg.height});
}
void Endless::begin(Course& course) {
    rng.seed(seed);
    lateralStep = noise() * cfg.lateral;
    course = {{0, 0, cfg.height / 2 + .5}, 0, .2, {}, seed, true};
    course.gates.reserve(window);
    course.gates.push_back({{6.4, 0, course.spawn.z()}, 0, cfg.width, cfg.height});
    while (course.gates.size() < window)
        append(course);
}
void Endless::advance(Course& course, Body& body) {
    // The removed gate remains the anchor of the first painted ground segment.
    course.spawn = course.gates.front().center;
    course.gates.erase(course.gates.begin());
    append(course);
    // Shift by multiples of the 10 m grid to keep GPU float coordinates small.
    V shift(10 * std::round(body.p.x() / 10), 10 * std::round(body.p.y() / 10), 0);
    body.p -= shift;
    course.spawn -= shift;
    for (auto& gate : course.gates)
        gate.center -= shift;
}

// Ellipsoid support along each local axis. Sweep the centre against the
// expanded bars, conservatively including corners and both endpoint poses.
static V support(const M& rotation, const V& radii) {
    return (rotation * radii.asDiagonal()).rowwise().norm();
}
static bool sweep(V p, V delta, V extent) {
    double enter = 0, leave = 1;
    for (int k = 0; k < 3; k++) {
        if (std::abs(delta[k]) < 1e-12) {
            if (std::abs(p[k]) > extent[k])
                return false;
        } else {
            double a = (-extent[k] - p[k]) / delta[k], b = (extent[k] - p[k]) / delta[k];
            enter = std::max(enter, std::min(a, b));
            leave = std::min(leave, std::max(a, b));
            if (enter > leave)
                return false;
        }
    }
    return true;
}
bool collision(const Course& c, const Body& a, const Body& b, V radii) {
    if (a.p.z() <= support(a.R, radii).z() || b.p.z() <= support(b.R, radii).z())
        return true;
    V delta = b.p - a.p;
    for (auto& gate : c.gates) {
        double w = gate.width / 2, h = gate.height / 2, t = c.bar / 2;
        double reach = w + h + 2 * c.bar + radii.maxCoeff() + delta.norm();
        if ((a.p - gate.center).squaredNorm() > reach * reach)
            continue;
        M local = gate.basis().transpose();
        V p = local * (a.p - gate.center), v = local * delta;
        V r = support(local * a.R, radii).cwiseMax(support(local * b.R, radii));
        for (double side : {-1., 1.}) {
            if (sweep(p - V(0, side * (w + t), 0), v, r + V(t, t, h + c.bar)) ||
                sweep(p - V(0, 0, side * (h + t)), v, r + V(t, w, t)))
                return true;
        }
    }
    return false;
}
bool crossed(const Gate& gate, V start, V end, double* fraction) {
    M local = gate.basis().transpose();
    V p = local * (start - gate.center), q = local * (end - gate.center);
    if (p.x() >= 0 || q.x() < 0)
        return false;
    double t = -p.x() / (q.x() - p.x());
    if (fraction)
        *fraction = t;
    V hit = p + (q - p) * t;
    return std::abs(hit.y()) < gate.width / 2 && std::abs(hit.z()) < gate.height / 2;
}
double Race::progressMeters() const {
    if (passed >= int(course.gates.size()))
        return completedMeters;
    // Project onto the current leg only. Flying off course cannot skip a gate.
    const V leg = course.gates[passed].center - segmentStart();
    const double length = leg.norm();
    const double along = (body.p - segmentStart()).dot(leg) / std::max(length, 1e-9);
    return completedMeters + std::clamp(along, 0., length);
}
std::optional<double> Race::gateTime(uint64_t number) const {
    const auto n = gatesCleared();
    if (!number || number > n || n - number >= splits.size())
        return {};
    return splits[splits.size() - 1 - (n - number)];
}
void Race::resolveChase(const Race& rival) {
    if (chase != Chase::Active)
        return;
    if (phase == Phase::Crashed) {
        chase = Chase::Collision;
        return;
    }
    if (phase != Phase::Flying)
        return;
    // Both pilots have now advanced to the same frame. A tie on the last frame counts.
    if (ticks <= chaseLimit && score >= rival.score && progressMeters() >= rival.progressMeters())
        chase = Chase::Caught;
    else if (ticks >= chaseLimit)
        chase = Chase::Timeout;
    else
        return;
    phase = Phase::Finished;
}
bool Race::settle() {
    if (!endless || chasing() || !ticks || recorded)
        return false;
    recorded = true;
    newBest = score > scores.best;
    scores.last = score;
    scores.best = std::max(scores.best, score);
    return true;
}
void Race::reset(const Dynamics& d, int headStart) {
    if (headStart && !endless)
        throw std::logic_error("A head start requires an endless track");
    if (chasing())
        chase = Chase::Active;
    if (endless)
        endless->begin(course);
    worldOrigin.setZero();
    completedMeters = 0;
    splits.clear();
    score = 0;
    recorded = newBest = false;
    body = Body{};
    body.p = course.spawn;
    body.R = Eigen::AngleAxisd(course.yaw, V::UnitZ());
    body.thrust = g * d.mass;
    passed = ticks = 0;
    phase = Phase::OnPad;
    lowSeen = false;
    // Advance the real seeded window, without inventing crossing times or flight history.
    for (int i = 0; i < headStart; ++i) {
        body.p = course.gates[passed].center;
        advanceGate();
    }
    if (headStart) {
        // Match the network's normal launch view, keeping clear of the previous gate.
        body.p = course.gates[passed].center;
        body.p.x() -= std::min(6.4, .6 * endless->cfg.spacing);
    }
    if (collision(course, body, body, d.radii))
        throw std::runtime_error("Spawn intersects ground or gate");
}
void Race::interrupt() {
    if (phase == Phase::Flying)
        phase = Phase::Paused;
    // A different controller or axis mapping must provide its own low sample.
    if (phase == Phase::OnPad) {
        lowSeen = false;
        body.omega.setZero();
    }
}
void Race::frame(const Settings& cfg, Sticks sticks) {
    if (phase != Phase::Flying && phase != Phase::OnPad)
        return;
    // FLU body: positive pitch points the nose down, positive yaw turns left.
    V cmd(cfg.rates[0].apply(sticks.roll), cfg.rates[1].apply(sticks.pitch), -cfg.rates[2].apply(sticks.yaw));
    if (phase == Phase::OnPad) {
        if (sticks.throttle <= lowThrottle)
            lowSeen = true;
        if (!lowSeen || sticks.throttle < releaseThrottle(cfg.model)) {
            // The pad constrains translation only. Keep the flight rate response and
            // attitude, with no accumulated velocity, acceleration or race time.
            for (int i = 0; i < steps; i++)
                body.rotate(cfg.model, cmd * rad, dt);
            return;
        }
        lowSeen = false;
        phase = Phase::Flying;
    }
    for (int i = 0; i < steps && phase == Phase::Flying; i++)
        integrate(cfg.model, sticks.throttle * cfg.model.maxThrust, cmd * rad, 1);
}

V Race::advanceGate() {
    completedMeters += (course.gates[passed].center - segmentStart()).norm();
    ++passed;
    if (!endless)
        return V::Zero();
    ++score;
    if (passed <= Endless::behind)
        return V::Zero();
    const V oldPosition = body.p;
    endless->advance(course, body);
    --passed;
    worldOrigin += oldPosition - body.p;
    return body.p - oldPosition;
}

V Race::integrate(const Dynamics& model, double thrust, const V& rates, int tickCount) {
    Body last = body;
    body.advance(model, thrust, rates, dt * tickCount);
    ticks += tickCount;
    if (collision(course, last, body, model.radii)) {
        phase = Phase::Crashed;
        return V::Zero();
    }
    double fraction;
    if (passed < int(course.gates.size()) && crossed(course.gates[passed], last.p, body.p, &fraction)) {
        // Record before the endless window advances and changes both local origins.
        splits.push_back((ticks - tickCount + fraction * tickCount) * dt);
        if (splits.size() > 1024)
            splits.pop_front();
        const V shift = advanceGate();
        if (endless)
            return shift;
    }
    if (!endless && passed == int(course.gates.size())) {
        const Gate& lastGate = course.gates.back();
        if (lastGate.basis().col(0).dot(body.p - lastGate.center) > course.bar / 2 + model.radii.maxCoeff())
            phase = Phase::Finished;
    }
    return V::Zero();
}
