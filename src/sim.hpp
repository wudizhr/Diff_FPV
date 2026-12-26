#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <string>
#include <vector>

using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
constexpr double rad = 3.141592653589793 / 180, g = 9.80665;
constexpr int fps = 60, steps = 4, maxGates = 64;
constexpr double dt = 1.0 / (fps * steps);
struct Dynamics {
    double mass, maxThrust, tauRate, tauThrust, drag;
    V wind, radii;
};
struct Body {
    V p = V::Zero(), v = V::Zero(), a = V::Zero(), omega = V::Zero();
    M R = M::Identity();
    double thrust = 0;
    void rotate(const Dynamics&, const V& rates, double h);
    void advance(const Dynamics&, double collective, const V& rates, double h = dt);
};
struct Gate {
    V center;
    double yaw, width, height;
    M basis() const { return Eigen::AngleAxisd(yaw, V::UnitZ()).toRotationMatrix(); }
};
struct Course {
    V spawn;
    double yaw, bar;
    std::vector<Gate> gates;
    unsigned seed = 0;
    bool random = false;
};
struct Generator {
    int count;
    double spacing, lateral, width, height;
};
Course generate(const Generator&, unsigned seed);
Course loadCourse(const std::string&);
bool collision(const Course&, const Body& before, const Body& after, V radii);
bool crossed(const Gate&, V start, V end, double* fraction = nullptr);
struct Rate {
    double center, maximum, expo;
    double apply(double stick) const;
};
struct Axis {
    int id;
    bool invert;
    double low, mid, high;
    double normalize(double raw, double deadband) const;
};
struct Settings {
    bool chinese = false;
    int width, height;
    double fov, tilt;
    bool gray;
    std::string device;
    double deadband, throttleExpo;
    int resetButton, startButton;
    std::array<Axis, 4> axes;
    std::array<Rate, 3> rates;
    Dynamics model;
    Generator generator;
};
Settings loadSettings(const std::string&);
double loadPilotSettings(Settings&, const std::string&, std::array<float, 2>& speedRange);
void saveSettings(const Settings&, const std::string&);
struct Sticks {
    double roll = 0, pitch = 0, throttle = 0, yaw = 0;
};
inline double hover(const Dynamics& d) {
    return g * d.mass / d.maxThrust;
}
double throttleCurve(double input, double expo);
constexpr double lowThrottle = .05;
inline double releaseThrottle(const Dynamics& d) {
    return std::max(.15, hover(d));
}
enum class Phase { OnPad, Flying, Paused, Crashed, Finished };
enum class Chase { Off, Active, Caught, Timeout, Collision };
constexpr int chaseLead = 30;
constexpr uint64_t chaseLimit = 180 * fps * steps;
struct Endless {
    static constexpr int window = 16, behind = 3;
    Generator cfg;
    unsigned seed;
    std::mt19937 rng;
    double lateralStep = 0;
    Endless(const Generator& params, unsigned seed) : cfg(params), seed(seed) {}
    void begin(Course&);
    void advance(Course&, Body&);

  private:
    double noise() { return 2. * rng() / rng.max() - 1; }
    void append(Course&);
};

struct Scores {
    uint64_t last = 0, best = 0;
};
Scores loadScores(const std::string&);
void saveScores(const Scores&, const std::string&);

struct Race {
    Course course;
    Body body;
    // Each pilot scrolls the endless course independently.
    V worldOrigin = V::Zero();
    V worldPosition() const { return worldOrigin + body.p; }
    uint64_t gatesCleared() const { return endless ? score : uint64_t(passed); }
    double progressMeters() const;
    std::optional<double> gateTime(uint64_t number) const;
    int passed = 0; // Index of the target in the currently visible gate window.
    uint64_t ticks = 0, score = 0;
    std::optional<Endless> endless;
    Scores scores;
    bool recorded = false, newBest = false;
    bool settle();
    Phase phase = Phase::OnPad;
    Chase chase = Chase::Off;
    bool chasing() const { return chase != Chase::Off; }
    void resolveChase(const Race& rival);
    bool lowSeen = false;
    void interrupt();
    void reset(const Dynamics&, int headStart = 0);
    void frame(const Settings&, Sticks);
    // One held CTBR step. Returns the change of origin when the course scrolls.
    V integrate(const Dynamics&, double thrust, const V& rates, int tickCount);

  private:
    V advanceGate();
    const V& segmentStart() const { return passed ? course.gates[passed - 1].center : course.spawn; }
    double completedMeters = 0;
    std::deque<double> splits;
};
