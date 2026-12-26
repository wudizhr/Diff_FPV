#pragma once
#include <array>
#include <memory>
#include <string>

// Narrow boundary between the SDL game and the optional TorchScript module.
inline constexpr float referenceSpeed = 10.f;
struct Observation {
    static constexpr int width = 32, height = 18;
    float targetSpeed = referenceSpeed; // forward m/s
    std::array<float, 9> rotation{};
    std::array<float, 5 * 4> history{};
    std::array<float, width * height> depth{};
};
using Command = std::array<float, 4>;

struct Pilot {
    virtual ~Pilot() = default;
    virtual Command infer(Observation&) = 0;
};
using CreatePilot = Pilot* (*)(const char*);
std::unique_ptr<Pilot> loadPilot(const std::string& path);
