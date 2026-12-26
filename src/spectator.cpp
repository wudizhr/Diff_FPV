#include "spectator.hpp"
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
std::unique_ptr<Pilot> loadPilot(const std::string& path) {
#ifdef PILOT_MODULE
    // Keep the Torch operator registry alive for the lifetime of the program.
    static void* library = dlopen(PILOT_MODULE, RTLD_NOW | RTLD_LOCAL);
    if (!library)
        throw std::runtime_error("Cannot load fpv_pilot. Reconfigure CMake with FPV_PYTHON.");
    auto create = reinterpret_cast<CreatePilot>(dlsym(library, "createPilot"));
    if (!create)
        throw std::runtime_error("Missing createPilot entry point");
    return std::unique_ptr<Pilot>(create(path.c_str()));
#else
    (void)path;
    throw std::runtime_error("TorchScript unavailable. Configure CMake with FPV_PYTHON.");
#endif
}

Spectator::Spectator(const Settings& settings, const std::string& model, unsigned seed, float targetSpeed)
    : cfg(settings) {
    load(model, targetSpeed);
    reset(seed);
}

Spectator::Spectator(const Settings& settings, const std::string& model, const Race& player, float speed)
    : cfg(settings) {
    load(model, speed);
    if (speedRange.front() > minRaceSpeed || speedRange.back() < maxRaceSpeed ||
        !(speed >= minRaceSpeed && speed <= maxRaceSpeed))
        throw std::runtime_error("AI opponent requires a variable-speed policy and 4–10 m/s");
    speedRange = {minRaceSpeed, maxRaceSpeed};
    resetForRace(player);
}

void Spectator::load(const std::string& model, float targetSpeed) {
    const fs::path path = model;
    if (!fs::is_regular_file(path))
        throw std::runtime_error("Missing CNN policy: " + path.string() + " (use --policy PATH/pilot.ts)");
    name = path.parent_path().filename().string();
    maxRate = loadPilotSettings(cfg, (path.parent_path() / "config.yaml").string(), speedRange);
    if (!(targetSpeed >= speedRange.front() && targetSpeed <= speedRange.back()))
        throw std::runtime_error("Target speed outside policy speed_range");
    obs.targetSpeed = targetSpeed;
    pilot = loadPilot(path.string());
}

void Spectator::adjustSpeed(float delta) {
    obs.targetSpeed = std::clamp(obs.targetSpeed + delta, speedRange.front(), speedRange.back());
    predict();
}

void Spectator::reset(unsigned seed) {
    race.endless.emplace(cfg.generator, seed);
    prepare(Phase::Flying);
}

void Spectator::resetForRace(const Race& player) {
    // Reproduce the player's actual layout, even for user-defined gate sizes.
    race.endless = player.endless;
    if (!race.endless)
        race.course = player.course;
    prepare(Phase::OnPad, player.chasing() ? chaseLead : 0);
}

void Spectator::follow(const Race& player) {
    // Both clocks use 1/240 s ticks. Only run complete elapsed AI frames,
    // including a player finish exactly on the same frame as the opponent.
    if (player.ticks < race.ticks + steps || player.phase == Phase::Paused)
        return;
    if (race.phase == Phase::OnPad)
        race.phase = Phase::Flying;
    step();
}

void Spectator::prepare(Phase phase, int headStart) {
    race.reset(cfg.model, headStart);
    // The first inference sees the view at release, without the launch pad.
    race.phase = Phase::Flying;
    missed = false;
    trail.assign(1, race.body.p);
    obs.history.fill(0);
    for (size_t i = 0; i < obs.history.size(); i += 4)
        obs.history[i] = cfg.model.mass * g;
    sensor.track(geometry(race.course), race.course.bar);
    observe();
    race.phase = phase;
}

void Spectator::observe() {
    // Bind image, pose, command and displayed trace to one instant in time.
    View view = viewpoint(race, cfg);
    view.gray = true;
    sensor.render(view);
    const auto raw = sensor.readDepth();
    constexpr int width = Observation::width;
    for (int y = 0; y < Observation::height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto p = raw.data() + y * 4 * width + x * 2;
            obs.depth[y * width + x] = std::min({p[0], p[1], p[2 * width], p[2 * width + 1]});
        }
    }
    for (int i = 0; i < 9; ++i)
        obs.rotation[i] = race.body.R(i / 3, i % 3);
    predict();
}

void Spectator::predict() {
    command = pilot->infer(obs);
    for (float x : command)
        if (!std::isfinite(x))
            throw std::runtime_error("Non-finite CTBR from pilot");
}

void Spectator::togglePause() {
    if (race.phase == Phase::Flying)
        race.interrupt();
    else if (race.phase == Phase::Paused)
        race.phase = Phase::Flying;
}

void Spectator::step() {
    if (race.phase != Phase::Flying)
        return;
    const auto passed = race.gatesCleared();
    const V before = race.body.p;
    const V shift = race.integrate(cfg.model, command[0], V(command[1], command[2], command[3]), steps);
    if (passed != race.gatesCleared()) {
        if (!shift.isZero())
            for (auto& pos : trail)
                pos += shift;
        sensor.track(geometry(race.course), race.course.bar);
    } else if (race.phase == Phase::Flying && race.passed < int(race.course.gates.size())) {
        const auto& gate = race.course.gates[race.passed];
        const V normal = gate.basis().col(0);
        missed = normal.dot(before - gate.center) < 0 && normal.dot(race.body.p - gate.center) >= 0;
        if (missed)
            race.phase = Phase::Crashed;
    }
    trail.push_back(race.body.p);
    if (trail.size() > seconds * fps + 1)
        trail.pop_front();
    std::move(obs.history.begin() + 4, obs.history.end(), obs.history.begin());
    std::copy(command.begin(), command.end(), obs.history.end() - 4);
    observe();
}
