#pragma once
#include "pilot.hpp"
#include "view.hpp"
#include <deque>

struct Spectator {
    static constexpr int seconds = 12;
    Settings cfg;
    Race race;
    std::deque<V> trail;
    Observation obs;
    Command command{};
    double maxRate = 0;
    std::array<float, 2> speedRange{};
    bool profile = false, missed = false;
    std::string name;

    Spectator(const Settings&, const std::string& model, unsigned seed, float targetSpeed = referenceSpeed);
    static constexpr float minRaceSpeed = 4, maxRaceSpeed = 10;
    Spectator(const Settings&, const std::string& model, const Race& player, float speed = referenceSpeed);
    void resetForRace(const Race& player);
    void follow(const Race& player);
    void adjustSpeed(float delta);
    void reset(unsigned seed);
    void step();
    void togglePause();

  private:
    std::unique_ptr<Pilot> pilot;
    Camera sensor{2 * Observation::width, 2 * Observation::height};
    void load(const std::string& model, float targetSpeed);
    void prepare(Phase phase, int headStart = 0);
    void observe();
    void predict();
};
