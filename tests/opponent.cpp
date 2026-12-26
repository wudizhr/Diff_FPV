#include "spectator.hpp"
#include <iostream>
#include <stdexcept>

#define CHECK(condition)                                                                                     \
    do {                                                                                                     \
        if (!(condition))                                                                                    \
            throw std::runtime_error(#condition);                                                            \
    } while (false)

int main(int argc, char** argv) {
    try {
        CHECK(argc == 4);
        auto cfg = loadSettings(argv[1]);
        Race player;
        player.course = loadCourse(argv[2]);
        player.reset(cfg.model);
        Spectator rival(cfg, argv[3], player);
        CHECK(rival.obs.targetSpeed == 10.f);
        CHECK(!rival.race.endless && rival.race.course.gates.size() == player.course.gates.size());
        CHECK(rival.race.body.p == player.body.p);
        CHECK(rival.race.phase == Phase::OnPad);
        rival.adjustSpeed(-20);
        CHECK(rival.obs.targetSpeed == 4.f);
        rival.adjustSpeed(20);
        CHECK(rival.obs.targetSpeed == 10.f);
        rival.adjustSpeed(-3);
        player.frame(cfg, {});
        rival.follow(player);
        CHECK(!rival.race.ticks);
        player.frame(cfg, {0, 0, releaseThrottle(cfg.model), 0});
        rival.follow(player);
        CHECK(rival.race.ticks == steps);
        player.interrupt();
        rival.follow(player);
        CHECK(rival.race.ticks == steps);
        player.phase = Phase::Flying;
        for (int i = 0; i < 1800 && rival.race.phase == Phase::Flying; ++i) {
            player.frame(cfg, {0, 0, hover(cfg.model), 0});
            rival.follow(player);
        }
        std::cout << "Sprint gates " << rival.race.passed << " phase " << int(rival.race.phase) << "\n";
        CHECK(rival.race.passed > 0);
        CHECK(rival.race.phase == Phase::Crashed || rival.race.phase == Phase::Finished);
        auto stopped = rival.race.ticks;
        rival.follow(player);
        CHECK(rival.race.ticks == stopped);
        player.course = generate(cfg.generator, 837);
        player.reset(cfg.model);
        rival.resetForRace(player);
        CHECK(!rival.race.ticks && rival.race.passed == 0 && rival.race.course.seed == 837);
        CHECK(rival.obs.targetSpeed == 7.f);
        player.endless.emplace(cfg.generator, 2153673969u);
        player.reset(cfg.model);
        rival.resetForRace(player);
        const auto expected = player.course.gates[9].center;
        player.frame(cfg, {});
        for (int i = 0; i < 1600 && rival.race.score < 9; ++i) {
            player.frame(cfg, {0, 0, hover(cfg.model), 0});
            rival.follow(player);
        }
        CHECK(rival.race.score == 9 && player.score == 0);
        CHECK(!player.gateTime(1) && rival.race.gateTime(1) && rival.race.gateTime(9));
        CHECK(rival.race.progressMeters() > player.progressMeters() + 8 * cfg.generator.spacing);
        CHECK(rival.trail.back() == rival.race.body.p);
        CHECK((rival.race.worldOrigin + rival.race.course.gates[rival.race.passed].center - expected).norm() <
              1e-6);
        CHECK(rival.race.ticks == player.ticks);
        CHECK(!player.recorded && !rival.race.recorded);
        player.reset(cfg.model);
        rival.resetForRace(player);
        CHECK(rival.race.worldOrigin.isZero() && rival.race.body.p == player.body.p);
        CHECK(!rival.race.score && !rival.race.ticks);
        CHECK(rival.trail.size() == 1 && !rival.race.gateTime(1) && rival.race.progressMeters() == 0);
        player.chase = Chase::Active;
        player.reset(cfg.model);
        rival.resetForRace(player);
        const V start = rival.race.worldPosition();
        CHECK(rival.race.score == 30 && !rival.race.gateTime(30) && rival.race.ticks == 0);
        CHECK(rival.race.phase == Phase::OnPad && rival.trail.size() == 1);
        player.frame(cfg, {});
        rival.follow(player);
        CHECK(!rival.race.ticks && rival.race.worldPosition() == start);
        for (int i = 0; i < 10 * fps; ++i) {
            player.frame(cfg, {0, 0, hover(cfg.model), 0});
            rival.follow(player);
        }
        CHECK(rival.race.score > 30 && !rival.race.gateTime(30) && rival.race.gateTime(31));
        CHECK(rival.race.phase == Phase::Flying && rival.race.ticks == player.ticks);
        player.reset(cfg.model);
        rival.resetForRace(player);
        CHECK(rival.race.worldPosition() == start && rival.race.score == 30);
        std::cout << "Opponent OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
