#include "spectator.hpp"
#include <iostream>
#include <stdexcept>

#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        if (!(cond))                                                                                         \
            throw std::runtime_error(#cond);                                                                 \
    } while (0)

int main(int argc, char** argv) {
    try {
        CHECK(argc == 3);
        auto cfg = loadSettings(argv[1]);
        constexpr unsigned seed = 2148354992u;
        Spectator ai(cfg, argv[2], seed);
        auto first = ai.command;
        const auto initial = ai.obs;
        CHECK(ai.race.phase == Phase::Flying && !ai.race.ticks && ai.trail.size() == 1);
        for (size_t i = 0; i < initial.history.size(); i++)
            CHECK(initial.history[i] == (i % 4 ? 0.f : float(ai.cfg.model.mass * g)));
        ai.togglePause();
        CHECK(ai.obs.targetSpeed == 10.f);
        CHECK(ai.cfg.tilt == 15 && ai.cfg.fov == 105);
        ai.adjustSpeed(100);
        CHECK(ai.obs.targetSpeed == 20.f && ai.command != first);
        CHECK(ai.obs.history == initial.history && !ai.race.ticks);
        ai.adjustSpeed(-100);
        CHECK(ai.obs.targetSpeed == 3.f);
        ai.adjustSpeed(7.f);
        ai.step();
        CHECK(!ai.race.ticks && ai.command == first && ai.obs.depth == initial.depth);
        ai.togglePause();

        // Exercise actual TorchScript inference, history and coordinate rebasing.
        for (int frame = 0; frame < 1200; ++frame) {
            auto command = ai.command;
            auto history = ai.obs.history;
            Body ref = ai.race.body;
            ref.advance(ai.cfg.model, command[0], V(command[1], command[2], command[3]), 1. / fps);
            ai.step();
            CHECK(ai.race.phase == Phase::Flying);
            CHECK((ref.v - ai.race.body.v).norm() < 1e-10);
            CHECK(ai.race.ticks == uint64_t(frame + 1) * steps);
            CHECK(std::equal(ai.obs.history.begin(), ai.obs.history.begin() + 16, history.begin() + 4));
            CHECK(std::equal(command.begin(), command.end(), ai.obs.history.begin() + 16));
            CHECK((ai.trail.back() - ai.race.body.p).norm() < 1e-10);
            CHECK((ai.trail.back() - ai.trail[ai.trail.size() - 2]).norm() < .25);
        }
        CHECK(ai.race.score > Endless::behind);
        CHECK(ai.trail.size() == ai.seconds * fps + 1);
        CHECK(ai.obs.depth != initial.depth);
        Camera camera(64, 36);
        camera.track(geometry(ai.race.course), ai.race.course.bar);
        camera.render(viewpoint(ai.race, ai.cfg));
        auto raw = camera.readDepth();
        for (int i = 0; i < 32 * 18; ++i) {
            int j = (i / 32) * 128 + (i % 32) * 2;
            CHECK(ai.obs.depth[i] == std::min({raw[j], raw[j + 1], raw[j + 64], raw[j + 65]}));
        }
        ai.reset(seed);
        CHECK(!ai.race.ticks && !ai.race.score && ai.trail.size() == 1);
        CHECK(ai.obs.history == initial.history && ai.obs.depth == initial.depth);
        for (int i = 0; i < 4; i++)
            CHECK(std::abs(first[i] - ai.command[i]) < 1e-4);
        std::cout << "Spectator OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
