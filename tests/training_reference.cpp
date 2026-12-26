// Dump deterministic game data for the Python parity test. No policy involved.
#include "view.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    auto cfg = loadSettings(argv[1]);
    Race race;
    race.endless.emplace(cfg.generator, 725);
    race.reset(cfg.model);
    race.phase = Phase::Flying;
    std::cout << std::setprecision(17);
    for (const auto& gate : race.course.gates)
        std::cout << gate.center.transpose() << " " << std::cos(gate.yaw) << " " << std::sin(gate.yaw)
                  << "\n";

    Camera camera(64, 36);
    camera.track(geometry(race.course), race.course.bar);
    camera.render(viewpoint(race, cfg));
    for (float z : camera.readDepth())
        std::cout << z << " ";
    std::cout << "\n";
    auto& b = race.body;
    for (int i = 0; i < 300; i++) {
        double t = i * 1.0 / fps;
        double thrust = g * cfg.model.mass + std::sin(t);
        V rate(.25 * std::sin(2 * t), .3 * std::cos(3 * t), -.15);
        b.advance(cfg.model, thrust, rate, 1.0 / fps);
        std::cout << thrust << " " << rate.transpose() << " " << b.p.transpose() << " " << b.v.transpose()
                  << " " << b.a.transpose() << " " << b.thrust << " " << b.omega.transpose();
        for (int k = 0; k < 3; k++)
            std::cout << " " << b.R.row(k);
        std::cout << "\n";
    }
}
