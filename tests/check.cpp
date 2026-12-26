#include "input.hpp"
#include "ui.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
namespace fs = std::filesystem;
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x))                                                                                            \
            throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + " failed: " #x);      \
    } while (0)
void near(double a, double b, double eps = 1e-9) {
    CHECK(std::abs(a - b) < eps);
}

// One double-precision reference step from UniGapNav 0028b592,
// run_ctbr_forward_cuda_kernel (dt and linear_drag are float parameters).
void referenceStep() {
    Body b;
    b.omega = {3, -2, .1};
    b.thrust = 9.9;
    b.p = {1, 2, 3};
    b.v = {4, -5, 1};
    b.a = {0, .5, .2};
    Dynamics d{1.02, 24, .035, .04, float(.275), {.3, 0, -.2}, V::Zero()};
    b.advance(d, 16, V(2, 6, -1), float(dt));
    M expected;
    expected << .99998945129112937, .000070111652993590183, -.0045926452967843465, -.00012536568908528675,
        .99992760741699727, -.012031799897078374, .0045914692539492236, .012032248737266426,
        .99991706826137061;
    near((b.R - expected).norm(), 0, 1e-12);
    near((b.omega - V(2.8877655196946042, -1.1021241575568324, -.023457928335935546)).norm(), 0, 1e-12);
    near(b.thrust, 10.503441884961362, 1e-12);
    near((b.p - V(1.0166666675359011, 1.9791710058583543, 3.0041684029952673)).norm(), 0, 1e-12);
    near((b.v - V(3.9977816816541836, -4.9963518692553892, 1.000749975139132)).norm(), 0, 1e-12);
    near((b.a - V(-1.0647927504586359, 1.2511026660861981, .15998804800847108)).norm(), 0, 1e-12);
}

void physics(const Settings& c) {
    referenceStep();
    Body b;
    b.thrust = c.model.mass * g;
    for (int i = 0; i < 2400; i++)
        b.advance(c.model, b.thrust, V::Zero());
    near(b.p.norm(), 0);
    near(b.v.norm(), 0);
    b.advance(c.model, 0, V(0, 2, 0));
    near(b.omega.y(), 2 * (1 - exp(-dt / .035)));
    near(b.thrust, g * exp(-dt / .04));
    near(b.R(0, 2), sin(b.omega.y() * dt));
    near(b.p.norm(), 0);
    near(b.v.z(), .5 * dt * (cos(b.omega.y() * dt) * b.thrust - g));
    for (int i = 0; i < 24000; i++)
        b.advance(c.model, 12, V(1, -3, 5));
    near((b.R.transpose() * b.R - M::Identity()).norm(), 0, 1e-8);
    near(b.R.determinant(), 1, 1e-8);
    Rate r = c.rates[1];
    near(r.apply(1), 670);
    near(r.apply(.5), 185);
    near(r.apply(-.5), -185);
    r.expo = 1;
    near(r.apply(.5), 35 + 600. / 64);
    near(r.apply(-1), -670);
    near(throttleCurve(.25, 1), .4375);
}

// Send bounded stick commands through the same rate and physics path as a pilot.
// A simple velocity tracker gives a repeatable full-course integration check.
void pilot(const Settings& cfg, Race& race) {
    auto stick = [&](int axis, double rate) {
        double lo = -1, hi = 1;
        for (int i = 0; i < 20; i++) {
            double x = (lo + hi) * .5;
            if (cfg.rates[axis].apply(x) * rad < rate)
                lo = x;
            else
                hi = x;
        }
        return .5 * (lo + hi);
    };
    auto& b = race.body;
    int next = std::min(race.passed, int(race.course.gates.size()) - 1);
    V goal = race.course.gates[next].center - b.p;
    double eta = std::max(.45, goal.x() / 4.);
    V velocity(4., goal.y() / eta, goal.z() / eta);
    V accel = 3. * (velocity - b.v) + cfg.model.drag * b.v + g * V::UnitZ();
    V omega = 10. * V::UnitZ().cross(b.R.transpose() * accel.normalized());
    race.frame(
        cfg, {stick(0, omega.x()), stick(1, omega.y()), std::min(1., accel.norm() / cfg.model.maxThrust), 0});
}
void launch(Race& race, const Settings& cfg) {
    CHECK(race.phase == Phase::OnPad && !race.lowSeen);
    race.frame(cfg, {});
    CHECK(race.lowSeen && race.ticks == 0);
    race.frame(cfg, {0, 0, releaseThrottle(cfg.model), 0});
    CHECK(race.phase == Phase::Flying && race.ticks == steps);
}

void launchPad(Settings cfg) {
    Race race;
    race.course = {{7, -4, 2.3}, .35, .2, {{{13, -1, 2}, 0, 3, 3}}};
    cfg.model.wind = {2, -1, 1};
    race.reset(cfg.model);
    Body free = race.body;
    const V rates(cfg.rates[0].apply(.28), cfg.rates[1].apply(-.34), -cfg.rates[2].apply(.17));
    for (int i = 0; i < 25; i++) {
        race.frame(cfg, {.28, -.34, 1, .17});
        for (int j = 0; j < steps; j++)
            free.advance(cfg.model, cfg.model.maxThrust, rates * rad);
    }
    CHECK(race.phase == Phase::OnPad && !race.lowSeen);
    near((race.body.R - free.R).norm(), 0, 1e-12);
    CHECK((race.body.omega.array().abs() > 0.05).all());
    for (int i = 0; i < 100; i++)
        race.frame(cfg, {0, 0, .6, 0});
    CHECK(race.body.p == race.course.spawn && race.body.v.isZero() && race.body.a.isZero());
    CHECK(race.ticks == 0 && !race.passed && !race.score);
    race.frame(cfg, {0, 0, lowThrottle, 0});
    CHECK(race.lowSeen);
    race.interrupt();
    race.frame(cfg, {0, 0, 1, 0});
    CHECK(!race.lowSeen && race.phase == Phase::OnPad);
    race.frame(cfg, {0, 0, lowThrottle + .001, 0});
    CHECK(!race.lowSeen);
    race.frame(cfg, {});
    const double high = releaseThrottle(cfg.model);
    for (int i = 0; i < 60; i++)
        race.frame(cfg, {0, 0, high - .001, 0});
    CHECK(race.lowSeen && race.ticks == 0 && race.body.p == race.course.spawn);
    Body expected = race.body;
    for (int i = 0; i < steps; i++)
        expected.advance(cfg.model, high * cfg.model.maxThrust, V::Zero());
    race.frame(cfg, {0, 0, high, 0});
    CHECK(race.phase == Phase::Flying && race.ticks == steps && !race.lowSeen);
    near((race.body.R - expected.R).norm(), 0, 1e-12);
    near((race.body.v - expected.v).norm(), 0, 1e-12);
    near((race.body.p - expected.p).norm(), 0, 1e-12);
    race.frame(cfg, {});
    CHECK(race.phase == Phase::Flying && race.ticks == 2 * steps);
    race.interrupt();
    race.frame(cfg, {0, 0, 1, 0});
    CHECK(race.phase == Phase::Paused && race.ticks == 2 * steps);
    race.reset(cfg.model);
    race.frame(cfg, {});
    race.reset(cfg.model);
    race.frame(cfg, {0, 0, 1, 0});
    CHECK(!race.ticks && race.phase == Phase::OnPad && !race.lowSeen);
    CHECK(race.body.p == race.course.spawn && race.body.omega.isZero());
    near((race.body.R - Eigen::AngleAxisd(race.course.yaw, V::UnitZ()).toRotationMatrix()).norm(), 0);

    race.endless.emplace(cfg.generator, 725);
    race.reset(cfg.model);
    race.scores = {7, 9};
    race.frame(cfg, {.3, 0, 0, 0});
    CHECK(!race.settle() && race.scores.last == 7 && race.scores.best == 9);
    race.reset(cfg.model);
    launch(race, cfg);
    CHECK(race.settle() && race.scores.last == 0);
}

void flyCourse(const Settings& cfg, Course c) {
    Race race;
    race.course = std::move(c);
    race.reset(cfg.model);
    launch(race, cfg);
    for (int i = 0; i < fps * 60 && race.phase == Phase::Flying; i++)
        pilot(cfg, race);
    CHECK(race.phase == Phase::Finished);
    CHECK(race.passed == int(race.course.gates.size()));
    race.reset(cfg.model);
    CHECK(race.ticks == 0 && race.passed == 0 && race.phase == Phase::OnPad);
}
void endless(const Settings& cfg) {
    Race race;
    race.endless.emplace(cfg.generator, 725);
    race.reset(cfg.model);
    CHECK(!race.settle());
    auto first = race.course.gates;
    launch(race, cfg);
    // Fly much further than the static course limit with normal CTBR commands.
    for (int i = 0; i < fps * 1000 && race.score < 256; i++) {
        const auto before = race.score;
        pilot(cfg, race);
        CHECK(race.phase == Phase::Flying);
        CHECK(race.course.gates.size() == Endless::window);
        CHECK(race.passed == int(std::min<uint64_t>(Endless::behind, race.score)));
        CHECK(race.score == before || race.score == before + 1);
        CHECK(race.body.p.norm() < 100);
        if (race.score != before) {
            auto view = viewpoint(race, cfg);
            auto frames = geometry(race.course);
            CHECK(frames.at(view.target).x > view.p[0]);
            CHECK(frames.at(view.target).x - view.p[0] < cfg.generator.spacing + 2);
        }
    }
    CHECK(race.score == 256);
    CHECK(race.progressMeters() >= 6.4 + 255 * cfg.generator.spacing);
    CHECK(race.gateTime(1) && race.gateTime(256) && *race.gateTime(1) < *race.gateTime(256));
    CHECK(!race.gateTime(257));
    auto ticks = race.ticks;
    race.phase = Phase::Paused;
    race.frame(cfg, {});
    CHECK(race.ticks == ticks && race.score == 256 && !race.recorded);
    race.phase = Phase::Flying;
    for (int i = 0; i < fps * 2; i++)
        race.frame(cfg, {});
    CHECK(race.phase == Phase::Crashed && race.score == 256);
    CHECK(race.settle() && race.newBest && !race.settle());
    CHECK(race.scores.best == 256 && race.scores.last == 256);

    race.reset(cfg.model);
    CHECK(race.score == 0 && race.ticks == 0 && !race.settle());
    for (size_t i = 0; i < first.size(); i++) {
        CHECK(first[i].center == race.course.gates[i].center);
        CHECK(first[i].yaw == race.course.gates[i].yaw);
    }
    race.phase = Phase::Flying;
    auto crossFirst = [&](double x, double y, double vx) {
        race.body.p = {x, y, race.course.spawn.z()};
        race.body.v = {vx, 0, 0};
        race.frame(cfg, {0, 0, hover(cfg.model), 0});
    };
    crossFirst(6.45, 0, -10);
    crossFirst(6.35, 5, 10);
    CHECK(race.score == 0);
    crossFirst(6.35, 0, 10);
    crossFirst(6.45, 0, -10);
    crossFirst(6.35, 0, 10);
    CHECK(race.score == 1);
    CHECK(race.settle() && !race.newBest);
    CHECK(race.scores.best == 256 && race.scores.last == 1);
    auto file = "test-scores-" + std::to_string(getpid()) + ".yaml";
    CHECK(loadScores(file).best == 0);
    saveScores(race.scores, file);
    auto saved = loadScores(file);
    CHECK(saved.last == 1 && saved.best == 256);
    race.reset(cfg.model);
    race.phase = Phase::Flying;
    race.frame(cfg, {});
    CHECK(race.settle() && race.scores.last == 0 && race.scores.best == 256);
    saveScores(race.scores, file);
    CHECK(loadScores(file).last == 0 && loadScores(file).best == 256);
    fs::remove(file);
    race.endless.reset();
    race.reset(cfg.model);
    race.phase = Phase::Flying;
    race.frame(cfg, {});
    CHECK(!race.settle());
}
void course(const Settings& cfg, const std::string& path) {
    auto c = loadCourse(path);
    CHECK(c.gates.size() == 8);
    flyCourse(cfg, c);
    for (unsigned seed : {0u, 1u, 42u, 725u})
        flyCourse(cfg, generate(cfg.generator, seed));
    for (unsigned seed = 0; seed < 60; seed++) {
        auto a = generate(cfg.generator, seed), b = generate(cfg.generator, seed);
        V prev = a.spawn;
        for (size_t i = 0; i < a.gates.size(); i++) {
            auto& gate = a.gates[i];
            CHECK(gate.center == b.gates[i].center);
            CHECK(!crossed(gate, gate.center + V::UnitX(), prev));
            CHECK(crossed(gate, prev, gate.center + .1 * V::UnitX()));
            prev = gate.center;
        }
    }
    Course test{{0, 0, 2}, 0, .2, {{{1, 0, 2}, 0, 3, 3}}};
    Body a, b;
    a.p = test.spawn;
    b.p = {2, 0, 2};
    CHECK(!collision(test, a, b, cfg.model.radii));
    a.p.y() = b.p.y() = 1.4;
    CHECK(collision(test, a, b, cfg.model.radii));
    a.R = b.R = Eigen::AngleAxisd(90 * rad, V::UnitX());
    CHECK(!collision(test, a, b, cfg.model.radii));
    a.R = b.R = M::Identity();
    a.p.z() = b.p.z() = .074;
    CHECK(collision(test, a, b, cfg.model.radii));
    test.gates.front().yaw = 90 * rad;
    a.p = {1, -1, 2};
    b.p = {1, 1, 2};
    CHECK(crossed(test.gates[0], a.p, b.p));
    CHECK(!collision(test, a, b, cfg.model.radii));
    a.p.z() = b.p.z() = 3.5;
    CHECK(collision(test, a, b, cfg.model.radii));
    Race race;
    race.course = c;
    race.reset(cfg.model);
    Sticks s{0, 0, hover(cfg.model), 0};
    race.frame(cfg, s);
    CHECK(!race.ticks);
    race.phase = Phase::Flying;
    race.frame(cfg, s);
    CHECK(race.ticks == 4);
    race.phase = Phase::Paused;
    race.frame(cfg, s);
    CHECK(race.ticks == 4);
    race.phase = Phase::Flying;
    for (int i = 0; i < 120; i++)
        race.frame(cfg, {});
    CHECK(race.phase == Phase::Crashed);
    race.reset(cfg.model);
    CHECK(!race.passed && !race.ticks && race.body.p == c.spawn);
    race.course.gates.resize(1);
    race.body.v = V(10, 0, 0);
    race.phase = Phase::Flying;
    for (int i = 0; i < 60; i++)
        race.frame(cfg, s);
    CHECK(race.phase == Phase::Finished && race.passed == 1);

    // Crossing between ticks is timed at the gate plane, independent of step size.
    race.course = {{0, 0, 2}, 0, .2, {{{5, 0, 2}, 0, 3, 3}, {{8, 4, 2}, 0, 3, 3}}};
    for (int count : {1, steps}) {
        race.reset(cfg.model);
        CHECK(!race.gateTime(0) && !race.gateTime(1));
        race.body.p = {4.99, .4, 2};
        near(race.progressMeters(), 4.99);
        race.body.v = {6, 0, 0};
        race.ticks = fps * steps;
        race.integrate(cfg.model, race.body.thrust, V::Zero(), count);
        CHECK(race.gateTime(1) && !race.gateTime(2));
        near(*race.gateTime(1), 1 + .01 / 6);
        race.body.p = {6.5, 2, 2};
        near(race.progressMeters(), 7.5);
        race.body.p = {20, 20, 2};
        near(race.progressMeters(), 10);
    }
}

void chase(const Settings& cfg) {
    Race player, rival;
    player.endless.emplace(cfg.generator, 725);
    player.chase = Chase::Active;
    player.reset(cfg.model);
    rival.endless = player.endless;
    rival.reset(cfg.model, 30);
    CHECK(rival.score == 30 && !rival.ticks && !rival.gateTime(30));
    CHECK(rival.progressMeters() > 29 * cfg.generator.spacing);
    const V target = rival.worldOrigin + rival.course.gates[rival.passed].center;
    launch(player, cfg);
    // Proximity alone cannot win when gates have been skipped.
    player.body.p = rival.worldPosition();
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Active);
    player.reset(cfg.model);
    launch(player, cfg);
    // Catch a stationary target via genuine, ordered crossings on the same seed.
    for (int i = 0; i < fps * 110 && player.phase == Phase::Flying; ++i) {
        pilot(cfg, player);
        player.resolveChase(rival);
    }
    CHECK(player.phase == Phase::Finished && player.chase == Chase::Caught && player.score == 30);
    CHECK((player.worldOrigin + player.course.gates[player.passed].center - target).norm() < 1e-6);
    CHECK(!player.settle());
    // Equal gate counts are insufficient until the player reaches the same
    // progress. A catch on the final frame wins, unless the player crashes.
    player.body.p = rival.worldPosition() - player.worldOrigin - V::UnitX();
    player.phase = Phase::Flying;
    player.chase = Chase::Active;
    player.ticks = chaseLimit - steps;
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Active);
    player.ticks = chaseLimit;
    player.body.p.x() += 1.1;
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Caught);
    player.phase = Phase::Crashed;
    player.chase = Chase::Active;
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Collision);
    player.reset(cfg.model);
    CHECK(player.chase == Chase::Active && !player.score && !player.ticks);
    launch(player, cfg);
    player.ticks = 180 * fps * steps - steps;
    player.interrupt();
    player.frame(cfg, {});
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Active && player.ticks == 180 * fps * steps - steps);
    player.phase = Phase::Flying;
    player.frame(cfg, {0, 0, hover(cfg.model), 0});
    player.resolveChase(rival);
    CHECK(player.chase == Chase::Timeout && player.phase == Phase::Finished);
    CHECK(!player.settle());
    player.reset(cfg.model);
    launch(player, cfg);
    for (int i = 0; i < 2 * fps; ++i)
        player.frame(cfg, {});
    player.resolveChase(rival);
    CHECK(player.phase == Phase::Crashed && player.chase == Chase::Collision && !player.settle());
}

void settings(Settings cfg) {
    std::string file = "settings-test-" + std::to_string(getpid()) + ".yaml";
    cfg.rates[2].expo = .46;
    cfg.tilt = 15;
    cfg.axes[2].invert = true;
    saveSettings(cfg, file);
    auto c = loadSettings(file);
    near(c.rates[2].expo, .46);
    near(c.tilt, 15);
    CHECK(c.axes[2].invert);
    c.axes[0].id = c.axes[1].id;
    saveSettings(c, file);
    bool invalid = false;
    try {
        loadSettings(file);
    } catch (const std::exception&) {
        invalid = true;
    }
    fs::remove(file);
    CHECK(invalid);
}
void language(Settings cfg, const std::string& dir) {
    std::string path = "language-test-" + std::to_string(getpid()) + ".yaml";
    // Existing settings from before the language option keep their English UI.
    std::ifstream source(dir + "/flight.yaml");
    std::ofstream legacy(path);
    for (std::string line; std::getline(source, line);)
        if (line.rfind("language:", 0) != 0)
            legacy << line << "\n";
    legacy.close();
    CHECK(!loadSettings(path).chinese);
    for (bool chinese : {true, false}) {
        cfg.chinese = chinese;
        saveSettings(cfg, path);
        CHECK(loadSettings(path).chinese == chinese);
    }
    fs::remove(path);

    SDL_Event event{};
    event.type = SDL_KEYDOWN;
    for (int i = 0; i < 7; ++i) {
        CHECK(shortcutKey(SDLK_1 + i) == SDLK_1 + i);
        CHECK(shortcutKey(SDLK_KP_1 + i) == SDLK_1 + i);
    }
    CHECK(shortcutKey(SDLK_TAB) == SDLK_TAB);
    event.key.keysym.sym = SDLK_5;
    CHECK(Menu::toggleLanguage(event, false));
    CHECK(Menu::toggleLanguage(event, true));
    event.key.repeat = 1;
    CHECK(!Menu::toggleLanguage(event, true));
    event.type = SDL_MOUSEBUTTONDOWN;
    event.button.button = SDL_BUTTON_LEFT;
    event.button.x = 640;
    event.button.y = 88;
    CHECK(!Menu::toggleLanguage(event, false));
    CHECK(Menu::toggleLanguage(event, true));
    event.button.x = 942;
    CHECK(!Menu::toggleLanguage(event, true));

    // Reuse one renderer while switching languages to catch stale cached glyphs.
    std::vector<Uint32> pixels(1280 * 720);
    std::unique_ptr<SDL_Surface, decltype(&SDL_FreeSurface)> surface(
        SDL_CreateRGBSurfaceWithFormatFrom(pixels.data(), 1280, 720, 32, 1280 * 4, SDL_PIXELFORMAT_ARGB8888),
        SDL_FreeSurface);
    CHECK(surface);
    std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer(
        SDL_CreateSoftwareRenderer(surface.get()), SDL_DestroyRenderer);
    CHECK(renderer);
    UI ui(renderer.get());
    Race race;
    race.course = loadCourse(dir + "/course.yaml");
    race.reset(cfg.model);
    Menu menu;
    Radio radio;
    auto draw = [&](bool chinese) {
        cfg.chinese = chinese;
        SDL_SetRenderDrawColor(renderer.get(), 0, 0, 0, 255);
        SDL_RenderClear(renderer.get());
        ui.draw(race, cfg, radio, {}, menu, 60);
        SDL_RenderPresent(renderer.get());
    };
    auto checkSwitch = [&]() {
        draw(false);
        auto en = pixels;
        draw(true);
        CHECK(pixels != en);
        draw(false);
        CHECK(pixels == en);
    };
    for (auto phase : {Phase::OnPad, Phase::Flying, Phase::Paused, Phase::Crashed, Phase::Finished}) {
        race.phase = phase;
        checkSwitch();
    }
    race.endless.emplace(cfg.generator, 725);
    race.reset(cfg.model);
    for (auto phase : {Phase::OnPad, Phase::Flying, Phase::Paused, Phase::Crashed}) {
        race.phase = phase;
        checkSwitch();
    }
    menu.open = true;
    for (int page = 0; page < 3; ++page) {
        event.type = SDL_KEYDOWN;
        event.key.repeat = 0;
        event.key.keysym.sym = shortcutKey(SDLK_KP_1 + page);
        CHECK(!Menu::toggleLanguage(event, true));
        menu.key(event.key.keysym.sym, cfg, radio);
        CHECK(menu.page == page);
        checkSwitch();
    }
}
void input(Settings cfg) {
    CHECK(SDL_Init(SDL_INIT_JOYSTICK) == 0);
    SDL_VirtualJoystickDesc desc{};
    desc.version = SDL_VIRTUAL_JOYSTICK_DESC_VERSION;
    desc.name = "EdgeTX USB Test";
    desc.naxes = 8;
    desc.nbuttons = 4;
    int index = SDL_JoystickAttachVirtualEx(&desc);
    CHECK(index >= 0);
    cfg.device = desc.name;
    Radio radio;
    radio.connect(cfg);
    CHECK(radio.mapped(cfg));
    auto send = [&](int axis, Sint16 value) {
        CHECK(SDL_JoystickSetVirtualAxis(radio.joy, axis, value) == 0);
    };
    send(0, 32767);
    send(1, 50);
    send(2, -32768);
    send(3, 16384);
    SDL_JoystickUpdate();
    auto sticks = radio.read(cfg);
    near(sticks.roll, 1);
    near(sticks.pitch, 0);
    near(sticks.throttle, 0);
    near(sticks.yaw, .49, .001);
    std::swap(cfg.axes[0].id, cfg.axes[1].id);
    cfg.axes[1].invert = true;
    send(2, 32767);
    SDL_JoystickUpdate();
    sticks = radio.read(cfg);
    near(sticks.roll, 0);
    near(sticks.pitch, -1);
    near(sticks.throttle, 1);
    Race race;
    race.course = generate(cfg.generator, 1);
    race.reset(cfg.model);
    race.frame(cfg, sticks);
    CHECK(!race.lowSeen && race.phase == Phase::OnPad);
    send(2, -32768);
    SDL_JoystickUpdate();
    race.frame(cfg, radio.read(cfg));
    CHECK(race.lowSeen && !race.ticks);
    send(2, 32767);
    SDL_JoystickUpdate();
    race.frame(cfg, radio.read(cfg));
    CHECK(race.phase == Phase::Flying && race.ticks == steps);
    CHECK(SDL_JoystickDetachVirtual(index) == 0);
    CHECK(!radio.attached());
    CHECK(!radio.mapped(cfg));
    radio.close();
    SDL_Quit();
}

void camera(Settings cfg) {
    // Odd dimensions place the principal point exactly at pixel (100,50).
    Camera camera(201, 101);
    Race race;
    race.course = {{0, 0, 2}, 0, .2, {{{5, 0, 2}, 0, 2, 2}}};
    race.reset(cfg.model);
    cfg.tilt = 0;
    cfg.fov = 90;
    cfg.gray = true;
    camera.track(geometry(race.course), race.course.bar);
    const auto* pixels = camera.render(viewpoint(race, cfg));
    auto depth = camera.readDepth();
    int center = 50 * 201 + 100;
    CHECK(std::isinf(depth[center]));
    near(depth[center + 23], 4.9, 1e-4);
    near(depth[center - 23], 4.9, 1e-4);
    near(depth[center + 50 * 201], 2 * 100.5 / 50, 1e-4);
    CHECK(pixels[center] == 0xff000000);
    CHECK((pixels[center + 23] & 255) > 0);
    // Ghost affects the display only. A gate between camera and ghost occludes it.
    auto view = viewpoint(race, cfg);
    Race rival = race;
    rival.body.p.x() = 2;
    const auto barPixel = pixels[center + 23];
    auto ghost = opponentView(view, race, rival);
    CHECK(camera.render(view, &ghost)[center] != 0xff000000);
    CHECK(camera.readDepth() == depth);
    rival.body.p = V(6, -6 * 23. / 100.5, 2);
    ghost = opponentView(view, race, rival);
    CHECK(camera.render(view, &ghost)[center + 23] == barPixel);
    // Trail crosses both the open gate and its right bar. The two races have
    // different coordinate origins after scrolling.
    rival.worldOrigin = V(10, 0, 0);
    std::deque<V> path{{-4, 2, 2}, {-4, 0, 2}, {-4, -1, 2}, {-4, -2, 2}};
    auto trail = projectTrail(view, 201, 101, race, rival, path);
    pixels = camera.render(view, nullptr, &trail);
    CHECK(pixels[center] != 0xff000000 && pixels[center + 23] == barPixel);
    CHECK(camera.readDepth() == depth);
    race.ticks = 3 * fps * steps;
    CHECK(!projectTrail(view, 201, 101, race, rival, path).count);
    race.reset(cfg.model);
    cfg.fov = 120;
    camera.render(viewpoint(race, cfg));
    depth = camera.readDepth();
    CHECK(std::isinf(depth[center + 23]));
    near(depth[center + 13], 4.9, 1e-4);
    cfg.tilt = -45;
    cfg.gray = false;
    const auto pad = viewpoint(race, cfg);
    camera.render(pad);
    near(camera.readDepth()[center], pad.padDrop * sqrt(2.), 1e-4);
    launch(race, cfg);
    const auto airborne = viewpoint(race, cfg);
    CHECK(airborne.padDrop == 0);
    camera.render(airborne);
    near(camera.readDepth()[center], 2 * sqrt(2.), 1e-4);
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 3);
        std::string suite = argv[1], dir = argv[2];
        auto cfg = loadSettings(dir + "/flight.yaml");
        if (suite == "physics")
            physics(cfg);
        else if (suite == "launch")
            launchPad(cfg);
        else if (suite == "course")
            course(cfg, dir + "/course.yaml");
        else if (suite == "endless")
            endless(cfg);
        else if (suite == "chase")
            chase(cfg);
        else if (suite == "settings")
            settings(cfg);
        else if (suite == "language")
            language(cfg, dir);
        else if (suite == "input")
            input(cfg);
        else if (suite == "camera")
            camera(cfg);
        else
            return 1;
        std::cout << suite << " OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
