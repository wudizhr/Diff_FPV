#include "spectator.hpp"
#include "ui.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <random>
#include <thread>
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
struct Options {
    std::string settings = fs::exists("local.yaml") ? "local.yaml" : CONFIG_DIR "/flight.yaml";
    std::string course = CONFIG_DIR "/course.yaml", screenshot, policy;
    int frames = 0, setup = 0;
    unsigned seed = 0;
    std::optional<float> targetSpeed;
    bool opponent = false, chase = false;
    bool ai = false, random = false, endless = false, benchmark = false, save = true, gray = false;
};
Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto value = [&]() {
            if (++i >= argc)
                throw std::runtime_error("Missing value for " + arg);
            return std::string(argv[i]);
        };
        if (arg == "--settings") {
            opt.settings = value();
            opt.save = false;
        } else if (arg == "--policy") {
            opt.policy = value();
        } else if (arg == "--target-speed") {
            const auto raw = value();
            size_t end;
            opt.targetSpeed = std::stof(raw, &end);
            if (end != raw.size() || !std::isfinite(*opt.targetSpeed))
                throw std::runtime_error("Expected a numeric --target-speed in m/s");
        } else if (arg == "--opponent")
            opt.opponent = true;
        else if (arg == "--chase")
            opt.chase = opt.opponent = opt.endless = true;
        else if (arg == "--ai")
            opt.ai = true;
        else if (arg == "--course")
            opt.course = value();
        else if (arg == "--endless")
            opt.endless = true;
        else if (arg == "--random") {
            opt.random = true;
            opt.seed = std::stoul(value());
        } else if (arg == "--screenshot")
            opt.screenshot = value();
        else if (arg == "--gray")
            opt.gray = true;
        else if (arg == "--setup")
            opt.setup = std::clamp(std::stoi(value()), 1, 3);
        else if (arg == "--benchmark" || arg == "--smoke") {
            opt.frames = std::clamp(std::stoi(value()), 1, 1000000);
            opt.benchmark = arg == "--benchmark";
        } else if (arg == "--help") {
            std::cout << "diff_fpv [--settings YAML] [--course YAML] [--endless] [--random SEED] [--gray] "
                         "[--setup 1..3]\n"
                         "         [--ai | --opponent | --chase] [--policy DIR/pilot.ts] [--target-speed "
                         "MPS] [--screenshot "
                         "FILE.bmp] [--benchmark N | "
                         "--smoke N]\n";
            std::exit(0);
        } else
            throw std::runtime_error("Unknown argument " + arg);
    }
    if (opt.opponent && opt.ai)
        throw std::runtime_error("Choose --opponent, --chase or --ai");
    if (opt.opponent && opt.targetSpeed &&
        (*opt.targetSpeed < Spectator::minRaceSpeed || *opt.targetSpeed > Spectator::maxRaceSpeed))
        throw std::runtime_error("Opponent speed must be 4–10 m/s");
    if (!opt.opponent && (opt.targetSpeed || !opt.policy.empty()))
        opt.ai = true;
    if (opt.policy.empty())
        opt.policy = MAIN_POLICY;
    if (opt.ai && opt.setup)
        throw std::runtime_error("--ai and --setup cannot be used together");
    return opt;
}
struct SDLSession {
    SDLSession() {
        if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_JOYSTICK))
            throw std::runtime_error(SDL_GetError());
    }
    ~SDLSession() { SDL_Quit(); }
};
void require(bool ok) {
    if (!ok)
        throw std::runtime_error(SDL_GetError());
}
void capture(SDL_Renderer* r, const std::string& path) {
    int w, h;
    require(!SDL_GetRendererOutputSize(r, &w, &h));
    auto surf = SDL_CreateRGBSurfaceWithFormat(0, w, h, 32, SDL_PIXELFORMAT_ARGB8888);
    require(surf);
    require(!SDL_RenderReadPixels(r, nullptr, surf->format->format, surf->pixels, surf->pitch));
    require(!SDL_SaveBMP(surf, path.c_str()));
    SDL_FreeSurface(surf);
}

int run(Options opt) {
    Settings cfg = loadSettings(opt.settings);
    if (opt.gray)
        cfg.gray = true;
    SDLSession session;
    bool hidden = opt.frames || !opt.screenshot.empty();
    Race race;
    std::unique_ptr<Spectator> ai, rival;
    float raceSpeed = opt.opponent ? opt.targetSpeed.value_or(referenceSpeed) : referenceSpeed;
    auto enableRival = [&]() {
        rival = std::make_unique<Spectator>(cfg, opt.opponent ? opt.policy : MAIN_POLICY, race, raceSpeed);
    };
    auto title = [&]() {
        if (ai)
            return cfg.chinese ? "DIFF FPV  /  AI 观战" : "DIFF FPV  /  AI Spectator";
        if (race.chasing())
            return cfg.chinese ? "DIFF FPV  /  追逐模式" : "DIFF FPV  /  Chase";
        if (race.endless)
            return cfg.chinese ? "DIFF FPV  /  无限模式" : "DIFF FPV  /  Endless";
        return cfg.chinese ? "DIFF FPV  /  穿门竞速" : "DIFF FPV  /  Gate Sprint";
    };
    SDL_Window* window =
        SDL_CreateWindow(title(), SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280, 720,
                         SDL_WINDOW_RESIZABLE | (hidden ? SDL_WINDOW_HIDDEN : SDL_WINDOW_SHOWN));
    require(window);
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
    SDL_Renderer* renderer = SDL_CreateRenderer(window, -1, 0);
    require(renderer);
    require(!SDL_RenderSetLogicalSize(renderer, 1280, 720));
    SDL_Texture* image = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING,
                                           cfg.width, cfg.height);
    require(image);
    Camera camera(cfg.width, cfg.height);
    UI ui(renderer);
    Menu menu;
    if (opt.setup) {
        menu.page = opt.setup - 1;
        menu.open = true;
    }
    Radio radio;
    if (!opt.frames)
        radio.connect(cfg);
    constexpr auto scorePath = "scores.yaml";
    try {
        race.scores = loadScores(scorePath);
    } catch (const std::exception& e) {
        std::cerr << "Could not read endless scores: " << e.what() << "\n";
    }
    auto settle = [&]() {
        if (hidden || !race.settle())
            return;
        try {
            saveScores(race.scores, scorePath);
        } catch (const std::exception& e) {
            std::cerr << "Could not save endless scores: " << e.what() << "\n";
        }
    };
    double throttle = hover(cfg.model);
    bool sceneDirty = true;
    auto syncTrack = [&]() {
        sceneDirty = true;
        const auto& course = ai ? ai->race.course : race.course;
        camera.track(geometry(course), course.bar);
    };
    enum class Mode { Replay, Course, Random, Endless, Chase };
    bool autoRival = opt.chase;
    auto track = [&](Mode mode, unsigned seed) {
        settle();
        if (mode != Mode::Replay) {
            if (mode != Mode::Chase && autoRival) {
                rival.reset();
                autoRival = false;
            }
            race.chase = mode == Mode::Chase ? Chase::Active : Chase::Off;
            race.endless.reset();
            if (mode == Mode::Endless || mode == Mode::Chase)
                race.endless.emplace(cfg.generator, seed);
            else
                race.course = mode == Mode::Random ? generate(cfg.generator, seed) : loadCourse(opt.course);
        }
        race.reset(cfg.model);
        if (rival)
            rival->resetForRace(race);
        throttle = hover(cfg.model);
        syncTrack();
        SDL_SetWindowTitle(window, title());
    };
    auto reset = [&]() { track(Mode::Replay, 0); };
    track(opt.chase     ? Mode::Chase
          : opt.endless ? Mode::Endless
          : opt.random  ? Mode::Random
                        : Mode::Course,
          opt.endless && !opt.random ? std::random_device{}() : opt.seed);
    if (opt.opponent)
        enableRival();
    auto tryEnableRival = [&]() {
        try {
            enableRival();
            return true;
        } catch (const std::exception& err) {
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "AI opponent", err.what(), window);
            return false;
        }
    };
    auto toggleChase = [&]() {
        if (race.phase == Phase::Flying)
            return;
        if (race.chasing()) {
            track(Mode::Endless, race.course.seed);
            return;
        }
        if (!rival) {
            if (!tryEnableRival())
                return;
            autoRival = true;
        }
        track(Mode::Chase, race.course.random ? race.course.seed : std::random_device{}());
    };
    auto rivalControl = [&](SDL_Keycode key) {
        if (key == SDLK_8 && race.phase == Phase::OnPad && !race.chasing()) {
            if (rival)
                rival.reset();
            else
                tryEnableRival();
        } else if (!rival && race.phase == Phase::OnPad && (key == SDLK_9 || key == SDLK_0)) {
            raceSpeed = std::clamp(raceSpeed + (key == SDLK_9 ? -1.f : 1.f), Spectator::minRaceSpeed,
                                   Spectator::maxRaceSpeed);
        } else if (rival && (key == SDLK_9 || key == SDLK_0) &&
                   (rival->race.phase == Phase::OnPad || rival->race.phase == Phase::Flying) &&
                   race.phase != Phase::Crashed && race.phase != Phase::Finished) {
            rival->adjustSpeed(key == SDLK_9 ? -1.f : 1.f);
            raceSpeed = rival->obs.targetSpeed;
        }
    };
    auto spectate = [&]() {
        if (ai) {
            ai.reset();
        } else {
            const auto seed = race.course.random ? race.course.seed : std::random_device{}();
            ai = std::make_unique<Spectator>(cfg, opt.policy, seed, opt.targetSpeed.value_or(referenceSpeed));
            ai->cfg.gray = opt.gray;
            race.interrupt();
        }
        syncTrack();
        SDL_SetWindowTitle(window, title());
    };
    if (opt.ai)
        spectate();
    auto switchMode = [&]() {
        if (race.endless)
            track(Mode::Course, 0);
        else
            track(Mode::Endless, std::random_device{}());
    };
    bool focused = true;
    auto toggle = [&]() {
        if (race.phase == Phase::OnPad || !focused)
            return;
        if (race.phase == Phase::Flying)
            race.interrupt();
        else if (race.phase == Phase::Paused) {
            if (!radio.attached() || radio.mapped(cfg))
                race.phase = Phase::Flying;
        } else
            reset();
    };
    auto save = [&]() {
        if (opt.save && !hidden)
            saveSettings(cfg, "local.yaml");
    };
    bool quit = false, fullscreen = false, osd = true;
    int hz = fps, num = 0, done = 0;
    auto started = Clock::now(), second = started, deadline = started;
    const auto period = std::chrono::nanoseconds(1000000000 / fps);
    std::vector<double> costs;
    int warmup = opt.frames ? 30 : 0;
    Sticks sticks{};
    // Prime the CUDA context and font atlas before measuring the frame loop.
    View previous{};
    auto draw = [&]() {
        const auto& shown = ai ? ai->race : race;
        View view = viewpoint(shown, ai ? ai->cfg : cfg);
        // While setting up or paused, keep the camera texture and update only the OSD.
        bool changed = sceneDirty || shown.phase == Phase::Flying || opt.frames ||
                       view.target != previous.target || view.gray != previous.gray ||
                       view.padDrop != previous.padDrop || view.fov != previous.fov;
        for (int i = 0; i < 3; i++)
            changed |= view.p[i] != previous.p[i] || view.forward[i] != previous.forward[i] ||
                       view.right[i] != previous.right[i] || view.up[i] != previous.up[i];
        if (changed) {
            std::optional<View> ghost;
            std::optional<Trail> trail;
            if (!ai && rival)
                trail = projectTrail(view, cfg.width, cfg.height, race, rival->race, rival->trail);
            if (!ai && rival && rival->race.phase == Phase::Flying) {
                const V delta = rival->race.worldPosition() - race.worldPosition();
                if (delta.squaredNorm() > .45 * .45 && delta.squaredNorm() < 100 * 100)
                    ghost = opponentView(view, race, rival->race);
            }
            const auto* pixels = camera.render(view, ghost ? &*ghost : nullptr, trail ? &*trail : nullptr);
            require(!SDL_UpdateTexture(image, nullptr, pixels, 4 * cfg.width));
            previous = view;
            sceneDirty = false;
        }
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);
        if (ai) {
            ui.spectate(*ai, image, hz);
            return;
        }
        SDL_RenderCopy(renderer, image, nullptr, nullptr);
        if (osd || menu.open || race.phase != Phase::Flying)
            ui.draw(race, cfg, radio, sticks, menu, hz, rival.get(), raceSpeed);
    };
    SDL_JoystickUpdate();
    sticks = radio.mapped(cfg) ? radio.read(cfg) : Sticks{0, 0, throttle, 0};
    draw();
    if (!opt.screenshot.empty() && !opt.frames) {
        capture(renderer, opt.screenshot);
        return 0;
    }
    SDL_RenderPresent(renderer);
    started = second = deadline = Clock::now();
    while (!quit) {
        auto begin = Clock::now();
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_KEYDOWN) {
                e.key.keysym.sym = shortcutKey(e.key.keysym.sym);
                if (!e.key.repeat && e.key.keysym.sym == SDLK_7) {
                    fullscreen = !fullscreen;
                    SDL_SetWindowFullscreen(window, fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
                    continue;
                }
            }
            if (Menu::toggleLanguage(e, menu.open)) {
                cfg.chinese = !cfg.chinese;
                SDL_SetWindowTitle(window, title());
                if (ai)
                    ai->cfg.chinese = cfg.chinese;
                else
                    save();
                continue;
            }
            if (e.type == SDL_QUIT)
                quit = true;
            if (e.type == SDL_RENDER_TARGETS_RESET)
                sceneDirty = true;
            if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
                focused = false;
                (ai ? ai->race : race).interrupt();
            }
            if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_FOCUS_GAINED)
                focused = true;
            if (e.type == SDL_JOYDEVICEREMOVED && radio.joy && !radio.attached()) {
                race.interrupt();
                radio.close();
            }
            if (e.type == SDL_JOYDEVICEADDED && !opt.frames && !radio.attached()) {
                radio.connect(cfg);
                if (radio.attached())
                    race.interrupt();
            }
            if (e.type == SDL_KEYDOWN && !e.key.repeat && !menu.open && e.key.keysym.sym == SDLK_4) {
                try {
                    spectate();
                } catch (const std::exception& err) {
                    std::cerr << err.what() << "\n";
                    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "AI spectator", err.what(), window);
                }
                continue;
            }
            if (ai) {
                if (e.type != SDL_KEYDOWN || e.key.repeat)
                    continue;
                switch (e.key.keysym.sym) {
                case SDLK_ESCAPE:
                    quit = true;
                    break;
                case SDLK_SPACE:
                    if (focused)
                        ai->togglePause();
                    break;
                case SDLK_r:
                case SDLK_n:
                    ai->reset(e.key.keysym.sym == SDLK_r ? ai->race.course.seed : std::random_device{}());
                    syncTrack();
                    break;
                case SDLK_UP:
                case SDLK_DOWN:
                    ai->adjustSpeed(e.key.keysym.sym == SDLK_UP ? 1.f : -1.f);
                    break;
                case SDLK_v:
                    ai->profile = !ai->profile;
                    break;
                case SDLK_g:
                    ai->cfg.gray = !ai->cfg.gray;
                    sceneDirty = true;
                    break;
                default:
                    break;
                }
                continue;
            }
            if (e.type == SDL_JOYBUTTONDOWN && !menu.open && radio.owns(e.jbutton.which)) {
                if (e.jbutton.button == cfg.resetButton)
                    reset();
                else if (e.jbutton.button == cfg.startButton)
                    toggle();
            }
            if (e.type == SDL_MOUSEBUTTONDOWN && !menu.open && e.button.button == SDL_BUTTON_LEFT) {
                SDL_Point point{e.button.x, e.button.y};
                const bool pad = race.phase == Phase::OnPad;
                const auto mode = Menu::modeButton(pad);
                const auto chase = Menu::chaseButton(pad);
                const auto slower = Menu::speedButton(pad, false), faster = Menu::speedButton(pad, true);
                if (pad && SDL_PointInRect(&point, &Menu::rivalButton)) {
                    rivalControl(SDLK_8);
                    continue;
                }
                if (SDL_PointInRect(&point, &slower) || SDL_PointInRect(&point, &faster)) {
                    rivalControl(SDL_PointInRect(&point, &slower) ? SDLK_9 : SDLK_0);
                    continue;
                }
                if (race.phase == Phase::Flying)
                    continue;
                if (SDL_PointInRect(&point, &chase)) {
                    toggleChase();
                    continue;
                }
                if (SDL_PointInRect(&point, &mode)) {
                    switchMode();
                    continue;
                }
                if (point.x >= 524 && point.x < 756 && point.y >= 584 && point.y < 630)
                    toggle();
            }
            if (e.type == SDL_MOUSEBUTTONDOWN && menu.open && e.button.button == SDL_BUTTON_LEFT) {
                if (e.button.y >= 65 && e.button.y < 110 && e.button.x >= 850 && e.button.x < 1050) {
                    save();
                    menu.open = false;
                } else
                    menu.click(e.button.x, e.button.y, cfg, radio);
            }
            if (e.type != SDL_KEYDOWN)
                continue;
            auto key = e.key.keysym.sym;
            if (menu.open) {
                if (!e.key.repeat && (key == SDLK_TAB || key == SDLK_ESCAPE)) {
                    save();
                    menu.open = false;
                } else
                    menu.key(key, cfg, radio);
                continue;
            }
            if (e.key.repeat)
                continue;
            switch (key) {
            case SDLK_ESCAPE:
                quit = true;
                break;
            case SDLK_SPACE:
                toggle();
                break;
            case SDLK_r:
                reset();
                break;
            case SDLK_8:
            case SDLK_9:
            case SDLK_0:
                rivalControl(key);
                break;
            case SDLK_6:
                switchMode();
                break;
            case SDLK_p:
                toggleChase();
                break;
            case SDLK_n:
                track(race.chasing() ? Mode::Chase
                      : race.endless ? Mode::Endless
                                     : Mode::Random,
                      std::random_device{}());
                break;
            case SDLK_c:
                track(Mode::Course, 0);
                break;
            case SDLK_TAB:
                race.interrupt();
                menu.open = true;
                break;
            case SDLK_g:
                cfg.gray = !cfg.gray;
                break;
            case SDLK_o:
                osd = !osd;
                break;
            default:
                break;
            }
        }
        if (quit)
            break;
        if (radio.joy && !radio.attached()) {
            race.interrupt();
            radio.close();
        }
        if (ai) {
            auto score = ai->race.score;
            if (focused || opt.frames)
                ai->step();
            if (score != ai->race.score)
                syncTrack();
        } else {
            const bool mapped = radio.mapped(cfg);
            const bool active = !menu.open && (opt.frames || (focused && (!radio.attached() || mapped)));
            sticks = mapped ? radio.read(cfg) : keyboard(cfg, throttle, active ? race.phase : Phase::Paused);
            if (opt.frames && active) {
                // Preserve the chase verdict for captures after the three-minute deadline.
                if (!race.chasing() && (race.phase == Phase::Crashed || race.phase == Phase::Finished))
                    reset();
                sticks = {0, 0,
                          race.phase == Phase::OnPad ? (race.lowSeen ? releaseThrottle(cfg.model) : 0.)
                                                     : hover(cfg.model),
                          0};
            }
            if (active) {
                auto previousScore = race.score;
                race.frame(cfg, sticks);
                if (rival) {
                    rival->follow(race);
                    race.resolveChase(rival->race);
                }
                if (race.score != previousScore)
                    syncTrack();
                if (race.phase == Phase::Crashed)
                    settle();
            }
        }
        draw();
        if (opt.frames && !warmup && done + 1 == opt.frames && !opt.screenshot.empty())
            capture(renderer, opt.screenshot);
        SDL_RenderPresent(renderer);
        auto end = Clock::now();
        if (opt.frames && warmup == 0)
            costs.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
        if (!opt.benchmark && warmup == 0) {
            deadline += period;
            if (end < deadline)
                std::this_thread::sleep_until(deadline);
            else if (end > deadline + period)
                deadline = end;
        }
        auto now = Clock::now();
        if (warmup) {
            if (--warmup == 0)
                started = deadline = second = now;
            continue;
        }
        ++num;
        if (now - second >= std::chrono::seconds(1)) {
            hz = int(std::round(num / std::chrono::duration<double>(now - second).count()));
            second = now;
            num = 0;
        }
        if (opt.frames && ++done >= opt.frames) {
            if (ai)
                std::cout << "AI " << ai->name << " target=" << ai->obs.targetSpeed
                          << " seed=" << ai->race.course.seed << " gates=" << ai->race.score
                          << " ticks=" << ai->race.ticks << " trail=" << ai->trail.size()
                          << " crash=" << (ai->race.phase == Phase::Crashed) << "\n";
            if (rival && !ai)
                std::cout << "Opponent target=" << rival->obs.targetSpeed
                          << " gates=" << rival->race.gatesCleared() << " ticks=" << rival->race.ticks
                          << " vx=" << rival->race.body.v.x()
                          << " crash=" << (rival->race.phase == Phase::Crashed) << "\n";
            if (race.chasing() && !ai) {
                const char* result = race.chase == Chase::Caught      ? "caught"
                                     : race.chase == Chase::Timeout   ? "timeout"
                                     : race.chase == Chase::Collision ? "collision"
                                                                      : "active";
                std::cout << "Chase result=" << result << " ticks=" << race.ticks << " gates=" << race.score
                          << "\n";
            }
            std::sort(costs.begin(), costs.end());
            SDL_RendererInfo info{};
            SDL_GetRendererInfo(renderer, &info);
            std::cout << info.name << " " << cfg.width << "x" << cfg.height << " frames=" << done
                      << " fps=" << done / std::chrono::duration<double>(now - started).count()
                      << " work_ms p50=" << costs[done / 2] << " p95=" << costs[done * 95 / 100]
                      << " p99=" << costs[done * 99 / 100] << " max=" << costs.back() << "\n";
            break;
        }
    }
    settle();
    SDL_DestroyTexture(image);
    return 0;
}
} // namespace
int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "diff_fpv: " << e.what() << "\n";
        return 1;
    }
}
