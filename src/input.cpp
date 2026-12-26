#include "input.hpp"
#include <cctype>

void Radio::close() {
    if (joy)
        SDL_JoystickClose(joy);
    joy = nullptr;
}
std::vector<std::string> Radio::devices() {
    std::vector<std::string> names = {"auto", "keyboard"};
    for (int i = 0; i < SDL_NumJoysticks(); i++) {
        const char* name = SDL_JoystickNameForIndex(i);
        if (name)
            names.emplace_back(name);
    }
    return names;
}
void Radio::connect(const Settings& cfg) {
    close();
    if (cfg.device == "keyboard")
        return;
    for (int i = 0; i < SDL_NumJoysticks(); i++) {
        const char* raw = SDL_JoystickNameForIndex(i);
        if (!raw)
            continue;
        std::string name(raw);
        if (cfg.device == "auto") {
            std::transform(name.begin(), name.end(), name.begin(),
                           [](unsigned char x) { return std::tolower(x); });
            bool matched = false;
            for (auto brand :
                 {"edgetx", "opentx", "radiomaster", "frsky", "jumper", "betafpv", "taranis", "flysky"})
                if (name.find(brand) != std::string::npos)
                    matched = true;
            if (!matched)
                continue;
        } else if (name != cfg.device)
            continue;
        joy = SDL_JoystickOpen(i);
        if (joy && SDL_JoystickNumAxes(joy) >= 4)
            break;
        close();
    }
}
bool Radio::mapped(const Settings& cfg) const {
    if (!attached())
        return false;
    for (auto& a : cfg.axes)
        if (a.id >= SDL_JoystickNumAxes(joy))
            return false;
    return true;
}
double Radio::axis(int index) const {
    int n = SDL_JoystickGetAxis(joy, index);
    return n / (n < 0 ? 32768. : 32767.);
}
Sticks Radio::read(const Settings& cfg) const {
    auto get = [&](int i) {
        auto& a = cfg.axes[i];
        return a.normalize(axis(a.id), i == 2 ? 0 : cfg.deadband);
    };
    return {get(0), get(1), throttleCurve(.5 + .5 * get(2), cfg.throttleExpo), get(3)};
}
Sticks keyboard(const Settings& cfg, double& throttle, Phase phase) {
    auto k = SDL_GetKeyboardState(nullptr);
    if (phase == Phase::OnPad) {
        if (k[SDL_SCANCODE_S])
            throttle = 0;
        else if (k[SDL_SCANCODE_W])
            throttle = releaseThrottle(cfg.model);
    } else if (phase == Phase::Flying) {
        throttle = std::clamp(throttle + (k[SDL_SCANCODE_W] - k[SDL_SCANCODE_S]) * .38 / fps, 0., 1.);
        if (k[SDL_SCANCODE_H])
            throttle = hover(cfg.model);
    }
    double factor = k[SDL_SCANCODE_LSHIFT] ? .6 : .19;
    return {factor * (k[SDL_SCANCODE_RIGHT] - k[SDL_SCANCODE_LEFT]),
            factor * (k[SDL_SCANCODE_UP] - k[SDL_SCANCODE_DOWN]), throttle,
            factor * (k[SDL_SCANCODE_D] - k[SDL_SCANCODE_A])};
}
