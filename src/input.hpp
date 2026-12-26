#pragma once
#include "sim.hpp"
#include <SDL.h>

// SDL assigns consecutive keycodes to keypad digits 1 through 9.
constexpr SDL_Keycode shortcutKey(SDL_Keycode key) {
    if (key >= SDLK_KP_1 && key <= SDLK_KP_9)
        return SDLK_1 + (key - SDLK_KP_1);
    return key == SDLK_KP_0 ? SDLK_0 : key;
}

struct Radio {
    SDL_Joystick* joy = nullptr;
    ~Radio() { close(); }
    Radio() = default;
    Radio(const Radio&) = delete;
    void close();
    static std::vector<std::string> devices();
    void connect(const Settings&);
    bool attached() const { return joy && SDL_JoystickGetAttached(joy); }
    bool mapped(const Settings&) const;
    bool owns(SDL_JoystickID id) const { return attached() && id == SDL_JoystickInstanceID(joy); }
    double axis(int index) const;
    Sticks read(const Settings&) const;
};
Sticks keyboard(const Settings&, double& throttle, Phase phase);
