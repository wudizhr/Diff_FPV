#pragma once
#include "input.hpp"
#include "pilot.hpp"
#include "view.hpp"
#include <memory>
struct Menu {
    static constexpr SDL_Rect rivalButton{646, 96, 184, 38};
    static constexpr SDL_Rect standings{34, 96, 222, 38};
    static SDL_Rect modeButton(bool pad) { return {pad ? 218 : 431, 96, 210, 38}; }
    static SDL_Rect chaseButton(bool pad) { return {pad ? 438 : 651, 96, 198, 38}; }
    static SDL_Rect speedBar(bool pad) {
        return pad ? SDL_Rect{840, 96, 222, 38} : SDL_Rect{standings.x, 138, standings.w, 32};
    }
    static SDL_Rect speedButton(bool pad, bool up) {
        auto bar = speedBar(pad);
        return {bar.x + (up ? bar.w - 52 : 0), bar.y, 52, bar.h};
    }
    static constexpr SDL_Rect languageButton{545, 70, 190, 36};
    static bool toggleLanguage(const SDL_Event&, bool open);
    int page = 0, row = 0;
    bool open = false;
    int rows() const { return page == 0 ? 3 : page == 1 ? 12 : 10; }
    void adjust(Settings&, Radio&, int direction);
    void key(SDL_Keycode, Settings&, Radio&);
    void click(int x, int y, Settings&, Radio&);
};
struct Spectator;
class UI {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    UI(SDL_Renderer*);
    ~UI();
    void spectate(const Spectator&, SDL_Texture* image, int hz);
    void draw(const Race&, const Settings&, const Radio&, Sticks, const Menu&, int hz,
              const Spectator* rival = nullptr, float raceSpeed = referenceSpeed);
};
