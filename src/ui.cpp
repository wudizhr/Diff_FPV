#include "ui.hpp"
#include "spectator.hpp"
#include <ft2build.h>
#include FT_FREETYPE_H
#include <cstdio>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utf8cpp/utf8.h>
namespace {
using Color = SDL_Color;
constexpr Color white{240, 250, 255, 255}, mint{66, 255, 216, 255}, dim{169, 197, 217, 255},
    ink{9, 22, 37, 255}, orange{255, 150, 96, 255};
struct Labels {
    bool chinese;
    const char* operator()(const char* en, const char* zh) const { return chinese ? zh : en; }
};
template <class... Args> std::string fmt(const char* f, Args... args) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), f, args...);
    return buf;
}
// SDL device names can contain multibyte characters. Allow two columns per non-ASCII glyph.
std::string shorten(const std::string& raw, int n) {
    std::string s;
    utf8::replace_invalid(raw.begin(), raw.end(), std::back_inserter(s));
    int width = 0;
    size_t cut = 0;
    for (auto it = s.begin(); it != s.end();) {
        width += utf8::next(it, s.end()) < 128 ? 1 : 2;
        if (width <= n - 3)
            cut = it - s.begin();
        if (width > n)
            return s.substr(0, cut) + "...";
    }
    return s;
}
int wrap(int i, int n) {
    return (i % n + n) % n;
}
void adjustValue(double& v, double step, double lo, double hi) {
    v = std::clamp(std::round((v + step) * 10000) / 10000, lo, hi);
}

struct Glyph {
    SDL_Rect src;
    int x, y, advance;
};
struct Font {
    SDL_Texture* tex = nullptr;
    Glyph glyph[128]{};
    std::unordered_map<Uint32, Glyph> extra;
    int size;
    static constexpr int columns = 16, asciiRows = 6, extraRows = 24;
    Font(SDL_Renderer* renderer, FT_Library lib, int size, bool mono) : size(size) {
        FT_Face face;
        const char* path = mono ? "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
                                : "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf";
        if (FT_New_Face(lib, path, 0, &face))
            throw std::runtime_error("Install fonts-dejavu-core");
        FT_Set_Pixel_Sizes(face, 0, size);
        int cell = size * 2, w = cell * columns, h = cell * asciiRows;
        std::vector<Uint32> pixels(w * h, 0x00ffffff);
        for (int ch = 32; ch < 127; ch++) {
            FT_Load_Char(face, ch, FT_LOAD_RENDER);
            auto& g = *face->glyph;
            int x = (ch % 16) * cell + 1, y = (ch / 16 - 2) * cell + 1;
            glyph[ch] = {{x, y, int(g.bitmap.width), int(g.bitmap.rows)},
                         g.bitmap_left,
                         size - g.bitmap_top,
                         int(g.advance.x / 64)};
            for (int j = 0; j < int(g.bitmap.rows); j++)
                for (int i = 0; i < int(g.bitmap.width); i++)
                    pixels[(y + j) * w + x + i] |= Uint32(g.bitmap.buffer[j * g.bitmap.pitch + i]) << 24;
        }
        FT_Done_Face(face);
        tex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STATIC, w,
                                cell * (asciiRows + extraRows));
        if (!tex)
            throw std::runtime_error(SDL_GetError());
        SDL_Rect ascii{0, 0, w, h};
        SDL_UpdateTexture(tex, &ascii, pixels.data(), 4 * w);
        SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
    }
    // The ASCII region stays fixed. Rasterise each additional glyph once per size.
    const Glyph& lookup(Uint32 code, FT_Face cjk) {
        if (code < 128)
            return glyph[code];
        auto found = extra.find(code);
        if (found != extra.end())
            return found->second;
        int index = extra.size(), cell = 2 * size;
        if (!cjk || index >= columns * extraRows || !FT_Get_Char_Index(cjk, code) ||
            FT_Set_Pixel_Sizes(cjk, 0, size) || FT_Load_Char(cjk, code, FT_LOAD_RENDER))
            return glyph['?'];
        const auto& g = *cjk->glyph;
        const auto& bmp = g.bitmap;
        if (int(bmp.width) + 2 > cell || int(bmp.rows) + 2 > cell)
            return glyph['?'];
        SDL_Rect tile{index % columns * cell, (asciiRows + index / columns) * cell, cell, cell};
        std::vector<Uint32> pixels(cell * cell, 0x00ffffff);
        for (unsigned y = 0; y < bmp.rows; y++)
            for (unsigned x = 0; x < bmp.width; x++)
                pixels[(y + 1) * cell + x + 1] |= Uint32(bmp.buffer[y * bmp.pitch + x]) << 24;
        if (SDL_UpdateTexture(tex, &tile, pixels.data(), 4 * cell))
            throw std::runtime_error(SDL_GetError());
        Glyph result{{tile.x + 1, tile.y + 1, int(bmp.width), int(bmp.rows)},
                     g.bitmap_left,
                     size - g.bitmap_top,
                     int(g.advance.x / 64)};
        return extra.emplace(code, result).first->second;
    }
    ~Font() { SDL_DestroyTexture(tex); }
};
} // namespace

bool Menu::toggleLanguage(const SDL_Event& event, bool open) {
    if (event.type == SDL_KEYDOWN)
        return !event.key.repeat && event.key.keysym.sym == SDLK_5;
    if (!open || event.type != SDL_MOUSEBUTTONDOWN || event.button.button != SDL_BUTTON_LEFT)
        return false;
    SDL_Point cursor{event.button.x, event.button.y};
    return SDL_PointInRect(&cursor, &languageButton);
}

void Menu::adjust(Settings& c, Radio& radio, int d) {
    if (page == 0) {
        if (row == 0)
            adjustValue(c.fov, d, 45, 155);
        if (row == 1)
            adjustValue(c.tilt, d, -30, 75);
        if (row == 2)
            c.gray = !c.gray;
    } else if (page == 1) {
        if (row == 0) {
            auto devices = Radio::devices();
            int j = std::find(devices.begin(), devices.end(), c.device) - devices.begin();
            c.device = devices[wrap(j + d, devices.size())];
            radio.connect(c);
        } else if (row <= 8) {
            Axis& a = c.axes[(row - 1) / 2];
            if (row % 2) {
                int n = radio.attached() ? std::min(32, SDL_JoystickNumAxes(radio.joy)) : 8;
                int id = wrap(a.id + d, n);
                for (auto& other : c.axes)
                    if (other.id == id)
                        other.id = a.id;
                a.id = id;
            } else
                a.invert = !a.invert;
        } else if (row == 9)
            adjustValue(c.deadband, .005 * d, 0, .30);
        else {
            int& value = row == 10 ? c.startButton : c.resetButton;
            int other = row == 10 ? c.resetButton : c.startButton;
            int count = radio.attached() ? std::min(128, SDL_JoystickNumButtons(radio.joy)) : 32;
            value = std::clamp(value + d, -1, std::max(count - 1, -1));
            if (value == other && value >= 0)
                value = value + d < count ? value + d : -1;
        }
    } else if (row == 9)
        adjustValue(c.throttleExpo, .01 * d, 0, 1);
    else {
        auto& r = c.rates[row / 3];
        if (row % 3 == 0)
            adjustValue(r.center, d * 10, 0, r.maximum);
        if (row % 3 == 1)
            adjustValue(r.maximum, d * 10, std::max(r.center, 10.), 2000);
        if (row % 3 == 2)
            adjustValue(r.expo, .01 * d, 0, 1);
    }
}
void Menu::key(SDL_Keycode k, Settings& c, Radio& radio) {
    if (k >= SDLK_1 && k <= SDLK_3) {
        page = k - SDLK_1;
        row = 0;
    }
    if (k == SDLK_UP || k == SDLK_DOWN)
        row = wrap(row + (k == SDLK_UP ? -1 : 1), rows());
    if (k == SDLK_LEFT || k == SDLK_RIGHT)
        adjust(c, radio, k == SDLK_LEFT ? -1 : 1);
}
void Menu::click(int x, int y, Settings& c, Radio& radio) {
    if (y >= 116 && y < 160 && x >= 234 && x < 1044) {
        page = (x - 234) / 270;
        row = 0;
        return;
    }
    if (x < 243 || x >= 662 || y < 183 || y >= 183 + rows() * 33)
        return;
    row = (y - 183) / 33;
    if (x > 448)
        adjust(c, radio, x < 554 ? -1 : 1);
}

struct UI::Impl {
    SDL_Renderer* renderer;
    SDL_Texture* depthMap = nullptr;
    FT_Library lib{};
    FT_Face cjk{};
    std::vector<const Glyph*> lineGlyphs;
    std::map<int, Font> fonts;
    explicit Impl(SDL_Renderer* r) : renderer(r) {
        if (FT_Init_FreeType(&lib))
            throw std::runtime_error("FreeType init failed");
        // Noto CJK collection index 2 is the Simplified Chinese face.
        if (FT_New_Face(lib, "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2, &cjk) &&
            FT_New_Face(lib, "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2, &cjk)) {
            FT_Done_FreeType(lib);
            throw std::runtime_error("Install fonts-noto-cjk for the bilingual interface");
        }
        SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);
    }
    ~Impl() {
        if (depthMap)
            SDL_DestroyTexture(depthMap);
        fonts.clear();
        FT_Done_Face(cjk);
        FT_Done_FreeType(lib);
    }
    void color(Color c) { SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, c.a); }
    void rect(int x, int y, int w, int h, Color c) {
        SDL_Rect r{x, y, w, h};
        color(c);
        SDL_RenderFillRect(renderer, &r);
    }
    void line(int x, int y, int X, int Y, Color c) {
        color(c);
        SDL_RenderDrawLine(renderer, x, y, X, Y);
    }
    // Negative size selects the mono face for instruments and channel values.
    void text(int x, int y, int size, const std::string& s, Color c = white, double align = 0, int space = 0,
              bool shadow = false) {
        auto& f = fonts.try_emplace(size, renderer, lib, std::abs(size), size < 0).first->second;
        int w = 0;
        lineGlyphs.clear();
        for (auto it = s.begin(); it != s.end();) {
            const auto& g = f.lookup(utf8::next(it, s.end()), cjk);
            w += g.advance + space;
            lineGlyphs.push_back(&g);
        }
        x -= int(align * (w - space));
        for (int pass = shadow; pass >= 0; pass--) {
            auto col = pass ? Color{4, 15, 30, 180} : c;
            SDL_SetTextureColorMod(f.tex, col.r, col.g, col.b);
            SDL_SetTextureAlphaMod(f.tex, col.a);
            int pen = x;
            for (auto* ptr : lineGlyphs) {
                const auto& g = *ptr;
                SDL_Rect dst{pen + g.x + pass, y + g.y + pass * 2, g.src.w, g.src.h};
                if (g.src.w)
                    SDL_RenderCopy(renderer, f.tex, &g.src, &dst);
                pen += g.advance + space;
            }
        }
    }
    void stick(int x, int y, double a, double b) {
        rect(x - 31, y - 31, 63, 63, {5, 20, 37, 148});
        for (int i : {-1, 1})
            for (int j : {-1, 1}) {
                line(x + 31 * i, y + 31 * j, x + 21 * i, y + 31 * j, dim);
                line(x + 31 * i, y + 31 * j, x + 31 * i, y + 21 * j, dim);
            }
        line(x, y - 28, x, y + 28, {181, 212, 231, 95});
        line(x - 28, y, x + 28, y, {181, 212, 231, 95});
        int xx = x + int(27 * a), yy = y - int(27 * b);
        rect(xx - 3, yy - 3, 7, 7, mint);
        rect(xx - 2, yy - 2, 5, 5, white);
    }
    SDL_Rect gateLabel{};
    void marker(const Race& race, const Settings& c) {
        gateLabel = {};
        if (race.passed >= int(race.course.gates.size()))
            return;
        const auto& gate = race.course.gates[race.passed];
        V target = gate.center - race.body.p;
        double dist = target.norm();
        target.z() += gate.height / 2 + race.course.bar;
        View view = viewpoint(race, c);
        auto dot = [&](float* a) { return target.dot(Eigen::Map<Eigen::Vector3f>(a).cast<double>()); };
        double z = dot(view.forward), u = dot(view.right), v = -dot(view.up);
        double f = 640 / std::tan(c.fov * rad / 2);
        if (z <= 0 || std::abs(u * f) > 570 * z || std::abs(v * f) > 225 * z) {
            if (z <= 0 || std::abs(u * f) > 570 * z) {
                int sign = u < 0 ? -1 : 1;
                int x = 640 + sign * 585;
                for (int i = 0; i < 4; i++) {
                    line(x + sign * i, 360, x + sign * (i - 10), 348, mint);
                    line(x + sign * i, 360, x + sign * (i - 10), 372, mint);
                }
                text(x, 380, -14, fmt("%.0fm", dist), white, .5, 0, true);
            }
            return;
        }
        int x = 640 + int(f * u / z), y = 360 + int(f * v / z) - 13;
        gateLabel = {x - 42, y - 34, 84, 40};
        rect(x - 38, y - 30, 76, 24, {6, 24, 40, 210});
        text(x, y - 27, -14, fmt("%.1f m", dist), mint, .5);
        for (int j = 0; j < 6; j++)
            line(x - 6 + j, y - 5 + j, x + 6 - j, y - 5 + j, mint);
    }
    void launchPad(const Race& race, const Settings& cfg, const Radio& radio) {
        const Labels tr{cfg.chinese};
        const M& r = race.body.R;
        // ZYX attitude in the simulator frame, independent of camera tilt.
        auto degrees = [](double angle) { return std::round(angle / rad * 10.) / 10. + 0.; };
        double roll = degrees(std::atan2(r(2, 1), r(2, 2)));
        double pitch = degrees(std::atan2(-r(2, 0), std::hypot(r(0, 0), r(1, 0))));
        double yaw = degrees(std::atan2(r(1, 0), r(0, 0)));
        rect(388, 563, 504, 77, {6, 20, 35, 225});
        text(640, 570, -15,
             fmt(tr("ROLL %6.1f°    PITCH %6.1f°    YAW %6.1f°", "横滚 %6.1f°    俯仰 %6.1f°    偏航 %6.1f°"),
                 roll, pitch, yaw),
             white, .5);
        const auto accent = race.lowSeen ? mint : dim;
        rect(398, 597, 116, 33, accent);
        text(456, 604, 14, tr("LAUNCH PAD", "起飞台"), ink, .5, 1);
        std::string prompt;
        if (radio.attached()) {
            if (!radio.mapped(cfg))
                prompt = tr("Check axis mapping in Setup", "请在设置中检查遥控器通道映射");
            else if (!race.lowSeen)
                prompt = fmt(tr("Lower throttle to %.0f%% or less", "油门拉低至 %.0f%% 或以下"),
                             100 * lowThrottle);
            else
                prompt = fmt(tr("Raise throttle to %.0f%% to launch", "推高油门至 %.0f%% 起飞并计时"),
                             std::ceil(100 * releaseThrottle(cfg.model)));
        } else {
            prompt = race.lowSeen ? tr("W   Launch and start timer", "按 W 推高油门，起飞并计时")
                                  : tr("S   Throttle down, then W to launch", "先按 S 降低油门，再按 W 起飞");
        }
        text(700, 604, 15, prompt, race.lowSeen ? mint : white, .5);
    }
    void speedControl(bool pad, float speed, bool enabled) {
        const auto bar = Menu::speedBar(pad);
        rect(bar.x, bar.y, bar.w, bar.h, {8, 26, 43, 215});
        const int y = bar.y + bar.h / 2 - 9;
        for (bool up : {false, true}) {
            const auto b = Menu::speedButton(pad, up);
            const bool limit = up ? speed >= Spectator::maxRaceSpeed : speed <= Spectator::minRaceSpeed;
            rect(b.x, b.y, b.w, b.h, {28, 65, 81, 255});
            text(b.x + b.w / 2, y, -15, up ? "0 +" : "9 −", limit ? dim : mint, .5);
        }
        text(bar.x + bar.w / 2, y, -15, fmt("%.1f m/s", speed), enabled ? orange : dim, .5);
    }
    void raceGaps(const Race& player, const Race& other, Labels tr) {
        const auto box = Menu::standings;
        const int x = box.x, y = 174, right = x + box.w - 12;
        const auto us = player.gatesCleared(), them = other.gatesCleared();
        const auto common = std::min(us, them);
        const auto ours = player.gateTime(common), theirs = other.gateTime(common);
        const auto& leader = us > them ? player : other;
        const auto& chaser = us > them ? other : player;
        const auto pending = leader.gateTime(common + 1);
        const bool live = pending && (player.phase == Phase::Flying || player.phase == Phase::Paused) &&
                          (chaser.phase == Phase::Flying || chaser.phase == Phase::Paused);
        auto gateLabelText = [&](uint64_t n) {
            return tr("GATE ", "第 ") + std::to_string(n) + tr("", " 门");
        };
        rect(x, y, box.w, live ? 92 : 64, {8, 26, 43, 215});
        const double gap = player.progressMeters() - other.progressMeters();
        const bool even = std::abs(gap) < .05;
        const Color color = even ? white : gap > 0 ? mint : orange;
        text(x + 12, y + 8, 15,
             even      ? tr("LEVEL", "并排")
             : gap > 0 ? tr("AHEAD", "领先")
                       : tr("BEHIND", "落后"),
             color);
        text(right, y + 6, -19, fmt("%.1f m", std::abs(gap)), color, 1);
        line(x + 12, y + 33, right, y + 33, {77, 106, 122, 180});
        if (ours && theirs) {
            const double delta = *theirs - *ours;
            const bool tied = std::abs(delta) < .0005;
            text(x + 12, y + 39, 14, gateLabelText(common), dim);
            const auto label = tied ? tr("TIE", "同时") : delta > 0 ? tr("EARLY", "快") : tr("LATE", "慢");
            text(right, y + 39, -14, label + fmt(" %.3f s", std::abs(delta)),
                 tied        ? white
                 : delta > 0 ? mint
                             : orange,
                 1);
        } else if (player.chasing() && common <= chaseLead) {
            text(x + 12, y + 39, 14, tr("SPLITS FROM", "过门时差"), dim);
            text(right, y + 39, 14, gateLabelText(chaseLead + 1) + tr("", "起"), white, 1);
        } else {
            text(x + 12, y + 39, 14, tr("GATE SPLIT", "过门时间差"), dim);
            text(right, y + 39, -14, "--", dim, 1);
        }
        // The next unmatched gate gives a running lower bound, never a final split.
        if (live) {
            const double elapsed = std::max(0., chaser.ticks * dt - *pending);
            text(x + 12, y + 66, 14, tr("LIVE G", "计时中 G") + std::to_string(common + 1), dim);
            const auto label = us > them ? tr("EARLY", "快") : tr("LATE", "慢");
            text(right, y + 66, -14, label + fmt(" >%.2f s", std::floor(elapsed * 100.) / 100.),
                 us > them ? mint : orange, 1);
        }
    }
    void rivalHud(const Race& player, const Settings& cfg, const Spectator* rival, float raceSpeed) {
        const Labels tr{cfg.chinese};
        if (player.chasing() && rival) {
            const auto gap = rival->race.score > player.score ? rival->race.score - player.score : 0;
            const auto label =
                gap ? tr("AI  +", "AI 领先 ") + std::to_string(gap) + tr(gap == 1 ? " GATE" : " GATES", " 门")
                    : std::string(tr("SAME LEG", "同一赛段"));
            text(1244, 25, -22, label, gap ? orange : mint, 1, 0, true);
            text(1244, 62, -14, fmt(tr("SEED %u", "种子 %u"), player.course.seed), dim, 1, 0, true);
        }
        if (player.phase == Phase::OnPad) {
            const auto box = Menu::rivalButton;
            const int x = box.x, y = box.y;
            rect(x, y, box.w, box.h, rival ? Color{66, 42, 34, 240} : Color{8, 26, 43, 225});
            rect(x, y, 3, box.h, orange);
            if (!player.chasing()) {
                rect(x + 9, y + 6, 28, 26, {28, 65, 81, 255});
                text(x + 23, y + 10, -15, "8", mint, .5);
            }
            text(x + (player.chasing() ? 18 : 46), y + 10, 15, tr("AI Rival", "AI 对手"), white);
            text(x + box.w - 12, y + 10, 14, rival ? tr("ON", "开启") : tr("OFF", "关闭"),
                 rival ? orange : dim, 1);
            speedControl(true, raceSpeed, rival != nullptr);
            return;
        }
        if (!rival)
            return;
        const auto& other = rival->race;
        const bool out = other.phase == Phase::Crashed;
        const bool done = other.phase == Phase::Finished;
        const bool ended = player.phase == Phase::Finished || player.phase == Phase::Crashed;
        const auto us = player.gatesCleared(), them = other.gatesCleared();
        const auto box = Menu::standings;
        const int x = box.x, y = box.y;
        rect(x, y, box.w, box.h, {8, 26, 43, 215});
        text(x + 12, y + 10, 14, tr("YOU", "玩家"), mint);
        text(x + 98, y + 9, -17, std::to_string(us), white, 1);
        rect(x + 111, y + 10, 1, 18, {86, 110, 129, 230});
        text(x + 124, y + 10, 14, "AI", orange);
        text(x + box.w - 12, y + 9, -17, std::to_string(them), white, 1);
        raceGaps(player, other, tr);
        if (!done && !out && !ended) {
            speedControl(false, raceSpeed, true);
        } else {
            const auto bar = Menu::speedBar(false);
            rect(bar.x, bar.y, bar.w, bar.h, {8, 26, 43, 215});
            const auto state =
                done ? fmt(tr("AI finish  %.2fs", "AI 完赛  %.2fs"), double(other.ticks) / (fps * steps))
                : out ? std::string(rival->missed ? tr("AI missed", "AI 漏门") : tr("AI crashed", "AI 撞机"))
                      : fmt(tr("AI target  %.1f m/s", "AI 目标  %.1f m/s"), raceSpeed);
            text(bar.x + bar.w / 2, bar.y + 7, -14, state, orange, .5);
        }
        if (ended) {
            if (player.chasing())
                return;
            int result = (us > them) - (us < them);
            if (!player.endless) {
                if (player.phase == Phase::Finished)
                    result = !done ? 1 : (player.ticks < other.ticks) - (player.ticks > other.ticks);
                else if (!out)
                    result = -1;
            }
            const char* title = result > 0   ? tr("YOU WIN", "玩家获胜")
                                : result < 0 ? tr("AI WINS", "AI 获胜")
                                             : tr("DRAW", "平局");
            rect(444, 442, 392, 44, {5, 17, 32, 226});
            text(640, 453, 17,
                 std::string(title) + "     " + tr("YOU ", "玩家 ") + std::to_string(us) + "   /   AI " +
                     std::to_string(them),
                 result < 0 ? orange : mint, .5);
            return;
        }
        if (out || done)
            return;
        // Project the label using the player's actual lens, including its tilt.
        const V offset = other.worldPosition() - player.worldPosition();
        const auto view = viewpoint(player, cfg);
        auto dot = [&](const float* a) {
            return offset.dot(Eigen::Map<const Eigen::Vector3f>(a).cast<double>());
        };
        const double z = dot(view.forward), distance = offset.norm();
        if (z < .45 || distance > 100)
            return;
        const double scale = 640 / std::tan(cfg.fov * rad / 2) / z;
        const int px = 640 + int(scale * dot(view.right));
        const int center = 360 - int(scale * dot(view.up));
        const int gap = int(scale * .16) + 16;
        int py = center - gap;
        const SDL_Rect label{px - 47, py - 26, 94, 32};
        const bool below = SDL_HasIntersection(&label, &gateLabel) || py < 106;
        if (below)
            py = center + gap + 26;
        if (px < 59 || px > 1221 || py < 106 || py > 664 || (px < 310 && py < 296))
            return;
        rect(px - 47, py - 26, 94, 22, {22, 18, 23, 210});
        text(px, py - 24, -14, fmt("AI %.1fm", distance), orange, .5);
        const int edge = below ? py - 30 : py;
        const int tip = edge + (below ? -5 : 5);
        line(px - 5, edge, px, tip, orange);
        line(px, tip, px + 5, edge, orange);
    }
    void hud(const Race& race, const Settings& cfg, const Radio& radio, Sticks input, int hz) {
        const Labels tr{cfg.chinese};
        for (int i = 0; i < 116; i++) {
            Uint8 a = Uint8(140 * (1 - i / 116.) * (1 - i / 116.));
            rect(0, i, 1280, 1, {3, 14, 30, a});
            rect(0, 719 - i, 1280, 1, {3, 14, 30, a});
        }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 6; j++)
                line(34 + i * 10 + j, 50, 43 + i * 10 + j, 31, i == 2 ? white : mint);
        text(80, 27, 21, "DIFF FPV", white, 0, 2, true);
        text(36, 60, -14,
             radio.attached() ? tr("ACRO  /  USB", "特技模式  /  USB 遥控器")
                              : tr("ACRO  /  KEYBOARD", "特技模式  /  键盘"),
             mint, 0, 0, true);
        auto clockText = [](uint64_t ticks) {
            const auto ms = (ticks * 1000 + fps * steps / 2) / (fps * steps);
            return fmt("%02llu:%02d.%03d", static_cast<unsigned long long>(ms / 60000), int(ms / 1000 % 60),
                       int(ms % 1000));
        };
        const auto elapsed = clockText(race.ticks);
        const auto remaining = chaseLimit - std::min(chaseLimit, race.ticks);
        const bool urgent = race.chasing() && remaining <= 15 * fps * steps;
        text(640, 24, -30, race.chasing() ? clockText(remaining) : elapsed, urgent ? orange : white, .5, 0,
             true);
        int n = race.course.gates.size();
        if (race.chasing()) {
            text(640, 62, -13, tr("CHASE  /  TIME LEFT", "追逐模式  /  剩余时间"), urgent ? orange : mint, .5,
                 1, true);
        } else if (race.endless) {
            text(640, 62, -13, fmt(tr("ENDLESS  /  SEED %u", "无限模式  /  种子 %u"), race.course.seed), mint,
                 .5, 1, true);
            text(1244, 24, -26, tr("SCORE  ", "得分  ") + std::to_string(race.score), mint, 1, 0, true);
            auto records = tr("LAST  ", "上次  ") + std::to_string(race.scores.last) +
                           tr("    BEST  ", "    最高  ") + std::to_string(race.scores.best);
            text(1244, 61, -15, records, white, 1, 0, true);
        } else {
            text(640, 62, -13,
                 race.course.random ? fmt(tr("SEED  %u", "随机种子  %u"), race.course.seed)
                                    : tr("GATE SPRINT", "穿门竞速"),
                 dim, .5, 2, true);
            text(1244, 28, -21,
                 fmt(tr("GATE  %02d / %02d", "赛道门  %02d / %02d"), std::min(n, race.passed + 1), n), white,
                 1, 0, true);
            for (int i = 0; i < n; i++) {
                int a = i * 182 / n, b = (i + 1) * 182 / n;
                rect(1062 + a, 65, b - a - 1, 5,
                     i < race.passed ? mint : (i == race.passed ? white : Color{184, 212, 233, 108}));
            }
        }
        marker(race, cfg);
        for (int i : {-1, 1}) {
            rect(640 + i * 15 - 6, 359, 13, 3, {0, 0, 0, 135});
            rect(640 + i * 15 - 5, 359, 11, 2, white);
        }
        rect(638, 358, 5, 5, ink);
        rect(639, 359, 3, 3, mint);
        text(36, 558, -34, fmt("%.1f", race.body.v.norm()), white, 0, 0, true);
        text(36 + (race.body.v.norm() < 9.95 ? 71 : 92), 575, 13, "M/S", mint, 0, 1, true);
        text(38, 608, -16, fmt(tr("ALT  %5.1f m", "高度  %5.1f m"), race.body.p.z()), white, 0, 0, true);
        text(38, 637, -16, fmt(tr("THR    %3.0f %%", "油门    %3.0f %%"), 100 * input.throttle), white, 0, 0,
             true);
        for (int i = 0; i < 24; i++)
            rect(39 + 6 * i, 668, 4, 10, i < int(24 * input.throttle + .5) ? mint : Color{158, 197, 221, 96});
        stick(1129, 620, input.yaw, input.throttle * 2 - 1);
        stick(1213, 620, input.roll, input.pitch);
        text(1245, 665, -13, fmt(tr("%.0f FOV  /  %d FPS", "视场角 %.0f°  /  %d FPS"), cfg.fov, hz), dim, 1,
             0, true);
        auto phase = race.phase;
        if (phase != Phase::Flying) {
            const auto mode = Menu::modeButton(phase == Phase::OnPad);
            rect(mode.x, mode.y, mode.w, mode.h, {8, 26, 43, 215});
            rect(mode.x + 7, mode.y + 6, 42, 26, {28, 65, 81, 255});
            text(mode.x + 28, mode.y + 10, -15, "6", mint, .5);
            text(mode.x + 129, mode.y + 10, 15,
                 race.endless ? tr("GATE SPRINT", "返回竞速") : tr("ENDLESS", "无限模式"), white, .5, 1);
            const auto chase = Menu::chaseButton(phase == Phase::OnPad);
            rect(chase.x, chase.y, chase.w, chase.h,
                 race.chasing() ? Color{68, 42, 29, 240} : Color{8, 26, 43, 215});
            rect(chase.x + 7, chase.y + 6, 42, 26, {28, 65, 81, 255});
            text(chase.x + 28, chase.y + 10, -15, "P", mint, .5);
            text(chase.x + 123, chase.y + 10, 15,
                 race.chasing() ? tr("EXIT CHASE", "退出追逐") : tr("CHASE", "追逐模式"), orange, .5, 1);
            if (phase == Phase::Crashed || phase == Phase::Finished) {
                bool crash = phase == Phase::Crashed;
                rect(0, 288, 1280, 144, {5, 17, 32, 211});
                if (race.chasing()) {
                    const bool won = race.chase == Chase::Caught;
                    const auto title = won     ? tr("YOU WIN  /  AI CAUGHT", "玩家获胜  /  已追上 AI")
                                       : crash ? tr("AI WINS  /  CRASH", "AI 获胜  /  撞机")
                                               : tr("AI WINS  /  TIME UP", "AI 获胜  /  时间耗尽");
                    text(640, 310, 32, title, won ? mint : orange, .5, 2);
                    text(640, 371, -18,
                         tr("TIME  ", "用时  ") + elapsed + tr("    GATES  ", "    过门  ") +
                             std::to_string(race.score),
                         white, .5);
                } else if (race.endless) {
                    const auto result = tr("FINAL SCORE   ", "最终得分   ") + std::to_string(race.score);
                    text(640, 310, 32, result, mint, .5, 2);
                    auto detail = tr("TIME  ", "用时  ") + elapsed +
                                  (race.newBest ? tr("    NEW BEST", "    刷新纪录")
                                                : tr("    BEST  ", "    历史最高  ") +
                                                      std::to_string(race.scores.best));
                    text(640, 371, -18, detail, white, .5);
                } else {
                    text(640, 315, 32, crash ? tr("CRASHED", "已撞机") : tr("FINISH", "完成赛道"),
                         crash ? orange : mint, .5, 4);
                    text(640, 371, -18,
                         fmt(tr("%d / %d GATES    ", "通过 %d / %d 道门    "), race.passed, n) + elapsed,
                         white, .5);
                }
            }
            if (phase == Phase::OnPad) {
                if (race.chasing()) {
                    rect(360, 147, 560, 34, {8, 26, 43, 205});
                    text(640, 154, 15,
                         tr("Catch the AI in 3 minutes. Crash or time out and you lose.",
                            "3 分钟内按顺序穿门追上 AI，撞机或超时则 AI 获胜"),
                         white, .5);
                }
                launchPad(race, cfg, radio);
            } else {
                bool reset = phase == Phase::Crashed || phase == Phase::Finished;
                rect(524, 584, 232, 46, mint);
                rect(534, 593, reset ? 34 : 76, 28, ink);
                text(reset ? 551 : 572, 598, -15, reset ? "R" : tr("SPACE", "空格"), white, .5);
                text(reset ? 655 : 682, 597, 16, reset ? tr("RESTART", "重新开始") : tr("RESUME", "继续飞行"),
                     ink, .5, 2);
                if (radio.attached() && !radio.mapped(cfg))
                    text(640, 535, 16,
                         tr("Check radio axis mapping in Setup", "请在设置中检查遥控器通道映射"), orange, .5,
                         0, true);
            }
            text(640, 655, -15,
                 tr("R  Reset     N  Random     C  Course     4  AI Pilot     TAB  Setup     5  中文",
                    "R  重置     N  随机赛道     C  载入赛道     4  AI 观战     TAB  设置     5  English"),
                 white, .5, 0, true);
        }
    }
    void spectate(const Spectator&, SDL_Texture*, int);
    void trajectory(const Spectator&);
    void setup(const Menu&, const Settings&, const Radio&, Sticks);
};

void UI::Impl::setup(const Menu& m, const Settings& c, const Radio& radio, Sticks input) {
    const Labels tr{c.chinese};
    const char* axes[] = {tr("Roll", "横滚"), tr("Pitch", "俯仰"), tr("Throttle", "油门"), tr("Yaw", "偏航")};
    const char* rates[] = {axes[0], axes[1], axes[3]};
    const char* tabs[] = {tr("CAMERA", "相机"), tr("RADIO", "遥控器"), tr("RATES", "速率曲线")};
    rect(0, 0, 1280, 720, {1, 10, 22, 135});
    rect(215, 55, 850, 610, {9, 22, 37, 247});
    rect(215, 55, 850, 3, mint);
    text(245, 75, 22, tr("FLIGHT SETUP", "飞行设置"), white, 0, 2);
    text(1035, 79, -14, tr("TAB   SAVE & CLOSE", "TAB   保存并关闭"), mint, 1);
    const auto& lang = Menu::languageButton;
    rect(lang.x, lang.y, lang.w, lang.h, {28, 65, 81, 255});
    text(lang.x + lang.w / 2, lang.y + 9, -15, tr("5   简体中文", "5   English"), mint, .5);
    for (int i = 0; i < 3; i++) {
        rect(234 + i * 270, 116, 268, 44, i == m.page ? mint : Color{27, 48, 69, 255});
        text(369 + i * 270, 129, -16, fmt("%d   %s", i + 1, tabs[i]), i == m.page ? ink : dim, .5, 1);
    }
    int index = 0;
    auto field = [&](std::string title, std::string val) {
        int y = 183 + index * 33;
        bool sel = m.row == index++;
        if (sel) {
            rect(243, y, 419, 32, {28, 65, 81, 255});
            rect(243, y, 3, 32, mint);
        }
        text(257, y + 7, 14, title, sel ? mint : white);
        text(466, y + 6, -16, "<", dim, .5);
        text(554, y + 7, -14, val, sel ? mint : white, .5);
        text(645, y + 6, -16, ">", dim, .5);
    };
    line(682, 182, 682, 588, {63, 89, 111, 255});
    if (m.page == 0) {
        field(tr("Horizontal FOV", "水平视场角"), fmt(tr("%.0f deg", "%.0f°"), c.fov));
        field(tr("Camera tilt", "镜头仰角"), fmt(tr("%+.0f deg", "%+.0f°"), c.tilt));
        field(tr("Display", "显示模式"), c.gray ? tr("DEPTH", "深度图") : tr("COURSE", "彩色赛道"));
        text(711, 193, -16, tr("PINHOLE CAMERA", "针孔相机"), mint, 0, 1);
        text(711, 233, -16, fmt("%d x %d   /   60 Hz", c.width, c.height));
        text(711, 267, -15,
             fmt(tr("Vertical FOV   %.1f deg", "垂直视场角   %.1f°"),
                 2 * atan(tan(c.fov * rad / 2) * 9 / 16) / rad),
             dim);
        text(711, 297, -15,
             fmt(tr("Focal length   %.1f px", "焦距         %.1f 像素"), .5 * c.width / tan(c.fov * rad / 2)),
             dim);
        for (int i = 0; i < 2; i++) {
            int x = 790 + i * 146;
            double angle = i ? atan(tan(c.fov * rad / 2) * 9 / 16) : c.fov * rad / 2;
            double tilt = i ? c.tilt * rad : 0;
            for (int j = -1; j <= 1; j++) {
                double a = tilt + j * angle;
                line(x, 489, x + int(70 * sin(a)), 489 - int(70 * cos(a)), j ? mint : dim);
            }
            rect(x - 4, 485, 9, 9, white);
            text(x, 549, -14, i ? tr("SIDE", "侧视图") : tr("TOP", "俯视图"), dim, .5);
        }
        text(252, 330, -14, tr("W / S      Throttle up / down", "W / S      增加 / 减少油门"), dim);
        text(252, 362, -14, tr("A / D      Yaw left / right", "A / D      向左 / 向右偏航"), dim);
        text(252, 394, -14, tr("ARROWS     Pitch / roll", "方向键     俯仰 / 横滚"), dim);
        text(252, 426, -14, tr("H          Hover thrust", "H          恢复悬停推力"), dim);
        text(252, 458, -14, tr("L SHIFT    Faster rotation", "左 Shift   加大舵量"), dim);
        text(252, 490, -14, tr("G          Toggle depth", "G          切换深度图"), dim);
        text(252, 522, -14, tr("7          Fullscreen", "7          切换全屏"), dim);
        text(252, 554, -14, tr("O          In-flight OSD", "O          显示 / 隐藏飞行信息"), dim);
    } else if (m.page == 1) {
        field(tr("Input device", "输入设备"), c.device == "auto"       ? tr("auto", "自动识别")
                                              : c.device == "keyboard" ? tr("keyboard", "键盘")
                                                                       : shorten(c.device, 17));
        for (int i = 0; i < 4; i++) {
            auto& a = c.axes[i];
            field(std::string(axes[i]) + tr(" axis", "通道"), fmt(tr("AXIS %d", "轴 %d"), a.id));
            field(tr("   Invert", "   反向"), a.invert ? tr("YES", "是") : tr("NO", "否"));
        }
        field(tr("Stick deadband", "摇杆死区"), fmt("%.1f %%", 100 * c.deadband));
        field(tr("Pause / resume", "暂停 / 继续"),
              c.startButton < 0 ? tr("OFF", "未绑定") : fmt(tr("BTN %d", "按钮 %d"), c.startButton));
        field(tr("Reset", "重置"),
              c.resetButton < 0 ? tr("OFF", "未绑定") : fmt(tr("BTN %d", "按钮 %d"), c.resetButton));
        text(710, 193, -16, tr("LIVE INPUT", "实时输入"), mint, 0, 1);
        text(710, 226, -14,
             radio.attached() ? shorten(SDL_JoystickName(radio.joy), 36)
                              : tr("Keyboard  /  No radio selected", "键盘  /  未连接遥控器"));
        stick(808, 306, input.yaw, 2 * input.throttle - 1);
        stick(924, 306, input.roll, input.pitch);
        if (radio.attached()) {
            int n = std::min(8, SDL_JoystickNumAxes(radio.joy));
            for (int i = 0; i < n; i++) {
                int y = 355 + i * 24;
                double x = radio.axis(i);
                text(713, y, -13, fmt(tr("AXIS %d", "轴 %d"), i), dim);
                rect(780, y + 5, 170, 5, {40, 69, 91, 255});
                rect(865 + int(std::min(x, 0.) * 85), y + 5, int(std::abs(x) * 85), 5, mint);
                text(1030, y, -13, fmt("%+.2f", x), white, 1);
            }
            std::string button = tr("Move a stick or press a button", "拨动摇杆或按下按钮");
            for (int i = 0; i < SDL_JoystickNumButtons(radio.joy); i++)
                if (SDL_JoystickGetButton(radio.joy, i))
                    button = fmt(tr("BTN %d", "按钮 %d"), i);
            text(710, 559, -14,
                 radio.mapped(c) ? button : tr("Invalid axis for this device", "所选轴超出设备范围"),
                 radio.mapped(c) ? dim : orange);
        } else {
            text(710, 374, -14, tr("EdgeTX   /   USB Joystick", "EdgeTX   /   USB 摇杆模式"), mint);
            text(710, 409, -14, tr("Select your transmitter above.", "请在输入设备中选择遥控器。"), dim);
            text(710, 434, -14, tr("Default axis order is AETR.", "默认通道顺序为 AETR。"), dim);
        }
    } else {
        for (int i = 0; i < 3; i++) {
            auto& r = c.rates[i];
            field(std::string(rates[i]) + tr(" center", "中心灵敏度"),
                  fmt(tr("%.0f deg/s", "%.0f°/s"), r.center));
            field(tr("   Maximum", "   最大角速度"), fmt(tr("%.0f deg/s", "%.0f°/s"), r.maximum));
            field(tr("   Expo", "   指数曲线"), fmt("%.0f %%", r.expo * 100));
        }
        field(tr("Throttle expo", "油门指数曲线"), fmt("%.0f %%", c.throttleExpo * 100));
        bool thr = m.row == 9;
        auto& r = c.rates[std::min(2, m.row / 3)];
        text(710, 193, -16,
             thr ? tr("THROTTLE", "油门曲线") : tr("ACTUAL RATES", "角速度曲线  /  Actual Rates"), mint, 0,
             1);
        text(710, 235, -15,
             thr ? tr("Thrust  /  100 %", "推力  /  100 %")
                 : fmt(tr("%s  /  %.0f deg/s", "%s  /  %.0f°/s"), rates[m.row / 3], r.maximum));
        auto val = [&](double x) { return thr ? throttleCurve(x, c.throttleExpo) : r.apply(x) / r.maximum; };
        for (int i = 0; i <= 4; i++) {
            line(717, 290 + 54 * i, 1021, 290 + 54 * i, {44, 68, 89, 255});
            line(717 + 76 * i, 290, 717 + 76 * i, 506, {44, 68, 89, 255});
        }
        for (int i = 0; i <= 304; i++)
            rect(716 + i, 505 - int(216 * val(i / 304.)), 3, 3, mint);
        text(717, 521, -13, "0", dim);
        text(1021, 521, -13, tr("100% STICK", "满杆 100%"), dim, 1);
        text(717, 556, -14,
             thr ? fmt(tr("Midpoint   %.0f %%", "中点推力   %.0f %%"), 100 * val(.5))
                 : fmt(tr("Half stick   %.1f deg/s", "半杆角速度   %.1f°/s"), r.apply(.5)),
             white);
    }
    text(640, 615, -14,
         tr("1 / 2 / 3   Page       UP / DOWN   Select       LEFT / RIGHT   Adjust",
            "1 / 2 / 3   切换页面       上 / 下   选择       左 / 右   调整"),
         dim, .5);
}
UI::UI(SDL_Renderer* r) : impl(std::make_unique<Impl>(r)) {}
UI::~UI() = default;
void UI::draw(const Race& race, const Settings& c, const Radio& radio, Sticks input, const Menu& m, int hz,
              const Spectator* rival, float raceSpeed) {
    if (m.open)
        impl->setup(m, c, radio, input);
    else {
        impl->hud(race, c, radio, input, hz);
        impl->rivalHud(race, c, rival, raceSpeed);
    }
}

void UI::spectate(const Spectator& ai, SDL_Texture* image, int hz) {
    impl->spectate(ai, image, hz);
}

void UI::Impl::trajectory(const Spectator& ai) {
    const Race& race = ai.race;
    const Labels tr{ai.cfg.chinese};
    const V& p = race.body.p;
    const int axis = ai.profile ? 2 : 1;
    rect(20, 530, 800, 136, ink);
    text(38, 539, 15,
         ai.profile ? tr("FLIGHT PATH   /   SIDE", "飞行轨迹   /   侧视")
                    : tr("FLIGHT PATH   /   TOP", "飞行轨迹   /   俯视"));
    line(393, 551, 416, 551, mint);
    line(393, 550, 416, 550, mint);
    text(426, 540, 14, fmt(tr("Last %d s", "最近 %d 秒"), Spectator::seconds), dim);
    rect(558, 545, 4, 12, orange);
    text(574, 540, 14, tr("Next gate", "目标门"), dim);
    text(802, 540, 14, tr("V   Change view", "V   切换视角"), mint, 1);

    // Maintain a fixed horizontal scale, expanding the vertical span on sharp turns.
    const SDL_Rect plot{34, 568, 772, 90};
    SDL_RenderSetClipRect(renderer, &plot);
    const double sx = 10, center = ai.profile ? ai.cfg.generator.height / 2 + .5 : p.y();
    double range = ai.profile ? 2.6 : 4.5;
    for (const V& q : ai.trail)
        range = std::max(range, std::abs(q[axis] - center) + .6);
    for (const auto& gate : race.course.gates)
        if (gate.center.x() - p.x() < 23)
            range = std::max(range, std::abs(gate.center[axis] - center) + 2.1);
    double sy = 43 / range;
    auto x = [&](const V& q) { return 574 + int(std::round((q.x() - p.x()) * sx)); };
    auto y = [&](const V& q) { return 612 - int(std::round((q[axis] - center) * sy)); };
    const Color grid{27, 48, 64, 255};
    for (int i = (574 - int(std::round(p.x() * sx))) % 50; i < 806; i += 50)
        line(i, 568, i, 657, grid);
    for (int i = -2; i <= 2; i++)
        line(34, 612 + 20 * i, 805, 612 + 20 * i, grid);
    for (int i = 0; i < int(race.course.gates.size()); i++) {
        const auto& gate = race.course.gates[i];
        int u = x(gate.center), v = y(gate.center);
        if (u < 20 || u > 820)
            continue;
        int half = int(sy * (ai.profile ? gate.height : gate.width) / 2);
        int lean = ai.profile ? 0 : int(sx * std::sin(gate.yaw) * gate.width / 2);
        Color col = i == race.passed ? orange : (i < race.passed ? dim : white);
        line(u - lean, v - half, u + lean, v + half, {col.r, col.g, col.b, 125});
        for (int j : {-1, 1})
            rect(u + j * lean - 3, v + j * half - 2, 7, 5, col);
    }
    // Downsample only the drawn polyline, keeping one measured pose per 60 Hz frame.
    auto segment = [&](const V& a, const V& b) {
        for (int dy = -1; dy <= 1; dy++)
            line(x(a), y(a) + dy, x(b), y(b) + dy, mint);
    };
    size_t last = 0;
    for (size_t i = 1; i < ai.trail.size(); i++) {
        if (x(ai.trail[i]) != x(ai.trail[last]) || y(ai.trail[i]) != y(ai.trail[last])) {
            segment(ai.trail[last], ai.trail[i]);
            last = i;
        }
    }
    double angle = std::atan2(race.body.R(axis, 0) * sy, race.body.R(0, 0) * sx);
    for (int k = 0; k <= 13; k++) {
        int u = x(p) + int((9 - k) * cos(angle)), v = y(p) - int((9 - k) * sin(angle));
        int dx = int(0.45 * k * sin(angle)), dy = int(0.45 * k * cos(angle));
        line(u - dx, v - dy, u + dx, v + dy, white);
    }
    SDL_RenderSetClipRect(renderer, nullptr);
}

void UI::Impl::spectate(const Spectator& ai, SDL_Texture* image, int hz) {
    const Labels tr{ai.cfg.chinese};
    const auto& race = ai.race;
    const bool live = race.phase == Phase::Flying;
    rect(0, 0, 1280, 720, {4, 13, 23, 255});
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 5; j++)
            line(21 + 9 * i + j, 41, 31 + 9 * i + j, 22, i == 2 ? white : mint);
    text(68, 16, 21, "DIFF FPV", white, 0, 2);
    text(221, 19, 18, tr("AI SPECTATOR", "AI 观战"), mint);
    text(409, 21, -15, shorten(ai.name, 24), dim);
    text(790, 21, -15, fmt(tr("SEED %u", "种子 %u"), race.course.seed), dim, 1);
    text(839, 18, -19,
         fmt("%02llu:%02d.%02d", (unsigned long long)(race.ticks / (60 * fps * steps)),
             int(race.ticks / (fps * steps) % 60), int(race.ticks * 100 / (fps * steps) % 100)),
         white);
    text(1114, 21, -15, fmt("%d FPS", hz), dim, 1);
    rect(1144, 15, 116, 34, live ? mint : orange);
    text(1202, 22, 15,
         live                          ? tr("LIVE", "飞行中")
         : race.phase == Phase::Paused ? tr("PAUSED", "已暂停")
         : ai.missed                   ? tr("MISSED", "漏门")
                                       : tr("CRASH", "撞击"),
         ink, .5, 1);

    SDL_Rect fpv{20, 64, 800, 450};
    SDL_RenderCopy(renderer, image, nullptr, &fpv);
    rect(36, 80, 202, 30, {4, 15, 28, 212});
    text(47, 85, -15, fmt("FPV   %.0f° FOV   %+.0f°", ai.cfg.fov, ai.cfg.tilt), white);
    rect(680, 80, 124, 30, {4, 15, 28, 212});
    text(742, 85, -15, tr("GATES ", "穿门 ") + std::to_string(race.score), mint, .5);
    for (int sign : {-1, 1}) {
        rect(420 + sign * 11 - 5, 287, 10, 4, {4, 15, 28, 126});
        rect(420 + sign * 11 - 4, 288, 8, 2, white);
    }
    if (race.phase == Phase::Crashed) {
        rect(244, 259, 352, 58, {4, 15, 28, 226});
        text(420, 275, 19,
             ai.missed ? tr("Missed gate   /   R to restart", "漏门   /   按 R 重飞")
                       : tr("Crash   /   R to restart", "撞击   /   按 R 重飞"),
             orange, .5);
    }
    trajectory(ai);

    // Exact CNN input transform, quantized only for the 8-bit display.
    rect(836, 64, 424, 310, ink);
    text(856, 77, 17, tr("NETWORK DEPTH", "网络深度图"), white);
    text(1240, 78, -15, "32 x 18", mint, 1);
    if (!depthMap) {
        depthMap = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING,
                                     Observation::width, Observation::height);
        if (!depthMap)
            throw std::runtime_error(SDL_GetError());
        SDL_SetTextureScaleMode(depthMap, SDL_ScaleModeNearest);
    }
    std::array<Uint32, Observation::width * Observation::height> pixels;
    for (size_t i = 0; i < pixels.size(); i++) {
        float gray = 1 - std::clamp(ai.obs.depth[i], 0.f, 25.f) / 25.f;
        pixels[i] = 0xff000000u + 0x010101u * Uint32(255 * gray + .5f);
    }
    SDL_UpdateTexture(depthMap, nullptr, pixels.data(), 4 * Observation::width);
    SDL_Rect dest{856, 111, 384, 216};
    SDL_RenderCopy(renderer, depthMap, nullptr, &dest);
    text(856, 337, 14, tr("Near  0 m", "近  0 m"), dim);
    for (int i = 0; i < 202; i++) {
        auto c = Uint8(255 - 255 * i / 201);
        line(937 + i, 345, 937 + i, 351, {c, c, c, 255});
    }
    text(1240, 337, 14, tr("Far  25 m+", "远  25 m+"), dim, 1);

    rect(836, 390, 424, 276, ink);
    rect(296, 80, 248, 30, {4, 15, 28, 212});
    text(420, 85, 15, fmt(tr("↑ ↓  Target  %.1f m/s", "↑ ↓  目标速度  %.1f m/s"), ai.obs.targetSpeed), mint,
         .5);
    text(856, 403, 14, tr("FORWARD SPEED", "前进速度"), dim);
    text(1060, 403, 14, tr("ALTITUDE", "高度"), dim);
    text(856, 423, -25, fmt("%.2f m/s", race.body.v.x()), white);
    text(1060, 423, -25, fmt("%.2f m", race.body.p.z()), white);
    line(856, 468, 1240, 468, {42, 66, 82, 255});
    text(856, 478, 16, tr("CTBR OUTPUT", "CTBR 控制输出"), white);
    text(1240, 480, -14, "60 Hz", mint, 1);
    const char* labels[] = {tr("Thrust", "推力"), tr("Roll", "横滚"), tr("Pitch", "俯仰"), tr("Yaw", "偏航")};
    for (int i = 0; i < 4; i++) {
        int y = 512 + 36 * i;
        float value = ai.command[i];
        text(856, y, 15, labels[i], dim);
        rect(928, y + 8, 169, 5, {38, 62, 78, 255});
        int base = i ? 1012 : 928;
        int size = i ? int(std::round(84 * std::clamp(value / ai.maxRate, -1., 1.)))
                     : int(std::round(168 * value / ai.cfg.model.maxThrust));
        if (size)
            rect(base + std::min(size, 0), y + 8, std::abs(size), 5, mint);
        if (i)
            line(base, y + 4, base, y + 16, dim);
        text(1240, y, -15, fmt(i ? "%+.3f rad/s" : "%.2f N", value), white, 1);
    }
    text(22, 684, 15,
         tr("SPACE  Pause / Resume     R  Restart     N  New seed     G  Grayscale     5  中文",
            "空格  暂停 / 继续      R  重飞      N  换图      G  灰度      5  English"),
         dim);
    text(1258, 684, 15, tr("4  Manual flight      ESC  Quit", "4  返回手动飞行      ESC  退出"), mint, 1);
}
