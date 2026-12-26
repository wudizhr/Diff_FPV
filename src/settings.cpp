#include "sim.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>
namespace {
double number(YAML::Node n, double low, double high, const std::string& key) {
    double x = n.as<double>();
    if (!(x >= low && x <= high))
        throw std::runtime_error("Invalid " + key + " at line " + std::to_string(n.Mark().line + 1));
    return x;
}
int integer(YAML::Node n, int low, int high, const std::string& key) {
    number(n, low, high, key);
    return n.as<int>();
}
V vec(YAML::Node n, double lo, double hi) {
    return {number(n[0], lo, hi, "x"), number(n[1], lo, hi, "y"), number(n[2], lo, hi, "z")};
}
const char* channel[] = {"roll", "pitch", "throttle", "yaw"};
const char* rotation[] = {"roll", "pitch", "yaw"};
} // namespace

Course loadCourse(const std::string& path) {
    auto root = YAML::LoadFile(path);
    auto pos = root["spawn"], gates = root["gates"];
    if (!gates.IsSequence() || gates.size() < 1 || gates.size() > maxGates)
        throw std::runtime_error("Expected 1..64 gates");
    Course c{vec(pos, -10000, 10000),
             number(pos[3], -360, 360, "yaw") * rad,
             number(root["bar"], .03, 1, "bar"),
             {}};
    for (auto row : gates) {
        if (!row.IsSequence() || row.size() != 6)
            throw std::runtime_error("Expected gate [x,y,z,yaw,width,height]");
        Gate gate{vec(row, -10000, 10000), number(row[3], -360, 360, "yaw") * rad,
                  number(row[4], .4, 30, "width"), number(row[5], .4, 30, "height")};
        if (gate.center.z() < gate.height / 2)
            throw std::runtime_error("Gate opening below ground");
        c.gates.push_back(gate);
    }
    return c;
}

static void loadPhysics(Settings& cfg, const YAML::Node& root) {
    auto m = root["dynamics"], s = root["random"];
    cfg.model = {number(m["mass"], .01, 100, "mass"),
                 number(m["thrust_max"], .1, 2000, "thrust"),
                 number(m["tau_rate"], .001, 2, "tau_rate"),
                 number(m["tau_thrust"], .001, 2, "tau_thrust"),
                 number(m["linear_drag"], 0, 10, "drag"),
                 vec(m["wind"], -100, 100),
                 vec(m["radii"], .01, 1)};
    if (hover(cfg.model) >= 1)
        throw std::runtime_error("Thrust too low to hover");
    cfg.generator = {integer(s["count"], 1, maxGates, "count"), number(s["spacing"], 5, 60, "spacing"), 0,
                     number(s["width"], 1, 12, "width"), number(s["height"], 1, 12, "height")};
    cfg.generator.lateral = number(s["lateral"], 0, cfg.generator.spacing * .8, "lateral");
}

double loadPilotSettings(Settings& cfg, const std::string& path, std::array<float, 2>& speedRange) {
    auto root = YAML::LoadFile(path);
    auto p = root["policy"], f = root["flight"];
    if (p["type"].as<std::string>("") != "cnn_mlp" || p["width"].as<int>() != 32 ||
        p["height"].as<int>() != 18 || p["samples_per_axis"].as<int>() != 2 ||
        root["train"]["physics_hz"].as<int>() != fps)
        throw std::runtime_error("AI spectator requires cnn_mlp, 32x18, 2x2 sampling, 60 Hz");
    const auto range = p["speed_range"];
    if (!range.IsSequence() || range.size() != 2)
        throw std::runtime_error("Expected a speed-conditioned model with speed_range [min, max]");
    const float low = number(range[0], .01, 1000, "min speed");
    const float high = number(range[1], .01, 1000, "max speed");
    if (low >= high)
        throw std::runtime_error("Invalid target speed range");
    speedRange = {low, high};
    cfg.fov = number(f["camera"]["fov"], 45, 155, "fov");
    cfg.tilt = number(f["camera"]["tilt"], -30, 75, "tilt");
    loadPhysics(cfg, f);
    return number(p["max_rate"], 0.001, 12, "max_rate");
}

Settings loadSettings(const std::string& path) {
    auto root = YAML::LoadFile(path);
    auto c = root["camera"], r = root["radio"];
    Settings cfg;
    const auto language = root["language"].as<std::string>("en");
    if (language != "en" && language != "zh")
        throw std::runtime_error("Expected language: zh or en");
    cfg.chinese = language == "zh";
    cfg.width = integer(c["width"], 320, 3840, "width");
    cfg.height = integer(c["height"], 180, 2160, "height");
    if (cfg.width * 9 != cfg.height * 16)
        throw std::runtime_error("Use a 16:9 camera resolution");
    cfg.fov = number(c["fov"], 45, 155, "fov");
    cfg.tilt = number(c["tilt"], -30, 75, "tilt");
    cfg.gray = c["grayscale"].as<bool>();
    cfg.device = r["device"].as<std::string>();
    cfg.deadband = number(r["deadband"], 0, .3, "deadband");
    cfg.throttleExpo = number(r["throttle_expo"], 0, 1, "throttle expo");
    cfg.resetButton = integer(r["reset_button"], -1, 127, "reset button");
    cfg.startButton = integer(r["start_button"], -1, 127, "start button");
    if (cfg.resetButton >= 0 && cfg.resetButton == cfg.startButton)
        throw std::runtime_error("Duplicate joystick button");
    for (int i = 0; i < 4; i++) {
        auto a = r[channel[i]];
        auto& axis = cfg.axes[i];
        axis = {integer(a["axis"], 0, 31, "axis"), a["invert"].as<bool>(), number(a["min"], -1, 1, "min"),
                number(a["mid"], -1, 1, "mid"), number(a["max"], -1, 1, "max")};
        if (axis.low >= axis.mid || axis.mid >= axis.high)
            throw std::runtime_error("Axis needs min < mid < max");
        for (int j = 0; j < i; j++)
            if (cfg.axes[j].id == axis.id)
                throw std::runtime_error("Duplicate joystick axis");
    }
    for (int i = 0; i < 3; i++) {
        auto a = root["rates"][rotation[i]];
        double center = number(a["center"], 0, 2000, "center");
        cfg.rates[i] = {center, number(a["max"], std::max(10., center), 2000, "max rate"),
                        number(a["expo"], 0, 1, "expo")};
    }
    loadPhysics(cfg, root);
    return cfg;
}

void saveSettings(const Settings& cfg, const std::string& path) {
    YAML::Node root;
    root["language"] = cfg.chinese ? "zh" : "en";
    auto c = root["camera"], r = root["radio"];
    c["width"] = cfg.width;
    c["height"] = cfg.height;
    c["fov"] = cfg.fov;
    c["tilt"] = cfg.tilt;
    c["grayscale"] = cfg.gray;
    r["device"] = cfg.device;
    r["deadband"] = cfg.deadband;
    r["throttle_expo"] = cfg.throttleExpo;
    r["reset_button"] = cfg.resetButton;
    r["start_button"] = cfg.startButton;
    for (int i = 0; i < 4; i++) {
        auto a = r[channel[i]];
        const auto& axis = cfg.axes[i];
        a["axis"] = axis.id;
        a["invert"] = axis.invert;
        a["min"] = axis.low;
        a["mid"] = axis.mid;
        a["max"] = axis.high;
    }
    for (int i = 0; i < 3; i++) {
        auto a = root["rates"][rotation[i]];
        a["center"] = cfg.rates[i].center;
        a["max"] = cfg.rates[i].maximum;
        a["expo"] = cfg.rates[i].expo;
    }
    auto m = root["dynamics"], s = root["random"];
    auto& d = cfg.model;
    m["mass"] = d.mass;
    m["thrust_max"] = d.maxThrust;
    m["tau_rate"] = d.tauRate;
    m["tau_thrust"] = d.tauThrust;
    m["linear_drag"] = d.drag;
    for (int i = 0; i < 3; i++) {
        m["wind"].push_back(d.wind[i]);
        m["radii"].push_back(d.radii[i]);
    }
    s["count"] = cfg.generator.count;
    s["spacing"] = cfg.generator.spacing;
    s["lateral"] = cfg.generator.lateral;
    s["width"] = cfg.generator.width;
    s["height"] = cfg.generator.height;
    YAML::Emitter out;
    out.SetDoublePrecision(10);
    out << root;
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path + ".tmp");
    file << out.c_str() << "\n";
    file.close();
    std::filesystem::rename(path + ".tmp", path);
}

Scores loadScores(const std::string& path) {
    if (!std::filesystem::exists(path))
        return {};
    auto data = YAML::LoadFile(path);
    Scores s{data["last"].as<uint64_t>(), data["best"].as<uint64_t>()};
    s.best = std::max(s.last, s.best);
    return s;
}
void saveScores(const Scores& scores, const std::string& path) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path + ".tmp");
    file << "last: " << scores.last << "\nbest: " << scores.best << "\n";
    file.close();
    std::filesystem::rename(path + ".tmp", path);
}
