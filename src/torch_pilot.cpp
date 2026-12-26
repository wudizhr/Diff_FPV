#include "pilot.hpp"
#include <ATen/Parallel.h>
#include <torch/script.h>

namespace {
struct ScriptPilot final : Pilot {
    torch::jit::Module module;
    explicit ScriptPilot(const char* path) : module(torch::jit::load(path, torch::kCPU)) { module.eval(); }

    Command infer(Observation& obs) override {
        c10::InferenceMode guard;
        std::vector<torch::jit::IValue> inputs{
            torch::from_blob(obs.rotation.data(), {1, 3, 3}, torch::kFloat),
            torch::from_blob(obs.history.data(), {1, 5, 4}, torch::kFloat),
            torch::from_blob(obs.depth.data(), {1, Observation::height, Observation::width}, torch::kFloat),
            torch::from_blob(&obs.targetSpeed, {1}, torch::kFloat)};
        auto tensor = module.forward(std::move(inputs)).toTensor().contiguous();
        if (tensor.dim() != 2 || tensor.size(0) != 1 || tensor.size(1) != 4 || !tensor.is_cpu() ||
            tensor.scalar_type() != torch::kFloat)
            throw std::runtime_error("Expected a CPU [1,4] CTBR prediction");
        Command result;
        std::copy_n(tensor.data_ptr<float>(), result.size(), result.data());
        return result;
    }
};
} // namespace

extern "C" Pilot* createPilot(const char* path) {
    // A single small image is faster on one CPU thread, leaving CUDA for rendering.
    at::set_num_threads(1);
    return new ScriptPilot(path);
}
