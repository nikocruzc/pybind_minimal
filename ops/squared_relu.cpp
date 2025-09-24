#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <chrono>
#include <iostream>
#include <string>

// ---------- Small RAII timer ----------
class ScopedTimer {
public:
    explicit ScopedTimer(std::string label)
        : label_(std::move(label)), start_(std::chrono::high_resolution_clock::now()) {}
    ~ScopedTimer() {
        using namespace std::chrono;
        auto end = high_resolution_clock::now();
        auto ms  = duration_cast<microseconds>(end - start_).count() / 1000.0;
        // You'd typically gate this behind a macro/env var in production:
        // std::cerr for diagnostic signal separate from stdout
        std::cerr << "[TIMER] " << label_ << ": " << ms << " ms\n";
    }
private:
    std::string label_;
    std::chrono::high_resolution_clock::time_point start_;
};

// y = (max(x, 0))^2
torch::Tensor squared_relu_forward(const torch::Tensor& x) {
    TORCH_CHECK(x.device().is_cpu(), "squared_relu: CPU tensor expected for this minimal example.");
    TORCH_CHECK(x.is_floating_point(), "squared_relu: floating dtype required.");
    auto x_contig = x.contiguous();

    ScopedTimer t("squared_relu_forward");

    auto y = torch::empty_like(x_contig);
    auto x_ptr = x_contig.data_ptr<float>();
    auto y_ptr = y.data_ptr<float>();
    const auto N = x_contig.numel();

    // If dtype is not float32, cast once for simplicity (modern C++ but keep minimal)
    if (x_contig.scalar_type() != torch::kFloat32) {
        auto xf = x_contig.to(torch::kFloat32);
        auto yf = torch::empty_like(xf);
        auto px = xf.data_ptr<float>();
        auto py = yf.data_ptr<float>();
        const auto M = xf.numel();

        at::parallel_for(0, M, 4096, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                const float relu = px[i] > 0.0f ? px[i] : 0.0f;
                py[i] = relu * relu;
            }
        });
        return yf.to(x_contig.scalar_type());
    }

    at::parallel_for(0, N, 4096, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const float relu = x_ptr[i] > 0.0f ? x_ptr[i] : 0.0f;
            y_ptr[i] = relu * relu;
        }
    });

    return y;
}

// Backward: dL/dx = 2*relu(x) * dL/dy, with relu'(x)=1 for x>0 else 0
torch::Tensor squared_relu_backward(const torch::Tensor& grad_out, const torch::Tensor& x) {
    TORCH_CHECK(grad_out.device().is_cpu() && x.device().is_cpu(),
                "squared_relu_backward: CPU tensors expected for this minimal example.");
    TORCH_CHECK(grad_out.is_floating_point() && x.is_floating_point(),
                "squared_relu_backward: floating dtype required.");

    ScopedTimer t("squared_relu_backward");

    auto go = grad_out.contiguous();
    auto xc = x.contiguous();

    // keep everything in float32 for simplicity
    auto gof = (go.scalar_type() == torch::kFloat32) ? go : go.to(torch::kFloat32);
    auto xf  = (xc.scalar_type() == torch::kFloat32) ? xc : xc.to(torch::kFloat32);

    auto grad_in = torch::empty_like(xf);
    auto pg = grad_in.data_ptr<float>();
    auto pgo = gof.data_ptr<float>();
    auto px = xf.data_ptr<float>();

    const auto N = xf.numel();

    at::parallel_for(0, N, 4096, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const float relu = px[i] > 0.0f ? px[i] : 0.0f;
            const float mask = px[i] > 0.0f ? 1.0f : 0.0f;   // relu'(x)
            pg[i] = pgo[i] * 2.0f * relu * mask;
        }
    });

    // cast back to original dtype if needed
    if (xc.scalar_type() != torch::kFloat32) {
        return grad_in.to(xc.scalar_type());
    }
    return grad_in;
}
