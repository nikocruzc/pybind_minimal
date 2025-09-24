#include <torch/extension.h>
#include <vector>

// Declarations from squared_relu.cpp
at::Tensor squared_relu_forward(const at::Tensor& x);
at::Tensor squared_relu_backward(const at::Tensor& grad_out, const at::Tensor& x);

class SquaredReLUFn : public torch::autograd::Function<SquaredReLUFn> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor x) {
        ctx->save_for_backward({x});
        return squared_relu_forward(x);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        const at::Tensor& x = saved[0];
        const at::Tensor& grad_out = grad_outputs[0];
        at::Tensor grad_in = squared_relu_backward(grad_out, x);
        return {grad_in};
    }
};

at::Tensor squared_relu(at::Tensor x) {
    return SquaredReLUFn::apply(std::move(x));
}

PYBIND11_MODULE(squared_relu, m) {
    m.doc() = "Squared ReLU (CPU) — modern C++ PyTorch extension (minimal)";
    m.def("squared_relu", &squared_relu, "Squared ReLU forward/backward (autograd-aware)");
}