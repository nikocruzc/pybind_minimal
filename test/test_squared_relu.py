import time
import torch
import squared_relu  # the compiled extension

def torch_baseline(x):
    return torch.relu(x) ** 2

def main():
    x = torch.randn(2_000_000, dtype=torch.float32, requires_grad=True)

    # Correctness (forward)
    y_ext = squared_relu.squared_relu(x)
    y_ref = torch_baseline(x)
    print("Forward max abs diff:", (y_ext - y_ref).abs().max().item())

    # Correctness (backward)
    g = torch.ones_like(y_ext)
    y_ext.backward(g, retain_graph=True)
    grad_ext = x.grad.detach().clone()
    x.grad.zero_()
    y_ref.backward(g)
    grad_ref = x.grad
    print("Backward max abs diff:", (grad_ext - grad_ref).abs().max().item())

    # Quick timing
    for label, fn in [("ext", squared_relu.squared_relu), ("ref", torch_baseline)]:
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.time()
        _ = fn(x)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        print(f"{label} time: {(time.time()-t0)*1000:.2f} ms")

if __name__ == "__main__":
    main()
