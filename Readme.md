# Squared ReLU PyTorch C++ Extension

A minimal modern C++ extension for PyTorch, demonstrating:
- Custom ops written in C++17
- pybind11 bindings
- Autograd support
- Build and test via either **pip** or **CMake**

---

## Installation with `pip`

### Editable install
```bash
# from project root
pip install -e . --no-build-isolation
```

### Regular install
```bash
pip install . --no-build-isolation
```

If `ImportError: libc10.so: cannot open shared object file` occurs, add Torch’s `lib/` to your environment:

```bash
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$(python -c 'import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))')"
```

---

## Building with CMake

This extension can also be built with CMake, useful if you prefer explicit C++ build workflows.

### 1. Ensure dependencies
- CMake ≥ 3.18
- Python dev headers (`python3.x-dev`)
- A working PyTorch install (from pip or conda)

On Ubuntu/WSL:
```bash
sudo apt-get update
sudo apt-get install -y python3.11-dev cmake g++
```

### 2. Configure & build
```bash
rm -rf build
mkdir build && cd build
cmake -DPython3_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
```

This generates a `squared_relu.so` extension in `build/`.

### 3. Test with CTest
```bash
ctest --output-on-failure
```

You should see:
```
100% tests passed, 0 tests failed
```

---

## Cleaning Failed Builds

If compilation fails and leaves artifacts, clean with:
```bash
rm -rf build
find . -type d -name "*.egg-info" -exec rm -rf {} +
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -name "*.so" -delete
```

---

## Usage Example

```python
import torch
import squared_relu

x = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
y = squared_relu.squared_relu(x)
print(y)  # tensor([0., 0., 4.], grad_fn=<SquaredReLUBackward>)
```

---

## Notes
- The project demonstrates how to wrap C++ ops into Python using pybind11.
- Compatible with both `pip` and CMake workflows.
- Adjust `LD_LIBRARY_PATH` if you see missing `libtorch*.so` errors.
