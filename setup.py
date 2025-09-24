from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

this_dir = Path(__file__).parent

setup(
    name="squared_relu",
    version="0.1.0",
    ext_modules=[
        CppExtension(
            name="squared_relu",
            sources=[str(this_dir / "ops" / "squared_relu.cpp"),
                     str(this_dir / "ops" / "bindings.cpp")],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++17",   # modern C++
                    "-fvisibility=hidden",
                ]
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
