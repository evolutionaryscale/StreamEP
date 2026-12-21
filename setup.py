import os
import setuptools
import importlib

from pathlib import Path
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


# Wheel specific: the wheels only include the soname of the host library `libnvshmem_host.so.X`
def get_nvshmem_host_lib_name(base_dir):
    path = Path(base_dir).joinpath("lib")
    for file in path.rglob("libnvshmem_host.so.*"):
        return file.name
    raise ModuleNotFoundError("libnvshmem_host.so not found")


if __name__ == "__main__":
    disable_nvshmem = False
    nvshmem_dir = os.getenv("NVSHMEM_DIR", None)
    nvshmem_host_lib = "libnvshmem_host.so"
    if nvshmem_dir is None:
        try:
            nvshmem_dir = importlib.util.find_spec("nvidia.nvshmem").submodule_search_locations[0]
            nvshmem_host_lib = get_nvshmem_host_lib_name(nvshmem_dir)
            import nvidia.nvshmem as nvshmem  # noqa: F401
        except (ModuleNotFoundError, AttributeError, IndexError):
            print("Warning: `NVSHMEM_DIR` is not specified, and the NVSHMEM module is not installed. All internode features are disabled\n")
            disable_nvshmem = True
    else:
        disable_nvshmem = False
        nvshmem_host_lib = get_nvshmem_host_lib_name(nvshmem_dir)

    if not disable_nvshmem:
        assert os.path.exists(nvshmem_dir), f"The specified NVSHMEM directory does not exist: {nvshmem_dir}"

    cxx_flags = ["-O3", "-Wno-deprecated-declarations", "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-reorder", "-Wno-attributes"]
    nvcc_flags = ["-O3", "-Xcompiler", "-O3"]
    # `-lineinfo` adds source-line debug info without disabling optimizations,
    # so compute-sanitizer / nsight can map kernel PCs back to .cu source
    # lines. Cost: ~5% larger .so + ~negligible launch overhead. Always on.
    nvcc_flags.append("-lineinfo")
    sources = ["csrc/stream_ep.cpp", "csrc/kernels/runtime.cu", "csrc/kernels/intranode.cu"]
    # rdma-core headers for <infiniband/mlx5dv.h>; see its README for why they are vendored.
    # Absolute: ninja compiles from the build directory.
    rdma_core_include = str(Path(__file__).resolve().parent / "csrc/third_party/rdma-core/include")
    include_dirs = ["csrc/", rdma_core_include]
    library_dirs = []

    nvcc_dlink = []
    extra_link_args = ["-lcuda"]

    # NVSHMEM flags
    if disable_nvshmem:
        cxx_flags.append("-DDISABLE_NVSHMEM")
        nvcc_flags.append("-DDISABLE_NVSHMEM")
    else:
        sources.append("csrc/kernels/internode.cu")
        include_dirs.extend([f"{nvshmem_dir}/include"])
        library_dirs.extend([f"{nvshmem_dir}/lib"])
        nvcc_dlink.extend(["-dlink", f"-L{nvshmem_dir}/lib", "-lnvshmem_device"])
        extra_link_args.extend([f"-l:{nvshmem_host_lib}", "-l:libnvshmem_device.a"])

    # The extension lands at site-packages root; resolve torch, the CUDA
    # runtime and NVSHMEM from the consumer's site-packages, never from the
    # build machine.
    extra_link_args.extend(f"-Wl,-rpath,$ORIGIN/{d}" for d in ("torch/lib", "nvidia/cu13/lib", "nvidia/nvshmem/lib"))

    if int(os.getenv("DISABLE_SM90_FEATURES", 0)):
        # Prefer A100
        os.environ["TORCH_CUDA_ARCH_LIST"] = os.getenv("TORCH_CUDA_ARCH_LIST", "8.0")

        # Disable some SM90 features: FP8, launch methods, and TMA
        cxx_flags.append("-DDISABLE_SM90_FEATURES")
        nvcc_flags.append("-DDISABLE_SM90_FEATURES")

        # Disable internode kernels
        assert disable_nvshmem
    else:
        # Target Hopper (H100) and datacenter Blackwell (B200/B300). Baseline
        # `10.0` (not `10.0a` or `10.3`) is required so `-dlink` matches
        # `libnvshmem_device.a`'s `sm_100` ELF while remaining binary-compatible
        # with all CC 10.x devices including B300 (`sm_103`).
        os.environ["TORCH_CUDA_ARCH_LIST"] = os.getenv("TORCH_CUDA_ARCH_LIST", "9.0;10.0")

        # CUDA 12+ flags
        nvcc_flags.extend(["-rdc=true", "--ptxas-options=--register-usage-level=10"])

    # Disable LD/ST tricks, as some CUDA version does not support `.L1::no_allocate`
    if os.environ["TORCH_CUDA_ARCH_LIST"].strip() != "9.0":
        assert int(os.getenv("DISABLE_AGGRESSIVE_PTX_INSTRS", 1)) == 1
        os.environ["DISABLE_AGGRESSIVE_PTX_INSTRS"] = "1"

    # Disable aggressive PTX instructions
    if int(os.getenv("DISABLE_AGGRESSIVE_PTX_INSTRS", "1")):
        cxx_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")
        nvcc_flags.append("-DDISABLE_AGGRESSIVE_PTX_INSTRS")

    # Bits of `topk_idx.dtype`, choices are 32 and 64
    if "TOPK_IDX_BITS" in os.environ:
        topk_idx_bits = int(os.environ["TOPK_IDX_BITS"])
        cxx_flags.append(f"-DTOPK_IDX_BITS={topk_idx_bits}")
        nvcc_flags.append(f"-DTOPK_IDX_BITS={topk_idx_bits}")

    # Put them together
    extra_compile_args = {
        "cxx": cxx_flags,
        "nvcc": nvcc_flags,
    }
    if len(nvcc_dlink) > 0:
        extra_compile_args["nvcc_dlink"] = nvcc_dlink

    # Summary
    print("Build summary:")
    print(f" > Sources: {sources}")
    print(f" > Includes: {include_dirs}")
    print(f" > Libraries: {library_dirs}")
    print(f" > Compilation flags: {extra_compile_args}")
    print(f" > Link flags: {extra_link_args}")
    print(f" > Arch list: {os.environ['TORCH_CUDA_ARCH_LIST']}")
    print(f" > NVSHMEM path: {nvshmem_dir}")
    print()

    # Name and version come from pyproject.toml.
    setuptools.setup(
        packages=setuptools.find_packages(include=["stream_ep", "stream_ep.*"]),
        ext_modules=[
            CUDAExtension(
                name="stream_ep_cpp",
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                sources=sources,
                extra_compile_args=extra_compile_args,
                extra_link_args=extra_link_args,
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )
