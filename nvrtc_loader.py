"""
Zero-dependency Windows & Linux CUDA C++ JIT compiler & kernel launcher using PyTorch's
bundled NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so.12`) and driver API (`nvcuda.dll` / `libcuda.so.1`).
NO nvcc or Visual Studio needed!
"""
import ctypes
import sys
from pathlib import Path
import torch


class CudaModule:
    _nvrtc = None
    _cuda = None

    @classmethod
    def _init_libs(cls):
        if cls._nvrtc is not None:
            return
        torch_lib = Path(torch.__file__).parent / "lib"
        if sys.platform == "win32":
            # Load builtins first so nvrtc finds them reliably on Windows
            for dll in ("nvrtc-builtins64_128.dll", "nvrtc-builtins64_126.dll", "nvrtc-builtins64_124.dll", "nvrtc64_120_0.dll"):
                p = torch_lib / dll
                if p.exists():
                    lib = ctypes.WinDLL(str(p))
                    if dll.startswith("nvrtc64"):
                        cls._nvrtc = lib
            if cls._nvrtc is None:
                raise RuntimeError(f"nvrtc64_120_0.dll not found in {torch_lib}")
            cls._cuda = ctypes.WinDLL("nvcuda.dll")
        else:
            # Linux CUDA 12 shared libraries (bundled inside PyTorch wheels or system CUDA)
            for pat in ("libnvrtc-builtins.so*", "libnvrtc.so*"):
                for p in sorted(torch_lib.glob(pat)):
                    lib = ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                    if "builtins" not in p.name:
                        cls._nvrtc = lib
            if cls._nvrtc is None:
                for cand in ("libnvrtc.so.12", "libnvrtc.so"):
                    try:
                        cls._nvrtc = ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                        break
                    except OSError:
                        pass
            if cls._nvrtc is None:
                raise RuntimeError(f"libnvrtc.so not found in {torch_lib} or system paths")
            cls._cuda = ctypes.CDLL("libcuda.so.1")

        # Configure argtypes/restypes
        nvrtc = cls._nvrtc
        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        cuda = cls._cuda
        cuda.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cuda.cuModuleLoadDataEx.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cuda.cuFuncSetAttribute.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        cuda.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        cuda.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int

    @classmethod
    def get_host_device_ptr(cls, pinned_cpu_tensor: torch.Tensor) -> int:
        """Map a pinned CPU PyTorch tensor to its GPU zero-copy device pointer (0 overhead over PCIe!)."""
        cls._init_libs()
        dptr = ctypes.c_uint64(0)
        rc = cls._cuda.cuMemHostGetDevicePointer_v2(
            ctypes.byref(dptr), ctypes.c_void_p(pinned_cpu_tensor.data_ptr()), 0
        )
        if rc != 0 or dptr.value == 0:
            raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed (rc={rc}) for pinned tensor")
        return int(dptr.value)

    def __init__(self, source: str, name: str = "kernel.cu", extra_opts: tuple[str, ...] = ()):
        self._init_libs()
        # Ensure PyTorch CUDA context is active on current device
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        major, minor = torch.cuda.get_device_capability()

        nvrtc = self._nvrtc
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"), name.encode("utf-8"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

        opts = [
            f"--gpu-architecture=compute_{major}{minor}".encode("utf-8"),
            b"--use_fast_math",
            b"--std=c++17",
            b"-default-device",
        ] + [o.encode("utf-8") for o in extra_opts]
        arr_opts = (ctypes.c_char_p * len(opts))(*opts)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr_opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")

        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self.ptx = ptx.raw

        self.module = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadDataEx(ctypes.byref(self.module), ptx, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx failed: {rc}")
        self._funcs: dict[str, ctypes.c_void_p] = {}

    def get_func(self, fn_name: str, max_dynamic_smem: int = 0) -> ctypes.c_void_p:
        fn = self._funcs.get(fn_name)
        if fn is None:
            fn = ctypes.c_void_p()
            rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, fn_name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({fn_name}) failed: {rc}")
            if max_dynamic_smem > 48 * 1024:
                # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
                rc = self._cuda.cuFuncSetAttribute(fn, 8, max_dynamic_smem)
                if rc != 0:
                    raise RuntimeError(f"cuFuncSetAttribute(max_smem={max_dynamic_smem}) failed: {rc}")
            self._funcs[fn_name] = fn
        return fn

    def launch(self, fn: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int],
               smem: int, stream_ptr: int, arg_objs: tuple):
        ptrs = (ctypes.c_void_p * len(arg_objs))(*(ctypes.addressof(a) for a in arg_objs))
        rc = self._cuda.cuLaunchKernel(
            fn,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            smem, ctypes.c_void_p(stream_ptr),
            ptrs, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {rc}")
