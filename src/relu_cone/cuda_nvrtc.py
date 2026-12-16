"""Zero-header sm_89 CUDA NVRTC dynamic compiler & kernel driver (Ollama NVRTC 13.0 + nvcuda.dll).

Follows Windows zero-toolkit NVRTC invariants:
  - cuda/relu_cone_sm89.cu contains ZERO #include directives (audited statically).
  - Preloads nvrtc-builtins64_130.dll + SetDllDirectoryA before loading nvrtc64_130_0.dll.
  - Compiles with --gpu-architecture=compute_89 (omitting -O3).
  - Passes ctypes.addressof(arg) into cuLaunchKernel.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CUDA_SOURCE_PATH = ROOT / "cuda" / "relu_cone_sm89.cu"

_INCLUDE_RE = re.compile(r"^\s*#\s*include\b", re.MULTILINE)


def audit_cuda_source(cu_path: Path = CUDA_SOURCE_PATH) -> dict[str, Any]:
    """Pure-CPU static audit confirming zero #include directives and expected kernels."""
    src = cu_path.read_text(encoding="utf-8")
    includes = _INCLUDE_RE.findall(src)
    expected_kernels = [
        "asym_cone_grad_tile_sm89",
        "fused_jumprelu_encode_sm89",
        "fused_batchtopk_encode_sm89",
    ]
    missing = [k for k in expected_kernels if f"void {k}(" not in src]
    return {
        "path": str(cu_path),
        "bytes": len(src.encode("utf-8")),
        "include_count": len(includes),
        "missing_kernels": missing,
        "ok": len(includes) == 0 and len(missing) == 0,
    }


def _find_nvrtc_dir() -> Path:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs"
        / "Ollama"
        / "lib"
        / "ollama"
        / "cuda_v13",
    ]
    for cand in candidates:
        if (cand / "nvrtc64_130_0.dll").exists():
            return cand
    raise FileNotFoundError("Could not locate Ollama cuda_v13/nvrtc64_130_0.dll")


def compile_ptx_nvrtc(
    cu_path: Path = CUDA_SOURCE_PATH,
    arch: str = "compute_89",
) -> bytes:
    """Compile zero-header CUDA source dynamically via NVRTC 13.0 into PTX bytes."""
    audit = audit_cuda_source(cu_path)
    if not audit["ok"]:
        raise RuntimeError(f"CUDA static audit failed: {audit}")

    nvrtc_dir = _find_nvrtc_dir()
    dir_str = str(nvrtc_dir)
    os.environ["PATH"] = dir_str + os.pathsep + os.environ.get("PATH", "")
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32.dll")
        kernel32.SetDllDirectoryA.argtypes = [ctypes.c_char_p]
        kernel32.SetDllDirectoryA.restype = ctypes.c_int
        kernel32.SetDllDirectoryA(dir_str.encode("utf-8"))
        builtins_dll = nvrtc_dir / "nvrtc-builtins64_130.dll"
        if builtins_dll.exists():
            ctypes.CDLL(str(builtins_dll))
        nvrtc = ctypes.CDLL(str(nvrtc_dir / "nvrtc64_130_0.dll"))
    else:
        nvrtc = ctypes.CDLL("libnvrtc.so")

    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    src_bytes = cu_path.read_text(encoding="utf-8").encode("utf-8")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), src_bytes, cu_path.name.encode("utf-8"), 0, None, None
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")

    try:
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
        rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError(
                f"nvrtcCompileProgram failed rc={rc}:\n{log_buf.value.decode('utf-8', errors='replace')}"
            )
        ptx_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        return ptx_buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


class CudaNvrtcRunner:
    """CUDA Driver API (nvcuda.dll) runner for dynamically compiled sm_89 ReLU-Cone kernels."""

    def __init__(self, cu_path: Path = CUDA_SOURCE_PATH, arch: str = "compute_89") -> None:
        self.ptx = compile_ptx_nvrtc(cu_path, arch=arch)
        self.cu: Any = (
            ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        )
        self._bind_driver_api()
        self._check(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._check(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._check(
            self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev),
            "cuDevicePrimaryCtxRetain",
        )
        self._check(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        self.mod = ctypes.c_void_p()
        ptx_c = ctypes.create_string_buffer(self.ptx)
        self._check(self.cu.cuModuleLoadData(ctypes.byref(self.mod), ptx_c), "cuModuleLoadData")

        self.fn_grad = self._get_func("asym_cone_grad_tile_sm89")
        self.fn_jumprelu = self._get_func("fused_jumprelu_encode_sm89")
        self.fn_batchtopk = self._get_func("fused_batchtopk_encode_sm89")
        self._closed = False

    def _bind_driver_api(self) -> None:
        c = self.cu
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        c.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
        c.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        c.cuCtxSynchronize.argtypes = []
        c.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        c.cuModuleUnload.argtypes = [ctypes.c_void_p]
        c.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver error in {op}: rc={rc}")

    def _get_func(self, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._check(
            self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8")),
            f"cuModuleGetFunction({name})",
        )
        return fn

    def _alloc_and_copy(self, arr: np.ndarray) -> ctypes.c_uint64:
        arr_c = np.ascontiguousarray(arr)
        dptr = ctypes.c_uint64(0)
        nbytes = max(1, int(arr_c.nbytes))
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(dptr), nbytes), "cuMemAlloc_v2")
        self._check(
            self.cu.cuMemcpyHtoD_v2(dptr, arr_c.ctypes.data, arr_c.nbytes), "cuMemcpyHtoD_v2"
        )
        return dptr

    def _alloc_empty(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64(0)
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(dptr), max(1, nbytes)), "cuMemAlloc_v2")
        return dptr

    def asym_cone_grad(
        self,
        U: np.ndarray,
        *,
        beta: float = 16.0,
        a_band: float = -0.92,
        b_band: float = -0.30,
        s_minus_max: float = 0.35,
        lam_gap: float = 0.0,
        lam_neg: float = 0.0,
        symmetric: bool = False,
    ) -> np.ndarray:
        """Launch tiled O(N*d) sm_89 Gram repulsion gradient kernel."""
        U_c = np.ascontiguousarray(U, dtype=np.float32)
        n, d = U_c.shape
        d_U = self._alloc_and_copy(U_c)
        d_G = self._alloc_empty(U_c.nbytes)
        try:
            a_n = ctypes.c_int(n)
            a_d = ctypes.c_int(d)
            a_beta = ctypes.c_float(beta)
            a_a = ctypes.c_float(a_band)
            a_b = ctypes.c_float(b_band)
            a_sm = ctypes.c_float(s_minus_max)
            a_lg = ctypes.c_float(lam_gap)
            a_ln = ctypes.c_float(lam_neg)
            a_sym = ctypes.c_int(1 if symmetric else 0)

            args = (ctypes.c_void_p * 11)(
                ctypes.addressof(d_U),
                ctypes.addressof(d_G),
                ctypes.addressof(a_n),
                ctypes.addressof(a_d),
                ctypes.addressof(a_beta),
                ctypes.addressof(a_a),
                ctypes.addressof(a_b),
                ctypes.addressof(a_sm),
                ctypes.addressof(a_lg),
                ctypes.addressof(a_ln),
                ctypes.addressof(a_sym),
            )
            block_x = 128
            smem_bytes = (2 * d + block_x + 8) * 4
            self._check(
                self.cu.cuLaunchKernel(
                    self.fn_grad,
                    n,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    smem_bytes,
                    None,
                    args,
                    None,
                ),
                "cuLaunchKernel(asym_cone_grad_tile_sm89)",
            )
            self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")
            out = np.empty_like(U_c)
            self._check(
                self.cu.cuMemcpyDtoH_v2(out.ctypes.data, d_G, out.nbytes), "cuMemcpyDtoH_v2"
            )
            return out
        finally:
            self.cu.cuMemFree_v2(d_U)
            self.cu.cuMemFree_v2(d_G)

    def jumprelu_encode(
        self,
        X: np.ndarray,
        W_enc: np.ndarray,
        b_enc: np.ndarray,
        theta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Launch fused sm_89 JumpReLU sparse encoder returning (z_f32, mask_u8)."""
        X_c = np.ascontiguousarray(X, dtype=np.float32)
        W_c = np.ascontiguousarray(W_enc, dtype=np.float32)
        b_c = np.ascontiguousarray(b_enc, dtype=np.float32)
        th_c = np.ascontiguousarray(theta, dtype=np.float32)
        n_vec, d = X_c.shape
        n_lat = W_c.shape[0]

        d_X = self._alloc_and_copy(X_c)
        d_W = self._alloc_and_copy(W_c)
        d_b = self._alloc_and_copy(b_c)
        d_th = self._alloc_and_copy(th_c)
        d_Z = self._alloc_empty(n_vec * n_lat * 4)
        d_M = self._alloc_empty(n_vec * n_lat)
        try:
            a_nv = ctypes.c_int(n_vec)
            a_nl = ctypes.c_int(n_lat)
            a_d = ctypes.c_int(d)
            args = (ctypes.c_void_p * 9)(
                ctypes.addressof(d_X),
                ctypes.addressof(d_W),
                ctypes.addressof(d_b),
                ctypes.addressof(d_th),
                ctypes.addressof(d_Z),
                ctypes.addressof(d_M),
                ctypes.addressof(a_nv),
                ctypes.addressof(a_nl),
                ctypes.addressof(a_d),
            )
            block_x = 128
            grid_y = (n_lat + block_x - 1) // block_x
            self._check(
                self.cu.cuLaunchKernel(
                    self.fn_jumprelu,
                    n_vec,
                    grid_y,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    None,
                    args,
                    None,
                ),
                "cuLaunchKernel(fused_jumprelu_encode_sm89)",
            )
            self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")
            out_z = np.empty((n_vec, n_lat), dtype=np.float32)
            out_m = np.empty((n_vec, n_lat), dtype=np.uint8)
            self._check(self.cu.cuMemcpyDtoH_v2(out_z.ctypes.data, d_Z, out_z.nbytes), "DtoH Z")
            self._check(self.cu.cuMemcpyDtoH_v2(out_m.ctypes.data, d_M, out_m.nbytes), "DtoH M")
            return out_z, out_m
        finally:
            for ptr in (d_X, d_W, d_b, d_th, d_Z, d_M):
                self.cu.cuMemFree_v2(ptr)

    def batchtopk_encode(
        self,
        X: np.ndarray,
        W_enc: np.ndarray,
        b_enc: np.ndarray,
        tau_batch: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Launch fused sm_89 BatchTopK thresholded encoder returning (z_f32, mask_u8)."""
        X_c = np.ascontiguousarray(X, dtype=np.float32)
        W_c = np.ascontiguousarray(W_enc, dtype=np.float32)
        b_c = np.ascontiguousarray(b_enc, dtype=np.float32)
        n_vec, d = X_c.shape
        n_lat = W_c.shape[0]

        d_X = self._alloc_and_copy(X_c)
        d_W = self._alloc_and_copy(W_c)
        d_b = self._alloc_and_copy(b_c)
        d_Z = self._alloc_empty(n_vec * n_lat * 4)
        d_M = self._alloc_empty(n_vec * n_lat)
        try:
            a_tau = ctypes.c_float(tau_batch)
            a_nv = ctypes.c_int(n_vec)
            a_nl = ctypes.c_int(n_lat)
            a_d = ctypes.c_int(d)
            args = (ctypes.c_void_p * 9)(
                ctypes.addressof(d_X),
                ctypes.addressof(d_W),
                ctypes.addressof(d_b),
                ctypes.addressof(a_tau),
                ctypes.addressof(d_Z),
                ctypes.addressof(d_M),
                ctypes.addressof(a_nv),
                ctypes.addressof(a_nl),
                ctypes.addressof(a_d),
            )
            block_x = 128
            grid_y = (n_lat + block_x - 1) // block_x
            self._check(
                self.cu.cuLaunchKernel(
                    self.fn_batchtopk,
                    n_vec,
                    grid_y,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    None,
                    args,
                    None,
                ),
                "cuLaunchKernel(fused_batchtopk_encode_sm89)",
            )
            self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")
            out_z = np.empty((n_vec, n_lat), dtype=np.float32)
            out_m = np.empty((n_vec, n_lat), dtype=np.uint8)
            self._check(self.cu.cuMemcpyDtoH_v2(out_z.ctypes.data, d_Z, out_z.nbytes), "DtoH Z")
            self._check(self.cu.cuMemcpyDtoH_v2(out_m.ctypes.data, d_M, out_m.nbytes), "DtoH M")
            return out_z, out_m
        finally:
            for ptr in (d_X, d_W, d_b, d_Z, d_M):
                self.cu.cuMemFree_v2(ptr)

    def close(self) -> None:
        if not self._closed:
            self.cu.cuModuleUnload(self.mod)
            self.cu.cuDevicePrimaryCtxRelease(self.dev)
            self._closed = True

    def __enter__(self) -> CudaNvrtcRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
