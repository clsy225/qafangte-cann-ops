#!/usr/bin/env python3
"""W4A16GemvCustom 上板数值测试（ACL，需在 310B 板上跑；隔离算子验证）。

用法（板端，python3；需 acl + numpy）：
  python3 board_w4a16_test.py <test_w4a16.om | test_w4a16_m16.om> <test_w4a16_data.npz> <m1|m16>
  例：python3 board_w4a16_test.py ~/atc_out_w4/test_w4a16.om test_w4a16_data.npz m1

OM 里只有 1 个输入 x（w/scale 是 initializer）。脚本喂 x，输出 y 与 numpy 参考（npz 的 ref）比较。
预期：fp16 舍入量级误差（max_abs_err ~ 1e-3 量级；因 w 是随机 4-bit 码 + fp32 累加后 fp16 舍入，
kernel 用 fp16 乘加 + group 部分和，误差会大于 rope 的 1e-3，参考阈值见脚本）。
"""
from __future__ import annotations

import sys

import numpy as np


def first(x):
    return x[0] if isinstance(x, tuple) else x


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    om, data_path, case = sys.argv[1], sys.argv[2], sys.argv[3]
    M = {"m1": 1, "m16": 16}[case]
    import acl

    z = np.load(data_path)
    x = z[f"x_m{M}"]                       # [1, M, K] fp16
    ref = z[f"ref_m{M}"].astype(np.float32)  # [1, M, N] fp16

    print(f"case={case} x={x.shape} ref={ref.shape}", flush=True)
    print("init", acl.init(), flush=True)
    print("set_device", acl.rt.set_device(0), flush=True)
    acl.rt.create_context(0)
    mid, ret = acl.mdl.load_from_file(om)
    print("load", mid, ret, flush=True)
    desc = acl.mdl.create_desc()
    acl.mdl.get_desc(desc, mid)
    nin = acl.mdl.get_num_inputs(desc)
    in_ds = acl.mdl.create_dataset()
    size = acl.mdl.get_input_size_by_index(desc, 0)
    if size != x.nbytes:
        raise RuntimeError(f"input size mismatch: model={size} data={x.nbytes} (x {x.shape})")
    ptr, _ = acl.rt.malloc(size, 0)
    acl.rt.memcpy(ptr, size, x.ctypes.data, size, 1)
    db = acl.create_data_buffer(ptr, size)
    acl.mdl.add_dataset_buffer(in_ds, db)
    out_ds = acl.mdl.create_dataset()
    osize = acl.mdl.get_output_size_by_index(desc, 0)
    optr, _ = acl.rt.malloc(osize, 0)
    odb = acl.create_data_buffer(optr, osize)
    acl.mdl.add_dataset_buffer(out_ds, odb)
    ret = acl.mdl.execute(mid, in_ds, out_ds)
    buf = first(acl.mdl.get_dataset_buffer(out_ds, 0))
    addr = first(acl.get_data_buffer_addr(buf))
    bsize = first(acl.get_data_buffer_size(buf))
    host = np.zeros(bsize, dtype=np.uint8)
    acl.rt.memcpy(host.ctypes.data, bsize, addr, bsize, 2)
    y = np.frombuffer(host.tobytes(), dtype=np.float16).astype(np.float32).reshape(ref.shape)
    finite = bool(np.isfinite(y).all())
    err = np.abs(y - ref)
    mask = np.abs(ref) > 1e-2
    ratio = float(np.median(y[mask] / ref[mask])) if mask.any() else float("nan")
    print(f"execute ret={ret} finite={finite} y_range=[{y.min():.4f},{y.max():.4f}] ref_range=[{ref.min():.4f},{ref.max():.4f}]", flush=True)
    print(f"max_abs_err={err.max():.5f} mean_abs_err={err.mean():.6f}", flush=True)
    print(f"y[0,0,:6]={y[0,0,:6].tolist()}", flush=True)
    print(f"ref[0,0,:6]={ref[0,0,:6].tolist()}", flush=True)
    print(f"median_y/ref={ratio:.5f}", flush=True)
    # 允许 fp16 乘加/部分和带来的误差：max_abs_err < 0.05 且 median ratio ∈ [0.98,1.02]
    ok = finite and float(err.max()) < 0.05 and abs(ratio - 1.0) < 0.02
    print(f"VERDICT={'PASS' if ok else 'FAIL'}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
