#!/usr/bin/env python3
"""RopeCustom 上板数值测试（ACL，需在 310B 板上跑；本文件只做隔离算子验证）。

用法（板端，python3；需 acl + numpy）：
  python3 board_rope_test.py <custom.om> <ref.om|-> <test_rope_data.npz> <case>
    case ∈ {scS, sc1, 05b_dec}
  例：python3 board_rope_test.py ~/atc_out_rope/test_rope.om ~/atc_out_rope/test_rope_ref.om \
        test_rope_data.npz scS

做了什么：
  1) ACL 加载 custom OM（RopeCustom）与 ref OM（标准算子参考图，可选），输入 q/cos/sin 三个 fp16 张量；
  2) 输出 y 与 numpy 参考（npz 里的 ref，fp32 计算后 fp16 舍入）逐元素比较；
  3) 同时比较 custom OM 与 ref OM 的输出（若给了 ref.om）。
预期：custom 与 numpy/ref 的 max_abs_err 量级 1e-3（fp16 舍入），中位误差 0。

注意：本脚本不依赖 ONNX/ORT，只需要 acl + numpy；输入数据由
proj/scripts/make_rope_test_onnx.py 生成的 test_rope_data.npz 提供（随包 scp 到板上）。
"""
from __future__ import annotations

import sys

import numpy as np


def first(x):
    return x[0] if isinstance(x, tuple) else x


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    om_custom, om_ref, data_path, case = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    import acl

    z = np.load(data_path)
    q = z[f"{case}_q"]
    cos = z[f"{case}_cos"]
    sin = z[f"{case}_sin"]
    ref = z[f"{case}_ref"].astype(np.float32)
    print(f"case={case} q={q.shape} cos={cos.shape} sin={sin.shape} ref={ref.shape}", flush=True)

    print("init", acl.init(), flush=True)
    print("set_device", acl.rt.set_device(0), flush=True)
    acl.rt.create_context(0)

    def run(om: str, arrays):
        mid, ret = acl.mdl.load_from_file(om)
        if ret != 0:
            raise RuntimeError(f"load {om} failed ret={ret}")
        desc = acl.mdl.create_desc()
        acl.mdl.get_desc(desc, mid)
        nin = acl.mdl.get_num_inputs(desc)
        nout = acl.mdl.get_num_outputs(desc)
        if nin != len(arrays):
            raise RuntimeError(f"{om}: nin={nin} but got {len(arrays)} arrays")
        in_ds = acl.mdl.create_dataset()
        ptrs = []
        for i, arr in enumerate(arrays):
            size = acl.mdl.get_input_size_by_index(desc, i)
            if size != arr.nbytes:
                raise RuntimeError(f"input {i} size mismatch: model={size} data={arr.nbytes} (shape {arr.shape})")
            ptr, _ = acl.rt.malloc(size, 0)
            acl.rt.memcpy(ptr, size, arr.ctypes.data, size, 1)
            db = acl.create_data_buffer(ptr, size)
            acl.mdl.add_dataset_buffer(in_ds, db)
            ptrs.append(ptr)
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
        for p in ptrs:
            acl.rt.free(p)
        acl.rt.free(optr)
        return ret, y

    ret_c, y_c = run(om_custom, [q, cos, sin])
    err = np.abs(y_c - ref)
    finite = bool(np.isfinite(y_c).all())
    print(f"[custom] execute ret={ret_c} finite={finite} range=[{y_c.min():.4f},{y_c.max():.4f}] "
          f"ref_range=[{ref.min():.4f},{ref.max():.4f}]", flush=True)
    print(f"[custom] max_abs_err={err.max():.6f} mean_abs_err={err.mean():.6f} "
          f"max_ulp_fp16≈{float(np.abs(y_c - ref).max() * 1024):.1f}", flush=True)
    print(f"[custom] y[0,0,0,:6]={y_c[0,0,0,:6].tolist()}", flush=True)
    print(f"[custom] ref[0,0,0,:6]={ref[0,0,0,:6].tolist()}", flush=True)
    # 比例（应≈1.0）与零值/近零值 sanity
    mask = np.abs(ref) > 1e-2
    ratio = float(np.median(y_c[mask] / ref[mask])) if mask.any() else float("nan")
    print(f"[custom] median_y/ref={ratio:.6f}", flush=True)
    ok = finite and float(err.max()) < 0.05 and abs(ratio - 1.0) < 0.05
    print(f"[custom] VERDICT={'PASS' if ok else 'FAIL'} (threshold max_abs_err<0.05, |ratio-1|<0.05)", flush=True)

    if om_ref != "-":
        ret_r, y_r = run(om_ref, [q, cos, sin])
        err2 = np.abs(y_c - y_r)
        err_ref = np.abs(y_r - ref)
        print(f"[ref] execute ret={ret_r} max_abs_err(ref vs numpy)={err_ref.max():.6f}", flush=True)
        print(f"[custom-vs-ref] max_abs_err={err2.max():.6f} mean_abs_err={err2.mean():.6f}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
