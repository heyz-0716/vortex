#!/usr/bin/env python3
# Copyright © 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Split a HIP translation unit into a Vortex device kernel and a host TU.

Device output: each `__global__` kernel becomes a C++ body plus a
`__kernel` trampoline that unpacks the kargs blob (a0 / MSCRATCH).
Host output: `__global__` kernels are stripped and `<<<>>>` launches are
rewritten to `hipLaunchKernelGGL`.
"""

from __future__ import annotations

import argparse
import os
import re
import sys


def find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    while i < len(src):
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unbalanced '%s%s' starting at %d" % (open_ch, close_ch, start))


def split_args(text: str) -> list[str]:
    args: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "(<[":
            depth += 1
            buf.append(ch)
        elif ch in ")>]":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                args.append(item)
            buf = []
        else:
            buf.append(ch)
    item = "".join(buf).strip()
    if item:
        args.append(item)
    return args


def parse_param(param: str) -> tuple[str, str]:
    param = param.strip()
    if not param:
        raise ValueError("empty kernel parameter")
    # last identifier is the name; the rest is the type
    m = re.search(r"([A-Za-z_]\w*)\s*$", param)
    if not m:
        raise ValueError("cannot parse kernel parameter: %s" % param)
    name = m.group(1)
    ty = param[: m.start()].strip()
    if not ty:
        raise ValueError("missing type in kernel parameter: %s" % param)
    return ty, name


class Kernel:
    def __init__(self, name: str, params: str, body: str, span: tuple[int, int]):
        self.name = name
        self.params = params
        self.body = body
        self.span = span
        self.fields = [parse_param(p) for p in split_args(params)]


def extract_kernels(src: str) -> list[Kernel]:
    kernels: list[Kernel] = []
    pos = 0
    pattern = re.compile(r"__global__\s+void\s+([A-Za-z_]\w*)\s*\(")
    while True:
        m = pattern.search(src, pos)
        if not m:
            break
        name = m.group(1)
        params_open = m.end() - 1
        params_close = find_matching(src, params_open, "(", ")")
        params = src[params_open + 1 : params_close]
        i = params_close + 1
        while i < len(src) and src[i].isspace():
            i += 1
        if i >= len(src) or src[i] != "{":
            raise ValueError("kernel '%s' is missing a body" % name)
        body_close = find_matching(src, i, "{", "}")
        body = src[i + 1 : body_close]
        kernels.append(Kernel(name, params, body, (m.start(), body_close + 1)))
        pos = body_close + 1
    return kernels


def rewrite_launches(src: str) -> str:
    out: list[str] = []
    i = 0
    ident = re.compile(r"[A-Za-z_]\w*")
    while i < len(src):
        m = ident.match(src, i)
        if not m:
            out.append(src[i])
            i += 1
            continue
        name = m.group(0)
        j = m.end()
        while j < len(src) and src[j].isspace():
            j += 1
        if j + 2 < len(src) and src[j : j + 3] == "<<<":
            cfg_open = j + 2  # last '<' of '<<<'
            # find the matching '>>>' by scanning from after '<<<'
            k = j + 3
            depth = 0
            end_cfg = None
            while k < len(src) - 2:
                if src[k] == "<":
                    depth += 1
                    k += 1
                    continue
                if src[k : k + 3] == ">>>" and depth == 0:
                    end_cfg = k
                    break
                if src[k] == ">":
                    depth -= 1
                k += 1
            if end_cfg is None:
                raise ValueError("unbalanced <<<>>> after %s" % name)
            config = src[j + 3 : end_cfg]
            k = end_cfg + 3
            while k < len(src) and src[k].isspace():
                k += 1
            if k >= len(src) or src[k] != "(":
                raise ValueError("launch of %s is missing argument list" % name)
            args_close = find_matching(src, k, "(", ")")
            args = src[k + 1 : args_close]
            parts = split_args(config)
            while len(parts) < 4:
                parts.append("0")
            out.append(
                "hipLaunchKernelGGL(%s, %s, %s, %s, %s, %s)"
                % (name, parts[0], parts[1], parts[2], parts[3], args)
            )
            i = args_close + 1
            continue
        out.append(name)
        i = m.end()
    return "".join(out)


def emit_device(kernels: list[Kernel]) -> str:
    lines = [
        "// Generated by hip_split.py — Vortex device kernel.",
        "#include <hip/hip_device.h>",
        '#include "common.h"',
        "",
    ]
    for k in kernels:
        lines.append("namespace {")
        lines.append("void %s_body(%s) {%s}" % (k.name, k.params.strip(), k.body))
        lines.append("} // namespace")
        lines.append("")
        lines.append("struct %s_args {" % k.name)
        for ty, name in k.fields:
            lines.append("  %s %s;" % (ty, name))
        lines.append("};")
        lines.append("")
        call_args = ", ".join("arg->%s" % name for _, name in k.fields)
        lines.append("__kernel void %s(%s_args* __UNIFORM__ arg) {" % (k.name, k.name))
        lines.append("  %s_body(%s);" % (k.name, call_args))
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


def emit_host(src: str, kernels: list[Kernel]) -> str:
    # Strip kernel definitions from the end toward the start so spans stay valid.
    pieces = []
    last = len(src)
    for k in reversed(kernels):
        start, end = k.span
        pieces.append(src[end:last])
        last = start
    pieces.append(src[:last])
    stripped = "".join(reversed(pieces))
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return rewrite_launches(stripped)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--device", required=True)
    ap.add_argument("--host", required=True)
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        src = f.read()

    kernels = extract_kernels(src)
    if not kernels:
        print("error: no __global__ kernels in %s" % args.input, file=sys.stderr)
        return 1

    device = emit_device(kernels)
    host = emit_host(src, kernels)

    for path, text in ((args.device, device), (args.host, host)):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            if not text.endswith("\n"):
                f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
