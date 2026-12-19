#!/usr/bin/env python3
"""swiv_sign.py —— 给 Hexagon skel 打 / 重算 SWIV 段

背景
----
8397（soc_id 72 / DSP v81）对自编译 hexagon skel 的唯一硬校验是文件末尾的 SWIV 段。
这一段是普通的 ELF section（sh_type = 0xD3574956 = SHT_LOUSER | "SWIV"），
内容 16 字节：

    bytes[0:4]  = "SWIV"            (53 57 49 56)
    bytes[4:8]  = uint32 LE          = CRC32(...)
    bytes[8:16] = 0

    CRC32 输入 = concat_{PT_LOAD, 按 p_offset 升序}
                    ( file[p_offset : p_offset + p_filesz]
                      + 0x00 * (p_memsz - p_filesz) )

关键点是 **bss 要补零到 p_memsz** 再参与 CRC；只按 p_filesz 算在小文件上会“碰巧对”，
一遇到带 bss 的 skel 就全错（0818 反推失败就栽在这里）。

用法
----
    # 首次打段（输入没有 SWIV）：在文件末尾追加段表项 + SWIV
    ./swiv_sign.py libggml-htp-v81.so -o libggml-htp-v81.signed.so

    # 重签（已有 SWIV，例如改了代码段）：就地重算并覆盖值
    ./swiv_sign.py libggml-htp-v81.so --in-place

    # 只校验，不写
    ./swiv_sign.py some_skel.so --verify

设计约束
--------
1. 支持 ELF32（Hexagon skel 实际格式）与 ELF64。
2. 打段要求 section header table 位于文件末尾且后面没有 padding —— 编译器产物普遍满足；
   不满足时脚本会报错而不是猜。
3. CRC 只覆盖 PT_LOAD，因此“追加段表项 + SWIV”不会改变 CRC 值；实现上仍先算后写。
4. 不依赖 objcopy / Hexagon SDK，纯 python3 标准库。
"""

import argparse
import struct
import sys
import zlib

SWIV_MAGIC = b"SWIV"
SWIV_SH_TYPE = 0x80000000 | 0x53574956  # SHT_LOUSER + "SWIV"，注意不是 0x53574956
SWIV_SIZE = 16
PT_LOAD = 1

# section header 字段偏移（相对表项起点）
SH_OFF32 = dict(name=0, type=4, flags=8, addr=12, offset=16, size=20,
                link=24, info=28, align=32, entsize=36)
SH_OFF64 = dict(name=0, type=4, flags=8, addr=16, offset=24, size=32,
                link=40, info=44, align=48, entsize=56)


class ELF:
    def __init__(self, data: bytes):
        self.d = bytearray(data)
        if self.d[:4] != b"\x7fELF":
            raise ValueError("不是 ELF 文件")
        self.cls = self.d[4]
        if self.cls == 1:  # ELF32
            self.e_phoff, = struct.unpack_from("<I", self.d, 0x1C)
            self.e_shoff, = struct.unpack_from("<I", self.d, 0x20)
            self.e_phentsize, self.e_phnum = struct.unpack_from("<HH", self.d, 0x2A)
            self.e_shentsize, self.e_shnum = struct.unpack_from("<HH", self.d, 0x2E)
            self.e_shnum_field = 0x30
        elif self.cls == 2:  # ELF64
            self.e_phoff, = struct.unpack_from("<Q", self.d, 0x20)
            self.e_shoff, = struct.unpack_from("<Q", self.d, 0x28)
            self.e_phentsize, self.e_phnum = struct.unpack_from("<HH", self.d, 0x36)
            self.e_shentsize, self.e_shnum = struct.unpack_from("<HH", self.d, 0x3A)
            self.e_shnum_field = 0x3C
        else:
            raise ValueError(f"未知 EI_CLASS={self.cls}")

    # ---------- 基础读写 ----------
    def _sh_base(self, i):
        return self.e_shoff + i * self.e_shentsize

    def sh_type(self, i):
        return struct.unpack_from("<I", self.d, self._sh_base(i) + SH_OFF32["type"])[0]

    def sh_get(self, i, name, width):
        off = self._sh_base(i) + (SH_OFF32 if self.cls == 1 else SH_OFF64)[name]
        return struct.unpack_from("<I" if width == 4 else "<Q", self.d, off)[0]

    def sh_set(self, buf, i, name, value, width):
        off = self._sh_base(i) + (SH_OFF32 if self.cls == 1 else SH_OFF64)[name]
        struct.pack_into("<I" if width == 4 else "<Q", buf, off, value)

    def pw(self):
        return 4 if self.cls == 1 else 8

    # ---------- 语义查询 ----------
    def pt_loads(self):
        """返回 [(p_offset, p_filesz, p_memsz), ...]，按 p_offset 升序。"""
        out = []
        for i in range(self.e_phnum):
            base = self.e_phoff + i * self.e_phentsize
            if self.cls == 1:
                p_type, p_offset, _, _, p_filesz, p_memsz = struct.unpack_from("<IIIIII", self.d, base)
            else:
                p_type, _, p_offset, _, _, p_filesz, p_memsz = struct.unpack_from(
                    "<IIQQQQQ", self.d, base)
            if p_type == PT_LOAD:
                out.append((p_offset, p_filesz, p_memsz))
        return sorted(out)

    def find_swiv(self):
        """返回 {'idx','sh_offset','sh_size'}；没有则 None。"""
        for i in range(self.e_shnum):
            if self.sh_type(i) == SWIV_SH_TYPE:
                return dict(idx=i,
                            sh_offset=self.sh_get(i, "offset", self.pw()),
                            sh_size=self.sh_get(i, "size", self.pw()))
        return None

    def swiv_crc(self):
        blob = b"".join(bytes(self.d[o:o + fs]) + b"\x00" * (ms - fs)
                        for o, fs, ms in self.pt_loads())
        return zlib.crc32(blob) & 0xFFFFFFFF

    # ---------- 动作 ----------
    def verify(self):
        s = self.find_swiv()
        if not s:
            return dict(ok=False, reason="没有 SWIV 段")
        stored, = struct.unpack_from("<I", self.d, s["sh_offset"] + 4)
        calc = self.swiv_crc()
        return dict(ok=(stored == calc), stored=stored, calc=calc,
                    sh_offset=s["sh_offset"], sh_size=s["sh_size"])

    def sign(self):
        """有 SWIV → 就地重算；无 SWIV → 追加段表项 + 段内容。返回动作名。

        顺序很重要：ELF header 位于第一个 PT_LOAD 内（p_offset=0），
        改 e_shnum 会改变 CRC 输入，所以必须**先把所有 ELF 结构改完，最后算 CRC**
        （踩过一次：先算 CRC 再改 e_shnum → 写入值与实际不符，加载报 0x80000406）。
        """
        s = self.find_swiv()
        if s:
            if s["sh_size"] != SWIV_SIZE:
                raise RuntimeError(f"已有 SWIV 段大小异常: {s['sh_size']}")
            crc = self.swiv_crc()
            struct.pack_into("<I", self.d, s["sh_offset"] + 4, crc)
            return f"resign(crc=0x{crc:08x})"

        sh_end = self.e_shoff + self.e_shnum * self.e_shentsize
        if sh_end != len(self.d):
            raise RuntimeError(
                f"section header table 不结尾于文件末尾（0x{sh_end:x} vs 0x{len(self.d):x}），"
                "本脚本不做重排；请先用 objcopy 去掉尾部 padding，或扩展脚本")

        # 1) 新段表项（全 0 → sh_name=0 无名，与高通官方 skel 一致）
        sh_offset = len(self.d) + self.e_shentsize
        new_sh = bytearray(self.e_shentsize)
        struct.pack_into("<I", new_sh, SH_OFF32["type"], SWIV_SH_TYPE)
        if self.cls == 1:
            struct.pack_into("<II", new_sh, SH_OFF32["offset"], sh_offset, SWIV_SIZE)
        else:
            struct.pack_into("<QQ", new_sh, SH_OFF64["offset"], sh_offset, SWIV_SIZE)
        self.d += new_sh

        # 2) SWIV 占位（CRC 稍后填）
        self.d += SWIV_MAGIC + b"\x00" * 12

        # 3) 段数 +1（这一步会改动 PT_LOAD 内字节，必须在算 CRC 之前完成）
        struct.pack_into("<H", self.d, self.e_shnum_field, self.e_shnum + 1)

        # 4) 所有 ELF 修改完成后才能算 CRC
        crc = self.swiv_crc()
        struct.pack_into("<I", self.d, sh_offset + 4, crc)
        return f"append(crc=0x{crc:08x})"


def main():
    ap = argparse.ArgumentParser(description="给 Hexagon skel 打/重算 SWIV 段")
    ap.add_argument("input", help="输入 skel (.so)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("-o", "--output", help="输出文件（默认覆盖输入需显式 --in-place）")
    g.add_argument("--in-place", action="store_true", help="就地修改输入文件")
    g.add_argument("--verify", action="store_true", help="只校验，不写文件")
    args = ap.parse_args()

    raw = open(args.input, "rb").read()
    elf = ELF(raw)

    print(f"文件    : {args.input}")
    print(f"格式    : ELF{32 if elf.cls == 1 else 64}, {len(raw)} B")
    print(f"PT_LOAD : " + ", ".join(f"[off=0x{o:x} filesz=0x{fs:x} memsz=0x{ms:x}]"
                                  for o, fs, ms in elf.pt_loads()))
    print(f"段数    : {elf.e_shnum}, 段表 @0x{elf.e_shoff:x}, 段表末尾 @0x{elf.e_shoff + elf.e_shnum * elf.e_shentsize:x}")

    if args.verify:
        r = elf.verify()
        if r["ok"]:
            print(f"校验    : OK  stored=calc=0x{r['stored']:08x}")
            return 0
        if "stored" in r:
            print(f"校验    : FAIL  stored=0x{r['stored']:08x} calc=0x{r['calc']:08x}")
        else:
            print(f"校验    : FAIL  {r['reason']}")
        return 1

    action = elf.sign()
    print(f"动作    : {action}")

    # 写盘前自检
    chk = ELF(bytes(elf.d)).verify()
    if not chk["ok"]:
        print(f"自检    : FAIL {chk}")
        return 2
    s = ELF(bytes(elf.d)).find_swiv()
    print(f"结果    : SWIV @0x{s['sh_offset']:x} size=0x{s['sh_size']:x} "
          f"crc=0x{chk['stored']:08x} 段数={ELF(bytes(elf.d)).e_shnum}")

    if args.in_place:
        out = args.input
    elif args.output:
        out = args.output
    else:
        print("错误：需要 -o <output> 或 --in-place")
        return 3
    open(out, "wb").write(elf.d)
    print(f"已写入  : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
