"""Rebuild the benchmark files that come from DL3DV and from Tanks and Temples.

The input images and reference views of the 20 familiar objects are frames of DL3DV-10K scenes, and those of
OOD_Truck are frames of the Tanks and Temples Truck image set. benchmark/source_frames.csv lists them, one row per
file, with the scene, the frame, the transform and the md5 of the file. This script reads your own copy of the two
datasets, applies the transforms and checks every file it writes against its md5.

    python benchmark_build/fetch_frames.py --dl3dv DL3DV_DIR --tanks-and-temples TT_DIR --out benchmark

DL3DV_DIR holds DL3DV-ALL-960P scenes, either as released (<subset>/<scene>.zip, or <scene>.zip) or unpacked
(<subset>/<scene>/images_4/frame_NNNNN.png, or <scene>/images_4/frame_NNNNN.png). TT_DIR holds the Truck image set,
as released (Truck.zip) or unpacked (Truck/000001.jpg ..., or the JPEG files directly).

Transforms (column `transform`):
    none                          the file's bytes, unchanged
    png                           decoded to 8-bit RGB and written as PNG
    mirror, png                   mirrored left to right, then written as PNG
    resize 960x540 lanczos, png   resized to 960 x 540 with the Lanczos filter, then written as PNG
    lossless jpeg mirror          mirrored left to right inside the JPEG data, without decoding the pixels

PNG files are written by Pillow with its default settings and without metadata. The script needs Pillow only.
"""
import argparse
import csv
import hashlib
import io
import os
import struct
import sys
import zipfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------- sources

class Sources:
    """Find a frame in the user's copy of DL3DV-ALL-960P or of the Tanks and Temples Truck image set."""

    def __init__(self, dl3dv, tanks):
        self.roots = {"DL3DV": dl3dv, "TanksAndTemples": tanks}
        self.zips = {}

    def _zip(self, path):
        if path not in self.zips:
            self.zips[path] = zipfile.ZipFile(path)
        return self.zips[path]

    def read(self, row):
        root = self.roots[row["dataset"]]
        if not root:
            return None, "no folder given for " + row["dataset"]
        scene, name = row["scene"], row["source_file"]
        if row["dataset"] == "DL3DV":
            zips = [os.path.join(root, row["subset"], scene + ".zip"), os.path.join(root, scene + ".zip")]
            members = [scene + "/" + name]
            files = [os.path.join(root, row["subset"], scene, name), os.path.join(root, scene, name)]
        else:
            zips = [os.path.join(root, scene + ".zip")]
            members = [name, scene + "/" + name]
            files = [os.path.join(root, scene, name), os.path.join(root, name)]
        for p in files:
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    return f.read(), p
        for z in zips:
            if os.path.isfile(z):
                zf = self._zip(z)
                for m in members:
                    try:
                        return zf.read(m), z + ":" + m
                    except KeyError:
                        pass
        return None, "not found: %s %s" % (scene, name)


# ----------------------------------------------------------------------------------------------- transforms

def to_png(im):
    """Write an image as PNG with Pillow's default settings and no metadata."""
    out = Image.frombytes("RGB", im.size, im.tobytes())
    b = io.BytesIO()
    out.save(b, format="PNG")
    return b.getvalue()


def apply(transform, data):
    if transform == "none":
        return data
    if transform == "lossless jpeg mirror":
        return jpeg_mirror(data)
    steps = [s.strip() for s in transform.split(",")]
    if steps[-1] != "png":
        raise ValueError("unknown transform: " + transform)
    im = Image.open(io.BytesIO(data)).convert("RGB")
    for s in steps[:-1]:
        if s == "mirror":
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        elif s == "resize 960x540 lanczos":
            im = im.resize((960, 540), Image.LANCZOS)
        else:
            raise ValueError("unknown transform: " + transform)
    return to_png(im)


# ----------------------------------------------------------------------------------------------- lossless JPEG mirror
# A baseline JPEG is mirrored left to right by reversing the order of the 8 x 8 coefficient blocks in each row and
# negating the coefficients of odd horizontal frequency. The quantisation tables and markers are kept; the data are
# written again with the standard Huffman tables of the JPEG specification (Annex K.3), as libjpeg's lossless
# transcoder does. Only what the Truck frames need is supported: baseline Huffman coding, one interleaved scan, no
# restart markers, and a width that is a whole number of MCUs.

ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
          14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46,
          53, 60, 61, 54, 47, 55, 62, 63]
ODD_COLUMN = [ZIGZAG[k] % 2 == 1 for k in range(64)]

STD_TABLES = {  # (class, id): (counts of codes of length 1..16, symbols)
    (0, 0): ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], list(range(12))),
    (0, 1): ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], list(range(12))),
    (1, 0): ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d], [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa]),
    (1, 1): ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
        0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
        0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
        0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa]),
}


def huffman_codes(counts, symbols):
    """Code and length of each symbol (JPEG specification, Annex C)."""
    codes, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            codes[symbols[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return codes


def decode_table(counts, symbols):
    """Lookup on the next 16 bits: (symbol, code length)."""
    table = [None] * 65536
    for s, (code, length) in huffman_codes(counts, symbols).items():
        lo = code << (16 - length)
        table[lo:lo + (1 << (16 - length))] = [(s, length)] * (1 << (16 - length))
    return table


def segments(data):
    """Marker segments up to the scan: (marker, payload). Returns them and the offset of the scan data."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG file")
    out, i = [], 2
    while True:
        while data[i] == 0xFF and data[i + 1] == 0xFF:
            i += 1
        if data[i] != 0xFF:
            raise ValueError("bad marker")
        m = data[i + 1]
        n = struct.unpack(">H", data[i + 2:i + 4])[0]
        out.append((m, data[i + 4:i + 2 + n]))
        i += 2 + n
        if m == 0xDA:
            return out, i


def jpeg_mirror(data):
    segs, start = segments(data)
    frame, scan, tables, quant = None, None, {}, []
    for m, p in segs:
        if m in (0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            raise ValueError("only baseline JPEG files are supported")
        if m == 0xDD and struct.unpack(">H", p[:2])[0]:
            raise ValueError("restart markers are not supported")
        if m == 0xC0:
            prec, h, w, nc = struct.unpack(">BHHB", p[:6])
            frame = (h, w, [(p[6 + 3 * c], p[7 + 3 * c] >> 4, p[7 + 3 * c] & 15, p[8 + 3 * c]) for c in range(nc)])
        if m == 0xC4:
            j = 0
            while j < len(p):
                tc, th = p[j] >> 4, p[j] & 15
                counts = list(p[j + 1:j + 17])
                n = sum(counts)
                tables[(tc, th)] = (counts, list(p[j + 17:j + 17 + n]))
                j += 17 + n
        if m == 0xDB:
            j = 0
            while j < len(p):
                pq, tq = p[j] >> 4, p[j] & 15
                size = 128 if pq else 64
                quant.append((tq, p[j:j + 1 + size]))
                j += 1 + size
        if m == 0xDA:
            ns = p[0]
            scan = [(p[1 + 2 * k], p[2 + 2 * k] >> 4, p[2 + 2 * k] & 15) for k in range(ns)]
            if p[1 + 2 * ns:4 + 2 * ns] != b"\x00\x3f\x00":
                raise ValueError("only one sequential scan is supported")
    height, width, comps = frame
    hmax, vmax = max(c[1] for c in comps), max(c[2] for c in comps)
    if width % (8 * hmax):
        raise ValueError("the width must be a whole number of MCUs")
    if len(scan) != len(comps):
        raise ValueError("only one interleaved scan is supported")
    end = data.rindex(b"\xff\xd9")
    ecs = data[start:end].rstrip(b"\xff")
    for k in range(0xD0, 0xD8):
        if b"\xff" + bytes([k]) in ecs:
            raise ValueError("restart markers are not supported")
    bits = ecs.replace(b"\xff\x00", b"\xff") + b"\x00" * 8

    info = {c[0]: c for c in comps}
    mcux, mcuy = width // (8 * hmax), -(-height // (8 * vmax))
    geo = []
    for cid, td, ta in scan:
        _, hs, vs, _ = info[cid]
        wb, hb = -(-width * hs // (8 * hmax)), -(-height * vs // (8 * vmax))
        geo.append(dict(h=hs, v=vs, wb=wb, hb=hb, last_w=wb % hs or hs, last_h=hb % vs or vs,
                        dc=decode_table(*tables[(0, td)]), ac=decode_table(*tables[(1, ta)])))
    blocks = [[[None] * (mcux * g["h"]) for _ in range(mcuy * g["v"])] for g in geo]

    # decode every block of the scan
    pos = 0
    pred = [0] * len(geo)
    for my in range(mcuy):
        for mx in range(mcux):
            for ci, g in enumerate(geo):
                dct, act = g["dc"], g["ac"]
                for yy in range(g["v"]):
                    row = blocks[ci][my * g["v"] + yy]
                    for xx in range(g["h"]):
                        b = pos >> 3
                        peek = (int.from_bytes(bits[b:b + 4], "big") >> (16 - (pos & 7))) & 0xFFFF
                        s, n = dct[peek]
                        pos += n
                        dc = 0
                        if s:
                            b = pos >> 3
                            v = (int.from_bytes(bits[b:b + 4], "big") >> (32 - (pos & 7) - s)) & ((1 << s) - 1)
                            pos += s
                            dc = v if v >= 1 << (s - 1) else v - (1 << s) + 1
                        pred[ci] += dc
                        acs, k = [], 1
                        while k < 64:
                            b = pos >> 3
                            peek = (int.from_bytes(bits[b:b + 4], "big") >> (16 - (pos & 7))) & 0xFFFF
                            rs, n = act[peek]
                            pos += n
                            r, s = rs >> 4, rs & 15
                            if s == 0:
                                if r != 15:
                                    break
                                k += 16
                                continue
                            k += r
                            b = pos >> 3
                            v = (int.from_bytes(bits[b:b + 4], "big") >> (32 - (pos & 7) - s)) & ((1 << s) - 1)
                            pos += s
                            acs.append((k, v if v >= 1 << (s - 1) else v - (1 << s) + 1))
                            k += 1
                        row[mx * g["h"] + xx] = (pred[ci], acs)

    # mirror: reverse the blocks of each row and negate the odd horizontal frequencies
    for ci, g in enumerate(geo):
        for r, row in enumerate(blocks[ci]):
            blocks[ci][r] = [(dc, [(k, -v if ODD_COLUMN[k] else v) for k, v in acs]) for dc, acs in reversed(row)]

    # encode with the standard tables; blocks below the image are written as libjpeg writes them:
    # zero AC coefficients and the DC value of the block before them
    codes = {key: huffman_codes(*val) for key, val in STD_TABLES.items()}
    out = bytearray()
    acc, nacc = 0, 0

    def put(code, length):
        nonlocal acc, nacc
        acc = (acc << length) | code
        nacc += length
        while nacc >= 8:
            nacc -= 8
            byte = (acc >> nacc) & 0xFF
            out.append(byte)
            if byte == 0xFF:
                out.append(0)
        acc &= (1 << nacc) - 1

    std_ids = [0 if ci == 0 else 1 for ci in range(len(geo))]
    pred = [0] * len(geo)
    for my in range(mcuy):
        for mx in range(mcux):
            seq = []
            for ci, g in enumerate(geo):
                count = g["h"] if mx < mcux - 1 else g["last_w"]
                for yy in range(g["v"]):
                    xx = 0
                    if my < mcuy - 1 or yy < g["last_h"]:
                        row = blocks[ci][my * g["v"] + yy]
                        for xx in range(count):
                            seq.append((ci, row[mx * g["h"] + xx]))
                        xx = count
                    for _ in range(xx, g["h"]):
                        seq.append((ci, (seq[-1][1][0], [])))
            for ci, (dc, acs) in seq:
                t = std_ids[ci]
                diff = dc - pred[ci]
                pred[ci] = dc
                s = abs(diff).bit_length()
                put(*codes[(0, t)][s])
                if s:
                    put(diff if diff > 0 else diff + (1 << s) - 1, s)
                actab, last = codes[(1, t)], 0
                for k, v in acs:
                    r = k - last - 1
                    while r > 15:
                        put(*actab[0xF0])
                        r -= 16
                    s = abs(v).bit_length()
                    put(*actab[(r << 4) | s])
                    put(v if v > 0 else v + (1 << s) - 1, s)
                    last = k
                if last < 63:
                    put(*actab[0x00])
    if nacc:
        put((1 << (8 - nacc)) - 1, 8 - nacc)

    # markers in the order libjpeg writes them
    res = bytearray(b"\xff\xd8")
    jfif = next((p for m, p in segs if m == 0xE0 and p[:5] == b"JFIF\x00"), None)
    if jfif is not None:
        body = b"JFIF\x00" + jfif[5:12] + b"\x00\x00"
        res += b"\xff\xe0" + struct.pack(">H", len(body) + 2) + body
    for m, p in segs:
        if (0xE0 <= m <= 0xEF or m == 0xFE) and not (m == 0xE0 and p[:5] == b"JFIF\x00"):
            res += bytes([0xFF, m]) + struct.pack(">H", len(p) + 2) + p
    qt = dict(quant)
    sent = []
    for cid, hs, vs, tq in comps:
        if tq not in sent:
            res += b"\xff\xdb" + struct.pack(">H", len(qt[tq]) + 2) + qt[tq]
            sent.append(tq)
    sof = struct.pack(">BHHB", 8, height, width, len(comps)) + b"".join(
        bytes([cid, (hs << 4) | vs, tq]) for cid, hs, vs, tq in comps)
    res += b"\xff\xc0" + struct.pack(">H", len(sof) + 2) + sof
    sent = []
    for ci in range(len(geo)):
        for tc in (0, 1):
            key = (tc, std_ids[ci])
            if key not in sent:
                counts, symbols = STD_TABLES[key]
                body = bytes([(tc << 4) | key[1]]) + bytes(counts) + bytes(symbols)
                res += b"\xff\xc4" + struct.pack(">H", len(body) + 2) + body
                sent.append(key)
    sos = bytes([len(scan)]) + b"".join(bytes([cid, (std_ids[ci] << 4) | std_ids[ci]])
                                        for ci, (cid, td, ta) in enumerate(scan)) + b"\x00\x3f\x00"
    res += b"\xff\xda" + struct.pack(">H", len(sos) + 2) + sos
    res += out + b"\xff\xd9"
    return bytes(res)


# ----------------------------------------------------------------------------------------------- main

def md5(b):
    return hashlib.md5(b).hexdigest()


def rgb_md5(b):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    return md5(im.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dl3dv", help="folder with DL3DV-ALL-960P scenes (zips or unpacked)")
    ap.add_argument("--tanks-and-temples", dest="tanks", help="folder with the Truck image set (Truck.zip or unpacked)")
    ap.add_argument("--csv", default=None, help="the list of files (default: source_frames.csv in --out)")
    ap.add_argument("--out", default="benchmark", help="the benchmark folder to write into")
    ap.add_argument("--objects", nargs="*", help="only these objects")
    a = ap.parse_args()

    path = a.csv or os.path.join(a.out, "source_frames.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.objects:
        rows = [r for r in rows if r["object"] in a.objects]
    src = Sources(a.dl3dv, a.tanks)
    done, other_bytes, missing, wrong = 0, [], [], []
    cache = {}
    for r in rows:
        key = (r["dataset"], r["scene"], r["source_file"], r["transform"])
        if key not in cache:
            data, where = src.read(r)
            cache[key] = apply(r["transform"], data) if data is not None else where
        out = cache[key]
        if isinstance(out, str):
            missing.append((r["target"], out))
            continue
        target = os.path.join(a.out, r["target"])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(out)
        if md5(out) == r["md5"]:
            done += 1
        elif r["rgb_md5"] and rgb_md5(out) == r["rgb_md5"]:
            other_bytes.append(r["target"])
        else:
            wrong.append(r["target"])
    print("%d of %d files identical to the benchmark's files" % (done, len(rows)))
    if other_bytes:
        print("%d files have the same pixels but other PNG bytes (another PNG encoder):" % len(other_bytes))
        for t in other_bytes:
            print("   ", t)
    for t, why in missing:
        print("missing source for %s (%s)" % (t, why))
    for t in wrong:
        print("DIFFERENT:", t)
    decoded_jpeg = {r["target"] for r in rows if r["source_file"].endswith(".jpg") and r["transform"].endswith("png")}
    if decoded_jpeg & set(wrong) and not libjpeg_turbo():
        print("note: this Pillow decodes JPEG files with another library than libjpeg-turbo. Files made from a "
              "decoded JPEG frame need a Pillow built on libjpeg-turbo, as in Pillow's own wheels.")
    sys.exit(1 if (missing or wrong) else 0)


def libjpeg_turbo():
    try:
        from PIL import features
        return bool(features.check_feature("libjpeg_turbo"))
    except Exception:
        return False


if __name__ == "__main__":
    main()
