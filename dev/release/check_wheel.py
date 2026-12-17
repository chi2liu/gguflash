#!/usr/bin/env python3
"""Release gate for a built wheel (standard library only).

    python3 dev/release/check_wheel.py dist/gguflash-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl [--tag vX.Y.Z]

Fails (exit 1) unless the wheel
  * is named gguflash-<version>-py3-none-manylinux_2_NN_x86_64.whl with no tag above glibc 2.28, and <version> matches --tag;
  * is under PyPI's default 100 MB file limit;
  * contains both engines and the tokenizer sidecar, marked executable;
  * carries no author or maintainer e-mail in its metadata;
  * contains no path from the machine that built it (/home/, /Users/, /mnt/, /root/) in any file, binaries included;
  * contains none of the extra strings listed, one per line, in the file named by $GGUFLASH_FORBIDDEN_FILE (CI keeps that
    list in a secret, so the list itself never appears in the repository).
"""
import argparse, os, re, sys, zipfile

LIMIT_MB = 100
REQUIRED_EXEC = ("gguflash/bin/cu12/gguflash", "gguflash/bin/cu13/gguflash", "gguflash/bin/llama-server")
HOST_PATHS = re.compile(rb"/(home|Users|mnt|root)/[A-Za-z0-9._-]+")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wheel")
    ap.add_argument("--tag", help="release tag, e.g. v0.1.2; the wheel version must match it")
    a = ap.parse_args()
    errors = []

    name = os.path.basename(a.wheel)
    # auditwheel names every manylinux level the binaries satisfy, e.g. manylinux_2_27_x86_64.manylinux_2_28_x86_64
    m = re.fullmatch(r"gguflash-(\d+\.\d+\.\d+(?:\.post\d+)?)-py3-none-((?:manylinux_\d+_\d+_x86_64\.?)+)\.whl", name)
    if not m:
        errors.append(f"unexpected file name {name} (want gguflash-<version>-py3-none-manylinux_2_NN_x86_64.whl)")
    else:
        if a.tag and m.group(1) != a.tag.lstrip("v"):
            errors.append(f"wheel version {m.group(1)} does not match tag {a.tag}")
        levels = [tuple(map(int, t.split("_")[1:3])) for t in m.group(2).split(".")]
        if max(levels) > (2, 28):
            errors.append(f"platform tags {m.group(2)} need a glibc newer than 2.28 (RHEL 8 would be excluded)")

    size_mb = os.path.getsize(a.wheel) / 2**20
    if size_mb >= LIMIT_MB:
        errors.append(f"wheel is {size_mb:.1f} MB, over PyPI's {LIMIT_MB} MB file limit")

    forbidden = []
    if os.environ.get("GGUFLASH_FORBIDDEN_FILE"):
        with open(os.environ["GGUFLASH_FORBIDDEN_FILE"], encoding="utf-8") as f:
            forbidden = [l.strip().lower().encode() for l in f if l.strip() and not l.startswith("#")]

    with zipfile.ZipFile(a.wheel) as z:
        infos = {i.filename: i for i in z.infolist()}
        for p in REQUIRED_EXEC:
            if p not in infos:
                errors.append(f"missing {p}")
            elif not (infos[p].external_attr >> 16) & 0o111:
                errors.append(f"{p} is not executable")
        meta = [n for n in infos if n.endswith(".dist-info/METADATA")]
        if len(meta) != 1:
            errors.append("expected exactly one METADATA file")
        else:
            head = z.read(meta[0]).decode("utf-8").split("\n\n", 1)[0]
            for field in ("Author-email", "Maintainer-email"):
                if re.search(rf"^{field}:", head, re.M | re.I):
                    errors.append(f"METADATA carries {field}")
        for n, info in infos.items():
            data = z.read(n)
            hit = HOST_PATHS.search(data)
            if hit:
                errors.append(f"{n} contains a build-host path: {hit.group(0).decode(errors='replace')}")
            low = data.lower()
            for s in forbidden:
                if s in low:
                    errors.append(f"{n} contains a forbidden string (entry {forbidden.index(s) + 1} of the list)")

    print(f"{name}: {size_mb:.1f} MB, {len(infos)} files, {len(forbidden)} extra forbidden strings checked")
    for e in errors:
        print("  FAIL:", e)
    if errors:
        return 1
    print("  OK: name, size, contents, metadata and leak checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
