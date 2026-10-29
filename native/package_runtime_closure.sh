#!/bin/sh
# Package the producer's llama.cpp runtime into the model reference.
#
# The installed llama.cpp dylibs reference Homebrew prefixes and a build-time backend
# directory. This script copies the exact runtime that built the producer, rewrites every
# Mach-O install name to @rpath, bundles the ggml backend plugins next to the producer
# binary (ggml searches its own executable directory), retargets the baked-in
# GGML_BACKEND_DIR literal, re-signs ad-hoc and records digests in lib/closure.json.
# The result has no path outside the reference and no Homebrew requirement.
#
# usage: package_runtime_closure.sh --ref DIR [--binary PATH]
#                                   [--llama-prefix DIR] [--ggml-prefix DIR] [--libomp-prefix DIR]

set -eu

die() {
    printf 'package_runtime_closure: %s\n' "$1" >&2
    exit 1
}

say() {
    printf '%s\n' "$1"
}

usage() {
    cat <<'EOF'
package_runtime_closure.sh --ref DIR [options]

  --ref DIR             model reference to package (holds native.json and bin/wevisone-ground)
  --binary PATH         freshly built producer to install (default: DIR/bin/wevisone-ground)
  --llama-prefix DIR    llama.cpp install (default: $LLAMA_PREFIX or brew --prefix llama.cpp)
  --ggml-prefix DIR     ggml install (default: $GGML_PREFIX or brew --prefix ggml)
  --libomp-prefix DIR   libomp install (default: $LIBOMP_PREFIX or brew --prefix libomp)
EOF
}

REF=""
BUILD_BINARY=""
LLAMA_PREFIX="${LLAMA_PREFIX:-}"
GGML_PREFIX="${GGML_PREFIX:-}"
LIBOMP_PREFIX="${LIBOMP_PREFIX:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --ref) REF="$2"; shift 2 ;;
        --binary) BUILD_BINARY="$2"; shift 2 ;;
        --llama-prefix) LLAMA_PREFIX="$2"; shift 2 ;;
        --ggml-prefix) GGML_PREFIX="$2"; shift 2 ;;
        --libomp-prefix) LIBOMP_PREFIX="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$REF" ] || die "--ref is required (see --help)"
[ -d "$REF" ] || die "model reference not found: $REF"
[ -f "$REF/native.json" ] || die "missing $REF/native.json"
REF=$(cd "$REF" && pwd)

[ -n "$LLAMA_PREFIX" ] || LLAMA_PREFIX=$(brew --prefix llama.cpp 2>/dev/null || true)
[ -n "$GGML_PREFIX" ] || GGML_PREFIX=$(brew --prefix ggml 2>/dev/null || true)
[ -n "$LIBOMP_PREFIX" ] || LIBOMP_PREFIX=$(brew --prefix libomp 2>/dev/null || true)
[ -n "$LLAMA_PREFIX" ] || die "set --llama-prefix or LLAMA_PREFIX"
[ -n "$GGML_PREFIX" ] || die "set --ggml-prefix or GGML_PREFIX"
[ -n "$LIBOMP_PREFIX" ] || die "set --libomp-prefix or LIBOMP_PREFIX"

# Runtime identity comes from the reference pin, not from the machine.
RUNTIME=$(python3 - "$REF/native.json" <<'PY'
import json, sys
runtime = json.load(open(sys.argv[1]))["runtime"]
print(runtime["version"], runtime.get("commit", ""), runtime.get("build", 0))
PY
)
VERSION=$(printf '%s' "$RUNTIME" | awk '{print $1}')
COMMIT=$(printf '%s' "$RUNTIME" | awk '{print $2}')
BUILD=$(printf '%s' "$RUNTIME" | awk '{print $3}')
[ -n "$VERSION" ] || die "native.json runtime.version is empty"

LLAMA_VERSIONED="$LLAMA_PREFIX/lib/libllama.$VERSION.dylib"
[ -f "$LLAMA_VERSIONED" ] || die "installed llama.cpp is not $VERSION: missing $LLAMA_VERSIONED"
for f in "$LLAMA_PREFIX/lib/libmtmd.$VERSION.dylib"; do
    [ -f "$f" ] || die "missing $f"
done

GGML_MATCHES=$(ls "$GGML_PREFIX"/lib/libggml.0.*.dylib 2>/dev/null | wc -l | tr -d ' ')
[ "$GGML_MATCHES" = "1" ] || die "expected exactly one libggml.0.*.dylib in $GGML_PREFIX/lib, found $GGML_MATCHES"
GGML_VERSIONED=$(ls "$GGML_PREFIX"/lib/libggml.0.*.dylib)
GGML_VERSION=$(basename "$GGML_VERSIONED" | sed 's/^libggml\.//; s/\.dylib$//')
GGML_BASE_VERSIONED="$GGML_PREFIX/lib/libggml-base.$GGML_VERSION.dylib"
[ -f "$GGML_BASE_VERSIONED" ] || die "missing $GGML_BASE_VERSIONED"
[ -f "$LIBOMP_PREFIX/lib/libomp.dylib" ] || die "missing $LIBOMP_PREFIX/lib/libomp.dylib"
[ -d "$GGML_PREFIX/libexec" ] || die "missing ggml backend plugin directory $GGML_PREFIX/libexec"

if [ -z "$BUILD_BINARY" ]; then
    BUILD_BINARY="$REF/bin/wevisone-ground"
fi
[ -f "$BUILD_BINARY" ] || die "producer binary not found: $BUILD_BINARY"

say "runtime      llama.cpp $VERSION (build $BUILD, commit ${COMMIT:-unknown})"
say "ggml         $GGML_VERSION ($GGML_PREFIX)"
say "reference    $REF"

STAGE="$REF/.closure-stage.$$"
trap 'rm -rf "$STAGE"' EXIT INT TERM
mkdir -p "$STAGE/lib" "$STAGE/bin"

cp -f "$LLAMA_PREFIX/lib/libmtmd.$VERSION.dylib" "$STAGE/lib/libmtmd.0.dylib"
cp -f "$LLAMA_VERSIONED" "$STAGE/lib/libllama.0.dylib"
cp -f "$GGML_VERSIONED" "$STAGE/lib/libggml.0.dylib"
cp -f "$GGML_BASE_VERSIONED" "$STAGE/lib/libggml-base.0.dylib"
cp -f "$LIBOMP_PREFIX/lib/libomp.dylib" "$STAGE/lib/libomp.dylib"
chmod u+w "$STAGE"/lib/*.dylib

set -- "$GGML_PREFIX"/libexec/*.so
[ -e "$1" ] || die "no ggml backend plugins in $GGML_PREFIX/libexec"
cp -f "$@" "$STAGE/bin/"
chmod u+w "$STAGE"/bin/*.so

cp -f "$BUILD_BINARY" "$STAGE/bin/wevisone-ground"
chmod u+w "$STAGE/bin/wevisone-ground"

# Libraries are identified as @rpath/<file>; every dependent image carries the rpath
# that resolves to the packaged lib directory.
for f in "$STAGE"/lib/*.dylib; do
    install_name_tool -id "@rpath/$(basename "$f")" "$f"
    install_name_tool -add_rpath "@loader_path" "$f" 2>/dev/null || true
done
for f in "$STAGE/bin/wevisone-ground" "$STAGE"/bin/*.so; do
    install_name_tool -add_rpath "@loader_path/../lib" "$f" 2>/dev/null || true
done

for f in "$STAGE"/lib/*.dylib "$STAGE/bin/wevisone-ground" "$STAGE"/bin/*.so; do
    for dep in $(otool -L "$f" | tail -n +2 | sed 's/^[[:space:]]*//; s/ (compatibility.*//'); do
        case "$dep" in
            /opt/homebrew/*|/usr/local/*)
                base=$(basename "$dep")
                [ -f "$STAGE/lib/$base" ] || die "$(basename "$f") depends on $dep, which is not part of the closure"
                install_name_tool -change "$dep" "@rpath/$base" "$f"
                ;;
        esac
    done
done

# ggml's backend loader searches its compile-time GGML_BACKEND_DIR before the executable
# directory. That path is a Homebrew cellar directory; retarget it so a backend can only
# come from the packaged bin/ directory on every machine.
python3 - "$STAGE/lib/libggml.0.dylib" <<'PY'
import re
import sys

path = sys.argv[1]
data = open(path, "rb").read()
candidates = sorted(set(re.findall(rb"/[^\x00]{3,200}/libexec", data)))
if len(candidates) != 1:
    raise SystemExit("expected one GGML_BACKEND_DIR literal, found %r" % (candidates,))
old = candidates[0]
replacement = b"/nonexistent/wevis-ggml-backend"
if len(replacement) > len(old):
    raise SystemExit("replacement path is longer than %s" % old.decode())
patched = data.replace(old, replacement + b"\x00" * (len(old) - len(replacement)), 1)
if patched.count(b"/opt/homebrew") or patched.count(b"/usr/local"):
    raise SystemExit("libggml still contains a machine path")
open(path, "wb").write(patched)
print("retargeted GGML_BACKEND_DIR: %s -> %s" % (old.decode(), replacement.decode()))
PY

for f in "$STAGE"/lib/*.dylib "$STAGE/bin/wevisone-ground" "$STAGE"/bin/*.so; do
    codesign --force --sign - "$f" >/dev/null 2>&1 || die "codesign failed for $f"
done

# Verification: the closure must stand on its own.
for f in "$STAGE"/lib/*.dylib "$STAGE/bin/wevisone-ground" "$STAGE"/bin/*.so; do
    for dep in $(otool -L "$f" | tail -n +2 | sed 's/^[[:space:]]*//; s/ (compatibility.*//'); do
        case "$dep" in
            @rpath/*)
                base=${dep#@rpath/}
                [ -f "$STAGE/lib/$base" ] || die "$(basename "$f") does not resolve $dep inside the closure"
                ;;
            /usr/lib/*|/System/Library/*)
                ;;
            *)
                die "$(basename "$f") keeps a non-portable dependency: $dep"
                ;;
        esac
    done
    codesign --verify "$f" >/dev/null 2>&1 || die "signature does not verify for $f"
done
if otool -L "$STAGE/bin/wevisone-ground" | grep -q '/opt/homebrew\|/usr/local'; then
    die "producer binary still references a machine path"
fi

mkdir -p "$STAGE/lib/licenses"
[ -f "$GGML_PREFIX/LICENSE" ] || die "missing ggml LICENSE in $GGML_PREFIX"
cp -f "$GGML_PREFIX/LICENSE" "$STAGE/lib/licenses/ggml-LICENSE"
[ -f "$LLAMA_PREFIX/LICENSE" ] || die "missing llama.cpp LICENSE in $LLAMA_PREFIX"
cp -f "$LLAMA_PREFIX/LICENSE" "$STAGE/lib/licenses/llama.cpp-LICENSE"
[ -f "$LIBOMP_PREFIX/LICENSE.TXT" ] || die "missing libomp LICENSE.TXT in $LIBOMP_PREFIX"
cp -f "$LIBOMP_PREFIX/LICENSE.TXT" "$STAGE/lib/licenses/libomp-LICENSE.TXT"

if [ -d "$REF/lib" ]; then
    rm -rf "$REF/.lib.old"
    mv "$REF/lib" "$REF/.lib.old"
fi
mv "$STAGE/lib" "$REF/lib"
if [ -d "$REF/bin" ]; then
    rm -rf "$REF/.bin.old"
    mv "$REF/bin" "$REF/.bin.old"
fi
mv "$STAGE/bin" "$REF/bin"
rm -rf "$REF/.lib.old" "$REF/.bin.old"

python3 - "$REF" "$VERSION" "$COMMIT" "$BUILD" "$GGML_VERSION" <<'PY'
import hashlib
import json
import os
import sys

ref, version, commit, build, ggml_version = sys.argv[1:6]

roles = {
    "lib/libmtmd.0.dylib": "mtmd",
    "lib/libllama.0.dylib": "llama",
    "lib/libggml.0.dylib": "ggml",
    "lib/libggml-base.0.dylib": "ggml-base",
    "lib/libomp.dylib": "openmp-runtime",
    "bin/wevisone-ground": "producer",
}

files = []
for root, _dirs, names in os.walk(os.path.join(ref, "bin")):
    for name in sorted(names):
        if name.endswith(".so"):
            rel = os.path.relpath(os.path.join(root, name), ref)
            roles[rel] = "ggml-backend-plugin"

for rel in sorted(roles):
    path = os.path.join(ref, rel)
    data = open(path, "rb").read()
    files.append({
        "path": rel,
        "role": roles[rel],
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    })

closure = {
    "schema": "wevis.runtime.closure/v1",
    "runtime": {"library": "llama.cpp", "version": version, "commit": commit, "build": int(build)},
    "ggml_version": ggml_version,
    "root": ".",
    "layout": {
        "libraries": "lib",
        "plugins": "bin",
        "executable_rpath": "@loader_path/../lib",
        "plugin_rpath": "@loader_path/../lib",
        "library_rpath": "@loader_path",
    },
    "relocations": [
        {"kind": "install-name", "file": "bin/wevisone-ground", "to": "@rpath/<library>"},
        {"kind": "install-name", "file": "lib/*.dylib", "to": "@rpath/<library>"},
        {"kind": "literal", "file": "lib/libggml.0.dylib", "symbol": "GGML_BACKEND_DIR",
         "to": "/nonexistent/wevis-ggml-backend",
         "why": "ggml falls back to its executable directory, which holds the packaged plugins"},
    ],
    "files": files,
}
manifest_path = os.path.join(ref, "lib", "closure.json")
with open(manifest_path, "w") as handle:
    json.dump(closure, handle, indent=2)
    handle.write("\n")

native_path = os.path.join(ref, "native.json")
native = json.load(open(native_path))
runtime = native.setdefault("runtime", {})
runtime["libraries"] = ["libmtmd.0.dylib", "libllama.0.dylib", "libggml.0.dylib", "libggml-base.0.dylib", "libomp.dylib"]
runtime["backend_plugins"] = "bin"
runtime["closure"] = {
    "schema": "wevis.runtime.closure/v1",
    "manifest": "lib/closure.json",
    "sha256": hashlib.sha256(open(manifest_path, "rb").read()).hexdigest(),
}
with open(native_path, "w") as handle:
    json.dump(native, handle, indent=2)
    handle.write("\n")

for entry in files:
    print("%-9s %s  %s" % (entry["role"], entry["sha256"][:16], entry["path"]))
print("closure      %s" % os.path.relpath(manifest_path, ref))
PY

say "packaged runtime closure in $REF/lib and $REF/bin"
