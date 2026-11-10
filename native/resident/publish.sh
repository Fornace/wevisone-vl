#!/bin/zsh
# publish.sh SOURCE_RELEASE BUILD_DIR STORE_DIR IMAGINEER_COMMIT R2_PREFIX
#
# Writes one resident release: STORE_DIR/{bin/wevisone-resident, bin/wevis_kernels.metallib,
# weights/model.safetensors, tokenizer.json, mask_decoder.safetensors, generation.json, LICENSE,
# MANIFEST.json}. Model files are hard links of SOURCE_RELEASE (no second copy); the binary and
# metallib are copied from BUILD_DIR, which must be built from this repository's committed HEAD.
# BLAKE3 is computed here, once, and recorded in MANIFEST.json, which is also the fornace-models
# sources.json and Imagineer's distribution manifest. Nothing downstream hashes at runtime.
set -euo pipefail
src=${1:?source release} build=${2:?build dir} root=${3:?store dir} imagineer=${4:?imagineer kernels commit} prefix=${5:?r2 prefix}
here=${0:A:h}
commit=$(git -C $here rev-parse HEAD)
[[ -z $(git -C $here status --porcelain -- .) ]] || { echo "native/resident has uncommitted changes" >&2; exit 1; }
[[ -e $root ]] && { echo "exists: $root" >&2; exit 1; }
command -v b3sum >/dev/null || { echo "b3sum is required" >&2; exit 2; }
umask 077
mkdir -p $root/bin $root/weights
cp $build/wevisone-resident $root/bin/wevisone-resident
cp $build/wevis_kernels.metallib $root/bin/wevis_kernels.metallib
chmod 700 $root/bin/wevisone-resident
ln $src/weights/model.safetensors $root/weights/model.safetensors
for f in tokenizer.json mask_decoder.safetensors generation.json LICENSE; do ln $src/$f $root/$f; done
python3 -I - $root $commit $imagineer $prefix <<'PY'
import json, os, subprocess, sys
root, commit, imagineer, prefix = sys.argv[1:5]
base = 'https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/' + prefix + '/'
paths = sorted(os.path.relpath(os.path.join(d, n), root) for d, _, ns in os.walk(root) for n in ns)
digests = dict(line.split('  ', 1)[::-1] for line in subprocess.check_output(
    ['b3sum', *[os.path.join(root, p) for p in paths]], text=True).splitlines())
files = [{'path': p, 'bytes': os.path.getsize(os.path.join(root, p)),
          'blake3': 'blake3:' + digests[os.path.join(root, p)],
          'executable': os.access(os.path.join(root, p), os.X_OK), 'url': base + p} for p in paths]
manifest = {
    'schema': 'wevisone-resident-release/v2',
    'model': 'wevisone-vl-2b-resident',
    'store': os.path.basename(root),
    'model_id': 'tencent/WeVisOne-VL-2B',
    'preprocessing_id': 'wevis-rgb8-bicubic-blockmajor-v1',
    'roles': {'executable': 'bin/wevisone-resident', 'weights': 'weights/model.safetensors',
              'tokenizer': 'tokenizer.json', 'generation': 'generation.json',
              'metallib': 'bin/wevis_kernels.metallib', 'decoder': 'mask_decoder.safetensors'},
    'start': 'bin/wevisone-resident --release <store> [--socket PATH] [--idle-seconds=N]; default socket ~/Library/Application Support/WeVis/resident.sock',
    'protocol': 'wevisone-resident/v1 NDJSON over a same-user Unix socket',
    'upstream': ('Tencent/WeVisOne-VL@40f735b8daed437ece982db9718e9c9856f52a79 '
                 '(model.safetensors sha256 5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e, '
                 'tokenizer.json sha256 3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e); '
                 f'Imagineer kernels@{imagineer}; wevisone-vl native/resident@{commit}'),
    'source': {'r2_bucket': 'fornace-models', 'r2_prefix': prefix,
               'repository': 'matchbox::github/Fornace/wevisone-vl', 'commit': commit, 'path': 'native/resident',
               'imagineer_kernels': {'repository': 'matchbox::github/Fornace/imagineer', 'commit': imagineer},
               'build': 'make -C native/resident all IMAGINEER=<imagineer checkout at the commit above>'},
    'files': files,
}
with open(os.path.join(root, 'MANIFEST.json'), 'w') as f:
    json.dump(manifest, f, indent=2); f.write('\n')
print(json.dumps({e['path']: [e['bytes'], e['blake3'][:19]] for e in files}, indent=1))
PY
chmod 600 $root/MANIFEST.json
chmod 700 $root $root/bin $root/weights
echo "published $root"
