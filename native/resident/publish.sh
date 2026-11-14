#!/bin/zsh
# publish.sh SOURCE_RELEASE BUILD_DIR STORE_DIR IMAGINEER_COMMIT R2_PREFIX
#
# Writes one resident release: STORE_DIR/{bin/native-vision-mask-resident, bin/native_vision_mask.metallib,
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
cp $build/native-vision-mask-resident $root/bin/native-vision-mask-resident
cp $build/native_vision_mask.metallib $root/bin/native_vision_mask.metallib
chmod 755 $root/bin/native-vision-mask-resident
chmod 644 $root/bin/native_vision_mask.metallib
ln $src/weights/model.safetensors $root/weights/model.safetensors
for f in tokenizer.json mask_decoder.safetensors LICENSE; do ln $src/$f $root/$f; done
python3 -I - $src/generation.json $root/generation.json <<'PY'
import json, sys
src_gen, dst_gen = sys.argv[1:3]
doc = json.load(open(src_gen))
doc['model'] = 'fornace/native-vision-mask'
doc['origin'] = 'Fornace native-vision-mask card settings (greedy decoding, repetition_penalty 1.05 including coordinate tokens, 16384..524288 pixels, max_new_tokens 4096).'
with open(dst_gen, 'w') as f:
    json.dump(doc, f, indent=2); f.write('\n')
PY
chmod 644 $root/generation.json
python3 -I - $root $commit $imagineer $prefix <<'PY'
import json, os, subprocess, sys
root, commit, imagineer, prefix = sys.argv[1:5]
base = 'https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/' + prefix + '/'
paths = sorted(os.path.relpath(os.path.join(d, n), root) for d, _, ns in os.walk(root) for n in ns)
digests = dict(line.split('  ', 1)[::-1] for line in subprocess.check_output(
    ['nice', '-n', '15', 'b3sum', *[os.path.join(root, p) for p in paths]], text=True).splitlines())
files = [{'path': p, 'bytes': os.path.getsize(os.path.join(root, p)),
          'blake3': 'blake3:' + digests[os.path.join(root, p)],
          'executable': os.access(os.path.join(root, p), os.X_OK), 'url': base + p} for p in paths]
manifest = {
    'schema': 'wevisone-resident-release/v2',
    'model': 'native-vision-mask',
    'store': os.path.basename(root),
    'model_id': 'fornace/native-vision-mask',
    'preprocessing_id': 'wevis-rgb8-bicubic-blockmajor-v1',
    'roles': {'executable': 'bin/native-vision-mask-resident', 'weights': 'weights/model.safetensors',
              'tokenizer': 'tokenizer.json', 'generation': 'generation.json',
              'metallib': 'bin/native_vision_mask.metallib', 'decoder': 'mask_decoder.safetensors'},
    'start': 'bin/native-vision-mask-resident --release <store> [--socket PATH] [--idle-seconds=N]; default socket ~/Library/Application Support/WeVis/resident.sock',
    'protocol': 'wevisone-resident/v1 NDJSON over a same-user Unix socket',
    'source': {'r2_bucket': 'fornace-models', 'r2_prefix': prefix,
               'repository': 'github.com/Fornace/fornace-models', 'commit': commit, 'path': 'native/resident',
               'imagineer_kernels': {'repository': 'github.com/Fornace/imagineer', 'commit': imagineer}},
    'files': files,
}
with open(os.path.join(root, 'MANIFEST.json'), 'w') as f:
    json.dump(manifest, f, indent=2); f.write('\n')
print(json.dumps({e['path']: [e['bytes'], e['blake3'][:19]] for e in files}, indent=1))
PY
chmod 644 $root/MANIFEST.json
chmod 755 $root $root/bin $root/weights
echo "published $root"
