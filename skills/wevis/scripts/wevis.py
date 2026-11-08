#!/usr/bin/env -S python3 -I
"""Send one request to the shared resident WeVis producer and print its reply.

wevis.py IMAGE [--task T] [--select TEXT] [--primitive P] [--box X1,Y1,X2,Y2]
         [--candidate X1,Y1,X2,Y2 ...] [--alpha-out PNG] [--socket PATH]

Starts the producer of ~/Models/wevisone-vl-2b-current when nothing listens on the socket.
"""
import argparse, base64, json, os, socket, subprocess, sys, time, uuid

DEFAULT_SOCKET = os.path.expanduser('~/Library/Application Support/WeVis/resident.sock')
RELEASE = os.path.expanduser('~/Models/wevisone-vl-2b-current')


def box(text):
    values = [float(v) for v in text.split(',')]
    if len(values) != 4:
        raise argparse.ArgumentTypeError('box is X1,Y1,X2,Y2 in source pixels')
    return values


def connect(path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(path)
        return s
    except (FileNotFoundError, ConnectionRefusedError):
        s.close()
        return None


def start(path):
    root = os.path.realpath(RELEASE)
    manifest = json.load(open(os.path.join(root, 'MANIFEST.json')))
    exe = os.path.join(root, manifest['roles']['executable'])
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    log = open(os.path.join(os.path.dirname(path), 'resident.log'), 'ab')
    subprocess.Popen([exe, '--release', root, '--socket', path], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=log, start_new_session=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('image')
    a.add_argument('--task')
    a.add_argument('--select')
    a.add_argument('--primitive')
    a.add_argument('--box', type=box)
    a.add_argument('--candidate', type=box, action='append')
    a.add_argument('--alpha-out')
    a.add_argument('--socket', default=DEFAULT_SOCKET)
    o = a.parse_args()
    request = {'image': base64.b64encode(open(o.image, 'rb').read()).decode()}
    for key in ('task', 'select', 'primitive', 'box'):
        if getattr(o, key) is not None:
            request[key] = getattr(o, key)
    if o.candidate:
        request['candidate_boxes'] = o.candidate
    s = connect(o.socket)
    if s is None:
        start(o.socket)
        deadline = time.monotonic() + 30
        while s is None and time.monotonic() < deadline:
            time.sleep(0.1)
            s = connect(o.socket)
        if s is None:
            sys.exit('WeVis producer did not start; see resident.log beside the socket')
    rid = str(uuid.uuid4())
    s.sendall(json.dumps({'schema': 'wevisone-resident/v1', 'id': rid, 'request': request}).encode() + b'\n')
    reply = b''
    while not reply.endswith(b'\n'):
        chunk = s.recv(1 << 20)
        if not chunk:
            sys.exit('connection closed before the reply')
        reply += chunk
    s.close()
    body = json.loads(reply)
    if body.get('id') != rid:
        sys.exit('reply id does not match the request')
    if o.alpha_out and body.get('ok'):
        result = body['result']['result']
        alpha = result.get('alpha_base64') or (result.get('mattes') or [{}])[0].get('alpha_base64')
        if alpha:
            open(o.alpha_out, 'wb').write(base64.b64decode(alpha))
            result.pop('alpha_base64', None)
            for m in result.get('mattes', []):
                m.pop('alpha_base64', None)
    print(json.dumps(body, indent=1))
    sys.exit(0 if body.get('ok') else 1)


if __name__ == '__main__':
    main()
