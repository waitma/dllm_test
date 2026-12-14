"""Call the authorized Zenith API without putting credentials in commands/logs.

Activate pllm, then run:
python -B -m scripts.research.zenith_api GET /pt/api2/ai/capabilities --out /absolute/capabilities.json
ZENITH_API_TOKEN takes precedence; otherwise read the user's private token file.
POST accepts --body /absolute/request.json and --key-file /absolute/key.txt.
Writes responses with mode0600; redirects and automatic write retries are disabled.
"""
import argparse
import json
import os
from pathlib import Path
import stat

import requests

BASE_URL = 'https://zenith.bza.edu.cn'
TOKEN_FILE = Path('/project_c20250601/251105016/.config/zenith/api_token')


def load_token():
    token = os.environ.get('ZENITH_API_TOKEN', '').strip()
    if not token:
        info = TOKEN_FILE.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError('The Zenith credential must be a private regular file')
        token = TOKEN_FILE.read_text().strip()
    if not token or any(character.isspace() for character in token):
        raise ValueError('Missing or malformed Zenith credential')
    return token


def request(method, path, *, body=None, key=None):
    if method not in ('GET', 'POST') or not path.startswith('/pt/api2/') or '#' in path:
        raise ValueError('Unsupported API request')
    token = load_token()
    headers = {'Authorization': 'Bearer '+token}
    if key:
        headers['Idempotency-Key'] = key
    with requests.Session() as session:
        session.trust_env = False  # The project HTTPS proxy is not for this API.
        response = session.request(method, BASE_URL+path, headers=headers, json=body,
                                   timeout=(15, 90), allow_redirects=False)
    text = response.text.replace(token, '[REDACTED]')
    return response.status_code, text, response.headers.get('Content-Type', '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('GET', 'POST'))
    parser.add_argument('path')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--body', type=Path)
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    if not args.out.is_absolute():
        raise ValueError('Use an absolute response path')
    body = json.loads(args.body.read_text()) if args.body else None
    key = args.key_file.read_text().strip() if args.key_file else None
    status, text, content_type = request(args.method, args.path, body=body, key=key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out, os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
    print(json.dumps(dict(status_code=status, path=args.path, output=str(args.out),
                          content_type=content_type)))
    if not 200 <= status < 300:
        raise SystemExit('API request did not succeed; inspect the saved response before retrying')


if __name__ == '__main__':
    main()
