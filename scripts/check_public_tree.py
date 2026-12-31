"""Check staged/public Git content and commit identities without network access."""
from __future__ import annotations

import argparse
import re
import struct
import subprocess
import zlib
from pathlib import PurePosixPath

LOCAL_DOCUMENTS = {
    'docs/status.md',
    'docs/publication_review.md',
    'docs/release_checklist.md',
    'docs/release_report.md',
}

PATTERNS = {
    'workstation_path': rb'(?:/(?:Users|home|Volumes)/[^\s\"\x27`<>]+|[A-Za-z]:\\Users\\[^\s\"\x27`<>]+)',
    'hf_token': rb'\bhf_[A-Za-z0-9]{20,}\b',
    'github_token': rb'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b',
    'openai_style_token': rb'\bsk-[A-Za-z0-9_-]{20,}\b',
    'aws_key': rb'\b(?:AKIA|ASIA)[0-9A-Z]{16}\b',
    'private_key': rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',
    'url_credentials': rb'https?://[^/\s:@]+:[^/\s@]+@',
}
EMAIL = re.compile(rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')


def git(*args):
    return subprocess.check_output(['git', *args])


def scan_data(name, data):
    path = PurePosixPath(name.lower())
    if (
        path.name in {'agents.md', 'handoff.md'}
        or path.as_posix() in LOCAL_DOCUMENTS
        or any(part in {'.agents', '.codex'} for part in path.parts)
    ):
        return [f'{name}: local-only agent or publication document']
    if path.suffix == '.md' and re.search(
        r'[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]',
        data.decode('utf-8', errors='replace'),
    ):
        return [f'{name}: Korean documentation is local-only']
    blocks = [data]
    if name.lower().endswith('.png'):
        blocks = []
        offset = 8
        while offset + 12 <= len(data):
            size = struct.unpack('>I', data[offset:offset+4])[0]
            kind = data[offset+4:offset+8]
            body = data[offset+8:offset+8+size]
            if kind == b'eXIf':
                return [f'{name}: EXIF metadata requires review']
            if kind in (b'tEXt', b'iTXt'):
                blocks.append(body)
            if kind == b'zTXt':
                try:
                    _, compressed = body.split(b'\x00', 1)
                    blocks.append(zlib.decompress(compressed[1:]))
                except (ValueError, zlib.error):
                    return [f'{name}: unreadable compressed image metadata']
            offset += size + 12
    elif b'\x00' in data[:8192]:
        return [f'{name}: binary file requires explicit review']
    issues = []
    for body in blocks:
        for category, pattern in PATTERNS.items():
            if re.search(pattern, body):
                issues.append(f'{name}: {category}')
        for email in EMAIL.findall(body):
            if not email.endswith(b'@users.noreply.github.com'):
                issues.append(f'{name}: non-noreply email requires review')
    return sorted(set(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--all', action='store_true', help='Check every reachable commit and author/committer')
    args = parser.parse_args()
    issues = []
    if args.staged:
        for variable in ('GIT_AUTHOR_IDENT', 'GIT_COMMITTER_IDENT'):
            identity = git('var', variable).strip()
            if not re.search(rb'<[^<>\s]+@users\.noreply\.github\.com>', identity):
                issues.append('Git commit identity must use a GitHub noreply address')
        names = git('diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z').split(b'\x00')
        for encoded in filter(None, names):
            name = encoded.decode()
            issues.extend(scan_data(name, git('show', ':' + name)))
    else:
        for commit in git('rev-list', '--all').decode().splitlines():
            for email in git('show', '-s', '--format=%ae%n%ce', commit).splitlines():
                if not email.endswith(b'@users.noreply.github.com'):
                    issues.append('Reachable commit has a non-noreply identity')
            for name in git('ls-tree', '-r', '--name-only', commit).decode().splitlines():
                issues.extend(scan_data(name, git('show', commit + ':' + name)))
    if issues:
        for issue in sorted(set(issues)):
            print(issue)
        raise SystemExit(1)
    print('Public-content and Git-identity checks passed.')


if __name__ == '__main__':
    main()
