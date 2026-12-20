"""Compile and run the TypeScript laboratories of the chapters.

Every ```typescript fence of a chapter, except fences whose first line starts with
`// fragment`, is concatenated in order into one module, type-checked with
`tsc --strict --noUncheckedIndexedAccess` and executed with Node.js. The pinned
toolchain (TypeScript 5.9.3, @types/node 20.19.9) is installed with npm into
tmp/ts-toolchain on first use. Results go to audit/typescript-checks.json.
Usage: python3 tools/check_typescript.py [chapter-number ...]
"""
import json, re, subprocess, sys, time
from pathlib import Path

SD = Path(__file__).resolve().parents[1]
TOOLCHAIN = SD.parent/'tmp/ts-toolchain'
PACKAGES = ['typescript@5.9.3', '@types/node@20.19.9']
FENCE = re.compile(r'^```typescript\n(.*?)^```', re.S | re.M)


def number(path):
    return int(Path(path).name.split('-', 1)[0])


def toolchain():
    tsc = TOOLCHAIN/'node_modules/.bin/tsc'
    if not tsc.exists():
        TOOLCHAIN.mkdir(parents=True, exist_ok=True)
        (TOOLCHAIN/'package.json').write_text('{"private": true}\n')
        subprocess.run(['npm', 'install', '--no-audit', '--no-fund', *PACKAGES], cwd=TOOLCHAIN, check=True)
    return tsc


def run_chapter(path, tsc):
    blocks = FENCE.findall(path.read_text())
    code = [b for b in blocks if not b.lstrip().startswith('// fragment')]
    record = {'file': str(path.relative_to(SD)), 'typescript_fences': len(blocks), 'fragments': len(blocks) - len(code)}
    if not code:
        record['status'] = 'no code'
        return record
    work = TOOLCHAIN/f'ch{number(path)}'
    work.mkdir(exist_ok=True)
    (work/'lab.ts').write_text('\n'.join(code))
    start = time.time()
    compiled = subprocess.run([str(tsc), '--strict', '--noUncheckedIndexedAccess', '--target', 'es2022',
                               '--module', 'nodenext', '--moduleResolution', 'nodenext', '--types', 'node',
                               '--typeRoots', str(TOOLCHAIN/'node_modules/@types'), '--outDir', 'out', 'lab.ts'],
                              cwd=work, capture_output=True, text=True)
    record['compiler'] = subprocess.run([str(tsc), '--version'], capture_output=True, text=True).stdout.strip()
    record['node'] = subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip()
    if compiled.returncode:
        record.update(status='fail', stage='compile', output=compiled.stdout[-4000:])
        return record
    ran = subprocess.run(['node', 'out/lab.js'], cwd=work, capture_output=True, text=True, timeout=300)
    record.update(status='pass' if ran.returncode == 0 else 'fail', stage='run',
                  output=(ran.stdout + ran.stderr)[-4000:], seconds=round(time.time() - start, 2))
    return record


def main():
    wanted = {int(a) for a in sys.argv[1:]}
    paths = sorted((p for p in (SD/'chapters').glob('*.md')
                    if FENCE.search(p.read_text()) and (not wanted or number(p) in wanted)), key=number)
    tsc = toolchain()
    out = SD/'audit/typescript-checks.json'
    previous = {r['file']: r for r in json.loads(out.read_text())} if out.exists() else {}
    for path in paths:
        record = run_chapter(path, tsc)
        previous[record['file']] = record
        print(f"{record['file']:55s} {record['status']}")
        if record['status'] == 'fail':
            print(record['output'])
    records = sorted(previous.values(), key=lambda r: number(r['file']))
    out.write_text(json.dumps(records, indent=1) + '\n')
    if any(r['status'] == 'fail' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
