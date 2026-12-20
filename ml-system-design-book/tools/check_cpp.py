"""Compile and run the C++ laboratories of the chapters.

Every ```cpp fence of a chapter, except fences whose first line starts with
`// fragment`, is concatenated in order into one translation unit, compiled with
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread, and executed; the same source is
then built with ThreadSanitizer and executed with address-space randomisation
disabled (setarch -R), which some kernels require for TSan. Results go to
audit/cpp-checks.json.
Usage: python3 tools/check_cpp.py [chapter-number ...]
"""
import json, platform, re, subprocess, sys, tempfile, time
from pathlib import Path

SD = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^```cpp\n(.*?)^```', re.S | re.M)
FLAGS = ['-std=c++17', '-Wall', '-Wextra', '-Werror', '-pthread']


def number(path):
    return int(Path(path).name.split('-', 1)[0])


def run_chapter(path):
    blocks = FENCE.findall(path.read_text())
    code = [b for b in blocks if not b.lstrip().startswith('// fragment')]
    record = {'file': str(path.relative_to(SD)), 'cpp_fences': len(blocks), 'fragments': len(blocks) - len(code),
              'compiler': subprocess.run(['g++', '--version'], capture_output=True, text=True).stdout.splitlines()[0]}
    if not code:
        record['status'] = 'no code'
        return record
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/'lab.cpp'; src.write_text('\n'.join(code))
        start = time.time()
        for name, extra, prefix in (('optimised', ['-O2'], []),
                                    ('thread-sanitizer', ['-O1', '-g', '-fsanitize=thread'],
                                     ['setarch', platform.machine(), '-R'])):
            exe = Path(tmp)/name
            built = subprocess.run(['g++', *FLAGS, *extra, str(src), '-o', str(exe)], capture_output=True, text=True)
            if built.returncode:
                record.update(status='fail', stage=f'{name} compile', output=built.stderr[-4000:]); return record
            ran = subprocess.run([*prefix, str(exe)], capture_output=True, text=True, timeout=600)
            output = ran.stdout + ran.stderr
            if ran.returncode or 'WARNING: ThreadSanitizer' in output:
                record.update(status='fail', stage=f'{name} run', output=output[-4000:]); return record
            record[f'{name}_output'] = output[-4000:]
        record.update(status='pass', seconds=round(time.time() - start, 2))
    return record


def main():
    wanted = {int(a) for a in sys.argv[1:]}
    paths = sorted((p for p in (SD/'chapters').glob('*.md')
                    if FENCE.search(p.read_text()) and (not wanted or number(p) in wanted)), key=number)
    out = SD/'audit/cpp-checks.json'
    previous = {r['file']: r for r in json.loads(out.read_text())} if out.exists() else {}
    for path in paths:
        record = run_chapter(path)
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
