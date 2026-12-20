"""Run the Python laboratories of the chapters and appendices with the ML book's harness.

Same rules as ml-interview-book/tools/check_code.py (one namespace per chapter, fences
starting with `# fragment` are recorded and skipped); results go to this book's
audit/code-checks.json and audit/code-checks.md. Chapter numbers have three digits
from 100, so they are parsed up to the first hyphen.
Usage: python3 tools/check_code.py [chapter-number ...]
"""
import importlib.util, json, sys
from pathlib import Path

SD = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mlcheck', SD.parent/'ml-interview-book/tools/check_code.py')
check = importlib.util.module_from_spec(spec); spec.loader.exec_module(check)
check.ROOT = SD

def number(path):
    return int(Path(path).name.split('-', 1)[0])

def main():
    wanted = {int(a) for a in sys.argv[1:]}
    files = list((SD/'chapters').glob('*.md')) + list((SD/'appendices').glob('*.md'))
    paths = sorted((p for p in files if not wanted or number(p) in wanted), key=number)
    out_json = SD/'audit/code-checks.json'
    previous = {r['file']: r for r in json.loads(out_json.read_text())} if out_json.exists() else {}
    for path in paths:
        record = check.run_chapter(path)
        previous[record['file']] = record
        ex = record['execution']
        failed = [b['block'] for b in ex.get('blocks', []) if b['status'] == 'fail']
        print(f"{record['file']:55s} {ex['status']:8s} {ex.get('seconds', '')} {'failed blocks ' + str(failed) if failed else ''}", flush=True)
        if failed:
            for b in ex['blocks']:
                if b['status'] == 'fail':
                    print(f"  block {b['block']}: {b['error']}")
    existing = {str(p.relative_to(SD)) for p in files}
    records = sorted((r for r in previous.values() if r['file'] in existing), key=lambda r: number(r['file']))
    out_json.write_text(json.dumps(records, indent=1))
    lines = ['# Laboratory execution report', '',
             f"Interpreter: `{check.PYTHON}`. Each chapter's Python fences run in order in one namespace; "
             "fences marked `# fragment` are illustrative snippets and are not executed.", '',
             '| Chapter | Fences | Fragments | Status | Seconds |', '|---|---|---|---|---|']
    for r in records:
        ex = r['execution']
        fence_count = r.get('python_fences')
        if fence_count is None:
            chapter_text = (SD / r['file']).read_text()
            fence_count = sum(line.startswith('```python') for line in chapter_text.splitlines())
        lines.append(f"| {r['file'].split('/')[-1]} | {fence_count} | {ex.get('fragments', 0)} | {ex['status']} | {ex.get('seconds', '')} |")
    (SD/'audit/code-checks.md').write_text('\n'.join(lines) + '\n')
    if any(r['execution']['status'] not in ('pass', 'no code') for r in records if number(r['file']) in (wanted or {number(r['file'])})):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
