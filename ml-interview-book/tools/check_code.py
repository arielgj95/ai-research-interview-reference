"""Run every chapter's Python laboratory and record the outcome, block by block.

For each chapter, the ```python fences are executed in order in one shared namespace
(later fences may use names defined by earlier ones, as the chapters assume), in a fresh
temporary directory, with the interpreter given by BOOK_PYTHON (default: the conda
environment `ss`, which has NumPy, SciPy, scikit-learn, PyTorch with CUDA, Triton, JAX,
and TensorFlow). Each block is written to its own file before it runs, because Triton
needs kernel source on disk. A fence whose first line is `# fragment` is an
illustrative snippet that is not meant to run on its own; it is recorded and skipped.
An exception in one block is recorded and the next block still runs.

Results go to audit/code-checks.json and audit/code-checks.md.
Usage: python3 tools/check_code.py [chapter-number ...]
"""
from pathlib import Path
import hashlib, json, os, re, subprocess, sys, tempfile, time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get('BOOK_PYTHON', str(Path.home() / 'miniconda3/envs/ss/bin/python'))
TIMEOUT = int(os.environ.get('BOOK_TIMEOUT', '3600'))
HARNESS = r'''
import contextlib, io, json, sys, time, traceback
blocks = json.load(open(sys.argv[1])); ns = {"__name__": "__main__"}; out = []
for i, path in enumerate(blocks):
    src = open(path).read()
    if src.lstrip().startswith("# fragment"):
        out.append({"block": i + 1, "status": "fragment"}); continue
    t = time.time(); block_stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(block_stdout):
            exec(compile(src, path, "exec"), ns)
        out.append({"block": i + 1, "status": "pass", "seconds": round(time.time() - t, 2), "stdout": block_stdout.getvalue()})
    except Exception as e:
        out.append({"block": i + 1, "status": "fail", "error": "".join(traceback.format_exception_only(type(e), e)).strip()[-800:], "stdout": block_stdout.getvalue()})
    print(block_stdout.getvalue(), end="")
    sys.stdout.flush()
print("@@RESULT@@" + json.dumps(out))
'''

def run_chapter(path):
    blocks = re.findall(r'^```python[^\n]*\n(.*?)^```', path.read_text(), re.M | re.S)
    record = {'file': str(path.relative_to(ROOT)), 'python_fences': len(blocks),
              'interpreter': PYTHON}
    if not blocks:
        record['execution'] = {'status': 'no code'}
        return record
    record['python_code_sha256'] = hashlib.sha256('\n\n'.join(blocks).encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='ml-book-lab-') as folder:
        files = []
        for i, b in enumerate(blocks):
            p = Path(folder) / f'block{i + 1:02d}.py'; p.write_text(b); files.append(str(p))
        (Path(folder) / 'blocks.json').write_text(json.dumps(files))
        (Path(folder) / 'harness.py').write_text(HARNESS)
        start = time.time()
        try:
            env = dict(os.environ, NUMBA_CACHE_DIR=str(Path(folder) / 'numba-cache'),
                       MPLCONFIGDIR=str(Path(folder) / 'mpl-config'))
            run = subprocess.run([PYTHON, 'harness.py', 'blocks.json'], cwd=folder,
                                 env=env, text=True, capture_output=True, timeout=TIMEOUT)
            res = json.loads(run.stdout.split('@@RESULT@@')[-1]) if '@@RESULT@@' in run.stdout else []
            stdout = run.stdout.split('@@RESULT@@')[0]
            fails = [r for r in res if r['status'] == 'fail']
            status = 'pass' if run.returncode == 0 and res and not fails else 'fail'
            record['execution'] = {'status': status, 'seconds': round(time.time() - start, 1), 'blocks': res,
                                   'fragments': sum(r['status'] == 'fragment' for r in res),
                                   'stdout_tail': stdout[-3000:], 'stderr_tail': run.stderr[-2000:]}
        except subprocess.TimeoutExpired:
            record['execution'] = {'status': 'timeout', 'seconds': TIMEOUT}
    return record

def main():
    wanted = {int(a) for a in sys.argv[1:]}
    paths = [p for p in sorted((ROOT / 'chapters').glob('*.md')) if not wanted or int(p.name[:2]) in wanted]
    out_json = ROOT / 'audit/code-checks.json'
    previous = {r['file']: r for r in json.loads(out_json.read_text())} if out_json.exists() and wanted else {}
    for path in paths:
        record = run_chapter(path)
        previous[record['file']] = record
        ex = record['execution']
        failed = [b['block'] for b in ex.get('blocks', []) if b['status'] == 'fail']
        print(f"{record['file']:55s} {ex['status']:8s} {ex.get('seconds', '')} {'failed blocks ' + str(failed) if failed else ''}", flush=True)
    # Relocated chapters keep their evidence in Git history and the destination
    # book; they must not inflate the current chapter execution inventory.
    records = sorted((r for r in previous.values() if (ROOT/r['file']).is_file()),
                     key=lambda r: r['file'])
    out_json.write_text(json.dumps(records, indent=1))
    lines = ['# Laboratory execution report', '',
             f'Latest selected-run interpreter: `{PYTHON}`. Unselected records retain their historical execution evidence; this line does not claim they were rerun with this interpreter. Each chapter\'s Python fences run in order in one namespace; fences marked `# fragment` are illustrative snippets and are not executed.', '',
             '| Chapter | Fences | Fragments | Status | Seconds |', '|---|---|---|---|---|']
    for r in records:
        ex = r['execution']
        fence_count = r.get('python_fences')
        if fence_count is None:
            chapter_text = (ROOT / r['file']).read_text()
            fence_count = sum(line.startswith('```python') for line in chapter_text.splitlines())
        lines.append(f"| {r['file'].split('/')[-1]} | {fence_count} | {ex.get('fragments', 0)} | {ex['status']} | {ex.get('seconds', '')} |")
    (ROOT / 'audit/code-checks.md').write_text('\n'.join(lines) + '\n')
    if any(r['execution']['status'] not in ('pass', 'no code') for r in records
           if not wanted or int(Path(r['file']).name[:2]) in wanted):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
