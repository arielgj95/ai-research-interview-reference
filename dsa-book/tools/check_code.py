"""Run the DSA chapters' Python code with the ML book's harness.

Same rules as ml-interview-book/tools/check_code.py (one namespace per chapter, fences
starting with `# fragment` are recorded and skipped); results go to this book's
audit/code-checks.json and audit/code-checks.md. Chapter numbers have three digits.
Usage: python3 tools/check_code.py [chapter-number ...]
"""
import importlib.util
from pathlib import Path

DSA = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sdcheck', DSA.parent/'ml-system-design-book/tools/check_code.py')
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)
sd.SD = DSA
sd.check.ROOT = DSA

if __name__ == '__main__':
    sd.main()
