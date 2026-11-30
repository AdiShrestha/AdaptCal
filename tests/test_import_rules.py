"""Import rules for code under `source/`.

Run entry points (`source/arm_*.py`, `source/featurize.py`) are executed from an isolated copy that contains only the
entry point and the modules reachable from it through *absolute* imports that resolve to files under `source/`
(a static scan, no import machinery). Code that works in a normal checkout can therefore fail in the isolated copy if it
relies on relative imports, on `from adaptcal import <module>` (which reaches only `adaptcal/__init__.py`), or on
dynamic imports. These tests compute that closure the same way and reject every pattern that would break it.
"""
import ast
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'source'
PACKAGE = 'adaptcal'
WORKER_ALLOWED_THIRD_PARTY = {'torch', 'numpy', 'pyarrow', 'safetensors', PACKAGE}
BANNED_CALLS = {'__import__', 'exec', 'eval'}


def staged_closure(entry: Path, source_dir: Path) -> list[Path]:
    """Files the isolated copy will contain: the entry point plus modules found by scanning absolute imports."""
    source_dir = source_dir.resolve()
    pending, seen = [entry.resolve()], []
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.append(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                names = []
            for name in names:
                parts = name.split('.')
                for candidate in (source_dir.joinpath(*parts).with_suffix('.py'), source_dir.joinpath(*parts) / '__init__.py'):
                    if candidate.is_file():
                        pending.append(candidate.resolve())
    return seen


def violations(entry: Path, source_dir: Path) -> list[str]:
    """Every reason the entry point would fail or misbehave in its isolated copy."""
    problems = []
    closure = staged_closure(entry, source_dir)
    staged = {p.relative_to(source_dir.resolve()).as_posix() for p in closure}
    stdlib = set(sys.stdlib_module_names)
    for path in closure:
        rel = path.relative_to(source_dir.resolve()).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
            if isinstance(node, ast.ImportFrom) and node.level:
                problems.append(f'{rel}:{node.lineno}: relative import (use a fully qualified absolute import)')
                continue
            if isinstance(node, ast.ImportFrom) and node.module == PACKAGE:
                problems.append(f'{rel}:{node.lineno}: "from {PACKAGE} import ..." does not stage submodules; '
                                f'use "from {PACKAGE}.<module> import ..."')
                continue
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                top = module.split('.')[0]
                if top == 'importlib':
                    problems.append(f'{rel}:{node.lineno}: dynamic imports are not staged')
                elif top == PACKAGE:
                    target = module.replace('.', '/') + '.py'
                    if target not in staged:
                        problems.append(f'{rel}:{node.lineno}: {module} would not be present in the isolated copy')
                elif top not in stdlib and top not in WORKER_ALLOWED_THIRD_PARTY:
                    problems.append(f'{rel}:{node.lineno}: third-party module {top!r} is not allowed in run code')
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                problems.append(f'{rel}:{node.lineno}: {node.func.id}() is not allowed in run code')
    return problems


def entry_points(source_dir: Path) -> list[Path]:
    return sorted(source_dir.glob('arm_*.py')) + ([source_dir / 'featurize.py'] if (source_dir / 'featurize.py').is_file() else [])


# ---------------------------------------------------------------------------------------------- the real tree

def test_package_has_no_init():
    assert not (SOURCE / PACKAGE / '__init__.py').exists(), f'source/{PACKAGE}/ must be a namespace package (no __init__.py)'


@pytest.mark.parametrize('entry', entry_points(SOURCE) or [None], ids=lambda p: p.name if p else 'no-entry-points-yet')
def test_entry_point_closure(entry):
    if entry is None:
        pytest.skip('no run entry points yet')
    assert violations(entry, SOURCE) == []


def test_every_package_module_obeys_the_rules():
    """Modules not reachable from an entry point today may be tomorrow; hold them to the same rules."""
    problems = []
    for module in sorted((SOURCE / PACKAGE).glob('*.py')) if (SOURCE / PACKAGE).is_dir() else []:
        problems += violations(module, SOURCE)
    assert problems == []


# ------------------------------------------------------------------------------------- the rules themselves

def _tree(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def test_absolute_imports_are_followed_transitively(tmp_path):
    src = _tree(tmp_path, {'arm_x.py': 'from adaptcal.train import main\n',
                           'adaptcal/train.py': 'import numpy\nfrom adaptcal.vit import ViT\n',
                           'adaptcal/vit.py': 'import torch\nclass ViT: pass\n'})
    staged = {p.name for p in staged_closure(src / 'arm_x.py', src)}
    assert staged == {'arm_x.py', 'train.py', 'vit.py'}
    assert violations(src / 'arm_x.py', src) == []


@pytest.mark.parametrize('code, fragment', [
    ('from adaptcal import vit\n', 'does not stage submodules'),
    ('from .vit import ViT\n', 'relative import'),
    ('import importlib\n', 'dynamic imports'),
    ('import transformers\n', "third-party module 'transformers'"),
    ('import adaptcal.missing\n', 'would not be present'),
    ('x = eval("1")\n', 'eval() is not allowed'),
])
def test_breaking_patterns_are_rejected(tmp_path, code, fragment):
    src = _tree(tmp_path, {'arm_x.py': 'from adaptcal.train import main\n',
                           'adaptcal/train.py': code, 'adaptcal/vit.py': 'class ViT: pass\n'})
    found = violations(src / 'arm_x.py', src)
    assert any(fragment in problem for problem in found), found
