"""The version check: it asks, for every change of the code, whether the change needs a new version.

A run's key holds the version of its defense and attack, and SHARED_CODE_VERSION for the code every run uses
(docs/guide/reuse.md). tests/version_fingerprints.json keeps a fingerprint of each method's code and of the shared
code, with the version it was taken at. When the code changes and its version does not, the check fails, names what
changed, and asks to raise the version or to record the change as one that keeps the stored models valid.

A method's code is the module of its class and the method modules it imports; the shared code is the rest of src/,
except the command-line options (their values enter the keys themselves) and logging. A fingerprint ignores
comments, docstrings and formatting. VanillaDefender counts as shared code: its trained model's key holds no
defense, only SHARED_CODE_VERSION.

Run it with `python tests/test_versions.py`, and record the current fingerprints with `--update`. It uses only the
standard library, so that the pre-commit hook (.githooks/pre-commit) and CI run it with any Python 3.9 or later.
"""
import argparse
import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
FINGERPRINTS_FILE = Path('tests') / 'version_fingerprints.json'
METHOD_FOLDERS = ('src/mia/attacks', 'src/mia/defenses')
FACTORIES = {'src/mia/attacks/__init__.py': 'get_attacker_class', 'src/mia/defenses/__init__.py': 'get_defender_class'}
# Code in the method folders that every method uses.
BASE_MODULES = ('src/mia/attacks/base_mia.py', 'src/mia/defenses/base.py')
# Classes whose trained models are keyed by the shared code's version, not their own.
SHARED_CLASSES = ('VanillaDefender',)
# Code that never changes what runs store.
IGNORED = ('src/utils/settings.py', 'src/utils/log.py')
SHARED_VERSION_FILE = 'src/utils/variables.py'
SHARED_VERSION_NAME = 'SHARED_CODE_VERSION'
SHARED = 'shared code'
UPDATE_COMMAND = 'python tests/test_versions.py --update'


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove every statement that is only a string: docstrings, and strings used as comments."""
    for node in ast.walk(tree):
        for field in ('body', 'orelse', 'finalbody'):
            statements = getattr(node, field, None)
            if isinstance(statements, list):
                setattr(node, field, [statement for statement in statements
                                      if not (isinstance(statement, ast.Expr)
                                              and isinstance(statement.value, ast.Constant)
                                              and isinstance(statement.value.value, str))])
    return tree


def dump(node) -> str:
    """Write a syntax tree as text, the same on every Python from 3.9: fields that newer versions added, and that
    are empty here, are left out, and so are the load/store contexts."""
    if isinstance(node, ast.AST):
        fields = []
        for name in node._fields:
            if name in ('ctx', 'kind', 'type_comment'):
                continue
            value = getattr(node, name, None)
            if value is None or value == []:
                continue
            fields.append(f'{name}={dump(value)}')
        return f'{type(node).__name__}({",".join(fields)})'
    if isinstance(node, list):
        return '[' + ','.join(dump(item) for item in node) + ']'
    return repr(node)


def file_fingerprint(path: Path) -> str:
    """Return the fingerprint of a Python file, which ignores comments, docstrings and formatting."""
    tree = strip_docstrings(ast.parse(path.read_text(encoding='utf-8')))
    return hashlib.sha256(dump(tree).encode()).hexdigest()[:16]


def module_file(root: Path, module: str) -> Optional[str]:
    """Return the file of a src module, relative to root, or None for a module outside src or not found."""
    if not module.startswith('src.') and module != 'src':
        return None
    base = Path(*module.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if (root / candidate).is_file():
            return candidate.as_posix()
    return None


def imported_files(root: Path, file: str) -> Set[str]:
    """Return the src files that a file imports, relative imports included."""
    tree = ast.parse((root / file).read_text(encoding='utf-8'))
    package = Path(file).parent.as_posix().replace('/', '.')
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')
                parts = parts[:len(parts) - node.level + 1]
                base = '.'.join(parts + ([base] if base else []))
            # "from package import module" imports the module.
            modules = [base] + [f'{base}.{alias.name}' for alias in node.names]
        else:
            continue
        for module in modules:
            path = module_file(root, module)
            if path is not None:
                found.add(path)
    return found


def is_method_file(file: str) -> bool:
    """Return whether a file belongs to one method's code: in a method folder, and not a base or package module."""
    return (file.startswith(tuple(folder + '/' for folder in METHOD_FOLDERS)) and file not in BASE_MODULES
            and not file.endswith('__init__.py'))


def method_files(root: Path, file: str) -> List[str]:
    """Return a method's files: its module and the method modules it imports, directly or not."""
    files, pending = {file}, [file]
    while pending:
        for imported in imported_files(root, pending.pop()):
            if is_method_file(imported) and imported not in files:
                files.add(imported)
                pending.append(imported)
    return sorted(files)


def factory_classes(root: Path) -> Dict[str, str]:
    """Return the classes that the factories return, with the file of each."""
    classes = {}
    for factory_file, function in FACTORIES.items():
        tree = ast.parse((root / factory_file).read_text(encoding='utf-8'))
        imports = {alias.asname or alias.name: node.module for node in tree.body if isinstance(node, ast.ImportFrom)
                   for alias in node.names}
        factory = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
        for node in ast.walk(factory):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name):
                classes[node.value.id] = module_file(root, imports[node.value.id])
    return classes


def class_version(root: Path, file: str, name: str) -> int:
    """Return the version of a class: its own version attribute, or the one it inherits."""
    tree = ast.parse((root / file).read_text(encoding='utf-8'))
    definition = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name), None)
    if definition is None:
        raise LookupError(f'class {name} is not defined in {file}')
    for statement in definition.body:
        targets = (statement.targets if isinstance(statement, ast.Assign)
                   else [statement.target] if isinstance(statement, ast.AnnAssign) else [])
        if any(isinstance(target, ast.Name) and target.id == 'version' for target in targets):
            return ast.literal_eval(statement.value)
    imports = {alias.asname or alias.name: node.module for node in tree.body if isinstance(node, ast.ImportFrom)
               for alias in node.names}
    for base in definition.bases:
        base_name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
        if any(isinstance(node, ast.ClassDef) and node.name == base_name for node in tree.body):
            return class_version(root, file, base_name)
        base_file = module_file(root, imports.get(base_name, ''))
        if base_file is not None:
            return class_version(root, base_file, base_name)
    raise LookupError(f'no version found for class {name} in {file} or its base classes')


def shared_version(root: Path) -> int:
    """Return SHARED_CODE_VERSION."""
    tree = ast.parse((root / SHARED_VERSION_FILE).read_text(encoding='utf-8'))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == SHARED_VERSION_NAME for target in node.targets)):
            return ast.literal_eval(node.value)
    raise LookupError(f'{SHARED_VERSION_NAME} is not defined in {SHARED_VERSION_FILE}')


def current_state(root: Path) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """Return, for the code under root, each method's and the shared code's version, fingerprint and files, and the
    fingerprint of each file."""
    entries = {}
    owned = set()
    for name, file in sorted(factory_classes(root).items()):
        if name in SHARED_CLASSES:
            continue
        files = method_files(root, file)
        owned.update(files)
        entries[name] = {'version': class_version(root, file, name), 'files': files}
    shared_files = sorted(path.relative_to(root).as_posix() for path in (root / 'src').rglob('*.py'))
    shared_files = [file for file in shared_files if file not in owned and file not in IGNORED]
    entries[SHARED] = {'version': shared_version(root), 'files': shared_files}
    files = {file: file_fingerprint(root / file) for entry in entries.values() for file in entry['files']}
    for entry in entries.values():
        joined = '\n'.join(f'{file} {files[file]}' for file in entry['files'])
        entry['fingerprint'] = hashlib.sha256(joined.encode()).hexdigest()[:16]
    return entries, files


def load(root: Path) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """Return the recorded versions and fingerprints, and the recorded fingerprint of each file."""
    path = root / FINGERPRINTS_FILE
    if not path.exists():
        return {}, {}
    recorded = json.loads(path.read_text(encoding='utf-8'))
    return recorded['versions'], recorded['files']


def save(root: Path) -> None:
    """Record the current versions and fingerprints, one line each, so that two branches that change the same
    method conflict on its line when they merge."""
    entries, files = current_state(root)
    version_lines = [f'  {json.dumps(name)}: '
                     f'{json.dumps({"version": entry["version"], "fingerprint": entry["fingerprint"]})}'
                     for name, entry in sorted(entries.items())]
    file_lines = [f'  {json.dumps(file)}: {json.dumps(fingerprint)}' for file, fingerprint in sorted(files.items())]
    text = ('{\n"versions": {\n' + ',\n'.join(version_lines) + '\n},\n"files": {\n' + ',\n'.join(file_lines)
            + '\n}\n}\n')
    (root / FINGERPRINTS_FILE).write_text(text, encoding='utf-8')


def where(name: str) -> str:
    """Return where the version of an entry is set."""
    if name == SHARED:
        return f'{SHARED_VERSION_NAME} in {SHARED_VERSION_FILE}'
    return f'the version attribute of {name}'


def check(root: Path) -> List[str]:
    """Return the problems of the code under root: what changed without its version being decided."""
    entries, files = current_state(root)
    recorded, recorded_files = load(root)
    unanswered, to_record = [], []
    for name, entry in entries.items():
        before = recorded.get(name)
        if before is None:
            to_record.append(f'{name}: new, version {entry["version"]}')
        elif before['fingerprint'] != entry['fingerprint'] and before['version'] == entry['version']:
            changed = [file for file in entry['files'] if recorded_files.get(file) != files[file]]
            what = ', '.join(changed) or 'its list of files (an import, or a file added or removed)'
            unanswered.append(f'{name} (version {entry["version"]}, {where(name)}): {what}')
        elif before['version'] != entry['version']:
            to_record.append(f'{name}: version {before["version"]} -> {entry["version"]}')
    to_record += [f'{name}: removed' for name in recorded if name not in entries]
    problems = []
    if unanswered:
        problems.append(
            'The code of these changed, and their versions did not:\n'
            + ''.join(f'  - {line}\n' for line in unanswered)
            + 'Does the change alter what runs store and later runs reuse: the trained models (the target, shadow '
              'models, surrogates) or the shadow datasets?\n'
              f'  - Yes: raise the version, then run `{UPDATE_COMMAND}`. If two branches raised the same version '
              'separately, raise it once more.\n'
              f'  - No (scores, decision rules, results, renaming, logging): run `{UPDATE_COMMAND}`.\n'
              f'Then commit {FINGERPRINTS_FILE.as_posix()} with the change. See "Adding or changing a method" in '
              'docs/guide/reuse.md.')
    if to_record:
        problems.append('Versions to record, with `' + UPDATE_COMMAND + '`:\n'
                        + ''.join(f'  - {line}\n' for line in to_record))
    return problems


class VersionCheckTests(unittest.TestCase):
    def test_every_change_of_the_code_has_its_version_decided(self):
        problems = check(REPO_ROOT)
        self.assertFalse(problems, '\n\n'.join(problems))


class FakeRepository:
    """A small copy of the repository's layout, with one defense, for the tests of the check itself."""

    def __init__(self, folder: str):
        """Write the files of the fake repository in folder, and record their fingerprints."""
        self.root = Path(folder)
        self.write('src/mia/defenses/__init__.py',
                   'from src.mia.defenses.training.dp import DpDefender\n'
                   'from src.mia.defenses.vanilla import VanillaDefender\n'
                   'def get_defender_class(mode):\n'
                   '    if mode == "dp":\n        return DpDefender\n    return VanillaDefender\n')
        self.write('src/mia/defenses/base.py', 'class BaseDefender:\n    version = 1\n')
        self.write('src/mia/defenses/vanilla.py',
                   'from src.mia.defenses.base import BaseDefender\nclass VanillaDefender(BaseDefender):\n    pass\n')
        self.write('src/mia/defenses/training/dp.py',
                   'from src.mia.defenses.base import BaseDefender\nfrom .noise import noise\n'
                   'class DpDefender(BaseDefender):\n    """DP."""\n    def train(self):\n        return noise(1.0)\n')
        self.write('src/mia/defenses/training/noise.py', 'def noise(scale):\n    return scale * 2\n')
        self.write('src/mia/attacks/__init__.py', 'def get_attacker_class(mode):\n    return None\n')
        self.write('src/trainer/loop.py', 'def train():\n    return 1\n')
        self.write('src/utils/variables.py', 'SHARED_CODE_VERSION = 1\n')
        self.write('src/utils/settings.py', 'OPTIONS = 1\n')
        (self.root / 'tests').mkdir(exist_ok=True)
        save(self.root)

    def write(self, file: str, text: str) -> None:
        """Write a file of the fake repository."""
        path = self.root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def edit(self, file: str, old: str, new: str) -> None:
        """Replace text in a file of the fake repository."""
        path = self.root / file
        path.write_text(path.read_text().replace(old, new))


class CheckTests(unittest.TestCase):
    def setUp(self):
        """Make a fake repository whose fingerprints are recorded."""
        self.folder = tempfile.TemporaryDirectory()
        self.repository = FakeRepository(self.folder.name)
        self.addCleanup(self.folder.cleanup)

    def problems(self) -> str:
        """Return the check's problems as one text."""
        return '\n'.join(check(self.repository.root))

    def test_comments_docstrings_and_formatting_change_nothing(self):
        self.repository.edit('src/mia/defenses/training/dp.py', '"""DP."""', '"""Differential privacy."""  # note')
        self.repository.edit('src/mia/defenses/training/noise.py', 'scale * 2', '(scale\n            * 2)')
        self.assertEqual(self.problems(), '')

    def test_a_change_of_a_method_or_of_a_module_it_imports_asks_for_its_version(self):
        for file, old, new in (('src/mia/defenses/training/dp.py', 'noise(1.0)', 'noise(2.0)'),
                               ('src/mia/defenses/training/noise.py', 'scale * 2', 'scale * 3')):
            with self.subTest(file=file):
                self.repository.edit(file, old, new)
                problems = self.problems()
                self.assertIn('DpDefender (version 1', problems)
                self.assertIn(file, problems)
                self.assertNotIn('shared code (version', problems)
                self.repository.edit(file, new, old)

    def test_a_change_of_shared_code_or_vanilla_asks_for_the_shared_version(self):
        for file, old, new in (('src/trainer/loop.py', 'return 1', 'return 2'),
                               ('src/mia/defenses/base.py', 'version = 1', 'version = 1\n    seed = 0'),
                               ('src/mia/defenses/vanilla.py', 'pass', 'seed = 0')):
            with self.subTest(file=file):
                self.repository.edit(file, old, new)
                self.assertIn(f'shared code (version 1, {SHARED_VERSION_NAME}', self.problems())
                self.repository.edit(file, new, old)

    def test_the_options_are_ignored(self):
        self.repository.edit('src/utils/settings.py', 'OPTIONS = 1', 'OPTIONS = 2')
        self.assertEqual(self.problems(), '')

    def test_a_raised_version_is_recorded_and_then_passes(self):
        self.repository.edit('src/mia/defenses/training/dp.py', 'noise(1.0)', 'noise(2.0)')
        self.repository.edit('src/mia/defenses/training/dp.py', '"""DP."""', '"""DP."""\n    version = 2')
        problems = self.problems()
        self.assertIn('DpDefender: version 1 -> 2', problems)
        self.assertNotIn('did not', problems)
        save(self.repository.root)
        self.assertEqual(self.problems(), '')

    def test_an_answered_change_passes(self):
        self.repository.edit('src/trainer/loop.py', 'return 1', 'return 2')
        save(self.repository.root)
        self.assertEqual(self.problems(), '')


def main() -> int:
    """Check the repository, or record its fingerprints with --update; return the exit code."""
    parser = argparse.ArgumentParser(description='Check that every change of the code has its version decided.')
    parser.add_argument('--update', action='store_true',
                        help='record the current versions and fingerprints, after deciding each version')
    if parser.parse_args().update:
        save(REPO_ROOT)
        print(f'Recorded the versions and fingerprints in {FINGERPRINTS_FILE.as_posix()}: commit it with the change.')
        return 0
    problems = check(REPO_ROOT)
    if problems:
        print('\n\n'.join(problems), file=sys.stderr)
        return 1
    print('Every change of the code has its version decided.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
