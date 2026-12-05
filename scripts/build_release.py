"""Audit and export an allowlisted code-only ZIP, never experiment data."""

from __future__ import annotations

import argparse
import ast
import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {"README.md", "pyproject.toml", ".gitignore", ".env.example", "LICENSE", "NOTICE"}
DIRECTORIES = {"lotis": {".py"}, "tests": {".py"}, "scripts": {".py"},
               "docs": {".md"}, "configs": {".json", ".yaml", ".toml"}}


def release_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root)
        if relative.as_posix() in ROOT_FILES:
            files.append(path)
        elif relative.parts[0] in DIRECTORIES and path.suffix in DIRECTORIES[relative.parts[0]]:
            if "__pycache__" not in relative.parts:
                files.append(path)
    return files


def audit(root: Path, files: list[Path]) -> list[str]:
    findings = []
    checks = {
        "personal absolute path": re.compile(r"/" + r"(?:Users|home|root)/[A-Za-z0-9_.-]+"),
        "SSH connection": re.compile(r"ssh\s+-p\s+\d+\s+\S+@"),
        "private key": re.compile("BEGIN " + r"(?:RSA |OPENSSH |EC )?PRIVATE KEY"),
        "credential-like token": re.compile(r"\b(?:sk|ghp|github_pat)[-_][A-Za-z0-9_]{20,}\b"),
    }
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name, pattern in checks.items():
            if pattern.search(text):
                findings.append(f"{path.relative_to(root)}: {name}")
        if path.suffix == ".py":
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id.lower() in {"api_key", "password", "access_token"} and node.value.value:
                            findings.append(f"{path.relative_to(root)}:{node.lineno}: literal credential assignment")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "lotis_code_release_minimal.zip")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    files = release_files(ROOT)
    findings = audit(ROOT, files)
    if findings:
        raise SystemExit("\n".join(findings))
    print(f"Audit passed for {len(files)} allowlisted code/config/documentation files.")
    if not (ROOT / "LICENSE").exists():
        print("License selection is pending. This is a local preparation bundle, not yet a licensed public release.")
    if args.check_only:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("lotis_code_release_minimal") / path.relative_to(ROOT))
    print(args.output)


if __name__ == "__main__":
    main()
