"""Pure safety rules shared by hooks and permission callbacks (no SDK imports, easy to test)."""

import re
from pathlib import Path

_DANGEROUS_BASH = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME)(\s|$)", "recursive delete of a root or home folder"),
    (r"\bgit\s+push\b.*(--force\b|\s-f\b)", "force push"),
    (r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b", "piping a download into a shell"),
    (r"\bchmod\s+-R\s+777\b", "world-writable permissions"),
    (r"\b(mkfs|dd\s+if=)", "disk-level write"),
    (r"\bsudo\b", "sudo"),
]
_SECRET_PATHS = re.compile(r"(^|/)(\.env(\.[\w.-]+)?|\.credentials\.json|id_(rsa|ed25519)|\.netrc|\.pgpass)$")


def dangerous_bash_reason(command: str) -> str | None:
    for pattern, reason in _DANGEROUS_BASH:
        if re.search(pattern, command):
            return reason
    if any(_SECRET_PATHS.search(token) for token in re.split(r"\s+", command)):
        return "touches a secrets file"
    return None


def is_secret_path(path: str) -> bool:
    return bool(_SECRET_PATHS.search(path))


def is_within(path: str | Path, root: Path) -> bool:
    """True if path is inside root once symlinks and '..' are resolved."""
    try:
        Path(path).expanduser().resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True
