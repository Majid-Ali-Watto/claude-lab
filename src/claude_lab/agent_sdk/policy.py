"""Pure safety rules shared by hooks and permission callbacks (no SDK imports, easy to test).

The Bash patterns catch mistakes, not an attacker: a shell has endless ways to spell a command. The real
limits are the tools left out of allowed_tools and, for untrusted work, an OS sandbox.
"""

import re
from fnmatch import fnmatch
from pathlib import Path

_DANGEROUS_BASH = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME)/?\*?(\s|$)", "recursive delete of a root or home folder"),
    (r"\bgit\s+push\b.*(--force\b|\s-f\b)", "force push"),
    (r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b", "piping a download into a shell"),
    (r"\bchmod\s+-R\s+777\b", "world-writable permissions"),
    (r"\b(mkfs|dd\s+if=)", "disk-level write"),
    (r"\bsudo\b", "sudo"),
]
_SECRET_PATHS = re.compile(
    r"(^|/)(\.env(\.[\w.-]+)?|\.credentials\.json|id_(rsa|dsa|ecdsa|ed25519)|\.netrc|\.pgpass|\.git-credentials|\.npmrc|\.pypirc"
    r"|\.aws/credentials|\.kube/config|\.docker/config\.json|[^/]+\.(pem|key|p12|pfx))$"
)
# One example of each, for file filters. The folder-specific ones have names too common to match on.
_SECRET_NAMES = (
    *(".env", ".env.local", ".credentials.json", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".netrc", ".pgpass"),
    *(".git-credentials", ".npmrc", ".pypirc", "server.pem", "server.key", "server.p12", "server.pfx"),
)


def dangerous_bash_reason(command: str) -> str | None:
    for pattern, reason in _DANGEROUS_BASH:
        if re.search(pattern, command):
            return reason
    if any(_SECRET_PATHS.search(token) for token in re.split(r"[\s\"'`;|&<>()=]+", command)):
        return "touches a secrets file"
    return None


def is_secret_path(path: str) -> bool:
    """Also true for a symlink that points to a secrets file."""
    return any(_SECRET_PATHS.search(p) for p in (path, str(Path(path).expanduser().resolve())))


def glob_hits_secrets(glob: str) -> bool:
    """True if a Grep file filter would include a secrets file. A filter overrides .gitignore, so even "*" does."""
    if braces := re.search(r"\{([^{}]*)\}", glob):
        return any(glob_hits_secrets(glob[: braces.start()] + p + glob[braces.end() :]) for p in braces[1].split(","))
    name = glob.rsplit("/", 1)[-1]
    return any(fnmatch(secret, name) for secret in _SECRET_NAMES)


def is_within(path: str | Path, root: Path) -> bool:
    """True if path is inside root once symlinks and '..' are resolved."""
    try:
        Path(path).expanduser().resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True
