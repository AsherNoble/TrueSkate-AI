"""Shorten Drive lookups inside the dedicated archive using verified folder IDs."""
import re

ROOT = "trueskate-drive-personal:TrueSkate-AI-Archive/synthetic-idm/recordings"


def validate(folders):
    if not isinstance(folders, dict):
        raise ValueError("expected a Drive folder map")
    for path, folder_id in folders.items():
        if (not isinstance(path, str)
                or (path != ROOT and (not path.startswith(ROOT+"/")
                    or not re.fullmatch(r"[a-zA-Z0-9_-]+", path[len(ROOT)+1:])))
                or not isinstance(folder_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", folder_id)):
            raise ValueError("invalid archive folder mapping")
    return dict(folders)


def anchored(args, folders):
    """Anchor operands only when every remote path shares one verified folder."""
    positions = {"cat": (1,), "lsjson": (1,), "copy": (1, 2), "copyto": (1, 2)}.get(args[0], ())
    if not positions or not folders:
        return [], args
    remotes = [i for i in positions if ":" in str(args[i]) and not str(args[i]).startswith("/")]
    if not remotes:
        return [], args
    paths = [p for p in folders if all(str(args[i]).startswith(p+"/") for i in remotes)]
    if not paths:
        return [], args
    prefix = max(paths, key=len)
    updated = list(args)
    for i in remotes:
        original = str(args[i])
        updated[i] = original.split(":", 1)[0]+":"+original[len(prefix)+1:]
    return ["--drive-root-folder-id", folders[prefix]], updated
