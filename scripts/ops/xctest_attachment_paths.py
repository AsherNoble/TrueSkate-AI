"""Known XCTest attachment layouts, matching Appium's recording retriever.

Newer developer images store recordings in tmp/Attachments. Never broaden the
container or reinterpret arbitrary file paths when handling the legacy layout.
"""
from pathlib import PurePosixPath
import uuid

DIRECTORIES = ('Attachments', 'tmp/Attachments')


def attachment_uuid(name):
    try:
        value = str(uuid.UUID(name)).upper()
    except (ValueError, AttributeError):
        return None
    return value if name.upper() == value else None


def candidate_paths(identifier, path):
    parts = PurePosixPath(path)
    if (identifier != 'com.apple.testmanagerd' or str(parts.parent) not in DIRECTORIES
            or path != str(parts) or not attachment_uuid(parts.name)):
        return (path,)
    return (path, *(f'{directory}/{parts.name}' for directory in DIRECTORIES
                    if directory != str(parts.parent)))


def recording_names(entries, directory):
    """Accept only UUID leaves, relative to this directory or the container root."""
    result = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError('unexpected recording directory entry')
        path = PurePosixPath(entry)
        if entry != str(path) or path.is_absolute() or str(path.parent) not in ('.', directory):
            continue
        name = attachment_uuid(path.name)
        if name:
            result.add(name)
    return result


def directory_missing(reply):
    """Recognize only structured POSIX ENOENT or Cocoa file-not-found errors."""
    error = reply.get('Error')
    if not isinstance(error, dict):
        return False
    return (error.get('Domain'), error.get('Code')) in {
        ('NSPOSIXErrorDomain', 2), ('NSCocoaErrorDomain', 260)}


def listed_recordings(reply, directory):
    if isinstance(reply, dict):
        if isinstance(reply.get("FileList"), list) and "Error" not in reply:
            return recording_names(reply["FileList"], directory)
        if directory_missing(reply):
            return set()
    raise ValueError(f"unverified attachment listing for {directory}: {reply!r}")
