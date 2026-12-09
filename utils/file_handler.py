import hashlib
import os
from utils.error_handler import FileProcessingError, handle_errors, logger

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@handle_errors(reraise=True)
def compute_file_hash(uploaded_file) -> str:
    """Compute SHA-256 hex digest directly from the buffer without copying bytes."""
    file_buffer = uploaded_file.getbuffer()
    return hashlib.sha256(file_buffer).hexdigest()


@handle_errors(reraise=True)
def save_uploaded_file(uploaded_file, content_hash: str | None = None):
    """Save an uploaded file into a collision-safe temp subfolder under uploads/."""
    file_buffer = uploaded_file.getbuffer()
    if content_hash is None:
        content_hash = hashlib.sha256(file_buffer).hexdigest()

    safe_name = os.path.basename(uploaded_file.name) or "uploaded_file"
    target_dir = os.path.join(UPLOAD_DIR, content_hash[:12])
    os.makedirs(target_dir, exist_ok=True)

    file_path = os.path.join(target_dir, safe_name)
    try:
        with open(file_path, "wb") as f:
            f.write(file_buffer)
    except OSError as e:
        raise FileProcessingError(f"Failed to stage '{safe_name}' to disk: {e}") from e

    return file_path, content_hash


def cleanup_temp_files(file_paths):
    """Remove temporary staged files and their empty hash directories."""
    for file_path in file_paths:
        if not file_path:
            continue
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
            parent_dir = os.path.dirname(file_path)
            if (
                parent_dir
                and os.path.abspath(parent_dir) != os.path.abspath(UPLOAD_DIR)
                and os.path.isdir(parent_dir)
                and not os.listdir(parent_dir)
            ):
                os.rmdir(parent_dir)
        except OSError as e:
            logger.warning(f"Temp file cleanup failed for '{file_path}': {e}")
