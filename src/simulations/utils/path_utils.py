from pathlib import Path


def find_content_root(current_file: str, root_name: str = "ba_cellcontrol") -> Path:
    """
    Finds the root directory of the project by traversing upwards from the current file.

    Args:
        current_file (str): The path of the current file (__file__).
        root_name (str): The name of the root directory.

    Returns:
        Path: The absolute path to the root directory.

    Raises:
        FileNotFoundError: If the root directory is not found.
    """
    current_path = Path(current_file).resolve()
    while current_path.name != root_name:
        if current_path.parent == current_path:
            raise FileNotFoundError(f"Root directory '{root_name}' not found.")
        current_path = current_path.parent
    return current_path