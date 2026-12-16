"""Small shared helpers for analytics worker job payloads and artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def artifact_dict(path: Path, content_type: str) -> Dict[str, Any]:
    st = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "size_bytes": int(st.st_size),
        "content_type": content_type,
    }


def empty_to_none(v: Any) -> Any:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
