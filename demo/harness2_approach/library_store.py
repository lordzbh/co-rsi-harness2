"""Harnessing-level recursion store: persists adopted harnesses and evidence-backed EXPERIENCE.md."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LibraryEntry:
    entry_id: str
    task_id: str
    domain: str
    harness_dir: Path
    experience_path: Path
    edited_files: tuple[str, ...]
    summary: str


class ImprovementLibrary:
    """Persistent improvement harness (R_t) updated after each task.

    Mirrors Harness² §2.3:
    - Each task starts from the clean base execution harness H_0.
    - Adopted harnesses and evidence-supported lessons (EXPERIENCE.md) are indexed here.
    - Subsequent tasks selectively retrieve and adapt proven components rather than
      blindly inheriting the previous task's execution harness.
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.json"
        if not self.index_path.is_file():
            self.index_path.write_text("[]", encoding="utf-8")

    def list_entries(self) -> list[LibraryEntry]:
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        entries: list[LibraryEntry] = []
        for item in raw:
            entries.append(
                LibraryEntry(
                    entry_id=item["entry_id"],
                    task_id=item["task_id"],
                    domain=item["domain"],
                    harness_dir=self.root_dir / item["harness_rel"],
                    experience_path=self.root_dir / item["experience_rel"],
                    edited_files=tuple(item.get("edited_files", [])),
                    summary=item["summary"],
                )
            )
        return entries

    def retrieve_relevant(self, domain: str = "budget_reconciliation", limit: int = 3) -> list[LibraryEntry]:
        entries = self.list_entries()
        matched = [e for e in entries if e.domain == domain]
        return matched[-limit:]

    def record_entry(
        self,
        *,
        task_id: str,
        domain: str,
        adopted_harness_dir: Path,
        edited_files: list[str],
        evidence_lines: list[str],
        summary: str,
    ) -> LibraryEntry | None:
        """Persist an adopted harness + EXPERIENCE.md only when backed by contrast evidence."""
        if not evidence_lines or not edited_files:
            return None

        existing = json.loads(self.index_path.read_text(encoding="utf-8"))
        entry_id = f"entry-{len(existing) + 1:03d}-{task_id}"
        entry_dir = self.root_dir / entry_id
        harness_dst = entry_dir / "harness"
        if entry_dir.exists():
            shutil.rmtree(entry_dir)
        shutil.copytree(adopted_harness_dir, harness_dst)

        exp_lines = [
            f"# Improvement Experience: {entry_id}",
            "",
            f"- **Source Task**: `{task_id}`",
            f"- **Domain**: `{domain}`",
            f"- **Edited Components**: {', '.join(f'`{f}`' for f in edited_files)}",
            f"- **Summary**: {summary}",
            "",
            "## Observed Behavioral Contrast Evidence",
        ]
        for line in evidence_lines:
            exp_lines.append(f"- {line}")
        exp_lines.extend(
            [
                "",
                "## Reuse Guidance",
                "Selectively reuse these components when a reference run skips source files, "
                "fails to reconcile cross-document figures, or skips post-write verification.",
            ]
        )
        exp_path = entry_dir / "EXPERIENCE.md"
        exp_path.write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

        record: dict[str, Any] = {
            "entry_id": entry_id,
            "task_id": task_id,
            "domain": domain,
            "harness_rel": str(harness_dst.relative_to(self.root_dir)),
            "experience_rel": str(exp_path.relative_to(self.root_dir)),
            "edited_files": sorted(edited_files),
            "summary": summary,
        }
        existing.append(record)
        self.index_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        return LibraryEntry(
            entry_id=entry_id,
            task_id=task_id,
            domain=domain,
            harness_dir=harness_dst,
            experience_path=exp_path,
            edited_files=tuple(record["edited_files"]),
            summary=summary,
        )
