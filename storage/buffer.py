"""SQLite and JSONL storage for interaction trajectories and DPO datasets."""
from __future__ import annotations
import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional
from config.settings import get_settings

@dataclass
class InteractionRecord:
    interaction_id: str
    prompt: str
    generated_code: str
    syntax_valid: bool
    execution_success: bool
    stdout: str
    stderr: str
    tests_passed: int
    tests_total: int
    reward_score: float
    retrained: bool = False
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    reward_margin: float
    error_context: str = ""
    tests_passed: int = 0
    tests_total: int = 0

class BufferStore:
    def __init__(self, db_path: Optional[Path] = None, jsonl_path: Optional[Path] = None):
        settings = get_settings()
        self.db_path = db_path or settings.db_file
        self.jsonl_path = jsonl_path or settings.buffer_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _execute(self, query: str, params: tuple = ()):
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute(query, params)
                return cursor.fetchall()
        finally:
            conn.close()

    def _init_db(self):
        self._execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                interaction_id TEXT PRIMARY KEY,
                prompt TEXT NOT NULL,
                generated_code TEXT NOT NULL,
                syntax_valid INTEGER NOT NULL,
                execution_success INTEGER NOT NULL,
                stdout TEXT,
                stderr TEXT,
                tests_passed INTEGER NOT NULL,
                tests_total INTEGER NOT NULL,
                reward_score REAL NOT NULL,
                retrained INTEGER NOT NULL DEFAULT 0,
                timestamp REAL NOT NULL
            )
        """)

    def record_interaction(
        self,
        prompt: str,
        generated_code: str,
        syntax_valid: bool,
        execution_success: bool,
        stdout: str,
        stderr: str,
        tests_passed: int,
        tests_total: int,
        reward_score: float,
    ) -> InteractionRecord:
        record = InteractionRecord(
            interaction_id=str(uuid.uuid4()),
            prompt=prompt,
            generated_code=generated_code,
            syntax_valid=syntax_valid,
            execution_success=execution_success,
            stdout=stdout,
            stderr=stderr,
            tests_passed=tests_passed,
            tests_total=tests_total,
            reward_score=reward_score,
            retrained=False,
            timestamp=time.time(),
        )

        self._execute(
            """
            INSERT INTO interactions (
                interaction_id, prompt, generated_code, syntax_valid,
                execution_success, stdout, stderr, tests_passed,
                tests_total, reward_score, retrained, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.interaction_id,
                record.prompt,
                record.generated_code,
                1 if record.syntax_valid else 0,
                1 if record.execution_success else 0,
                record.stdout,
                record.stderr,
                record.tests_passed,
                record.tests_total,
                record.reward_score,
                0,
                record.timestamp,
            ),
        )

        # Append to JSONL
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")

        return record

    def get_unretrained_count(self) -> int:
        rows = self._execute("SELECT COUNT(*) FROM interactions WHERE retrained = 0")
        return rows[0][0] if rows else 0

    def get_unretrained_successful_count(self) -> int:
        """Returns the number of unretrained interactions that executed cleanly and passed all tests."""
        rows = self._execute(
            "SELECT COUNT(*) FROM interactions WHERE retrained = 0 AND execution_success = 1 AND syntax_valid = 1 AND reward_score >= 1.0"
        )
        return rows[0][0] if rows else 0

    def get_unretrained_interactions(self) -> List[InteractionRecord]:
        rows = self._execute("""
            SELECT interaction_id, prompt, generated_code, syntax_valid,
                   execution_success, stdout, stderr, tests_passed,
                   tests_total, reward_score, retrained, timestamp
            FROM interactions
            WHERE retrained = 0
            ORDER BY timestamp ASC
        """)
        records = []
        for row in rows:
            records.append(
                InteractionRecord(
                    interaction_id=row[0],
                    prompt=row[1],
                    generated_code=row[2],
                    syntax_valid=bool(row[3]),
                    execution_success=bool(row[4]),
                    stdout=row[5],
                    stderr=row[6],
                    tests_passed=row[7],
                    tests_total=row[8],
                    reward_score=row[9],
                    retrained=bool(row[10]),
                    timestamp=row[11],
                )
            )
        return records

    def get_latest_interaction_by_prompt(self, prompt: str) -> Optional[InteractionRecord]:
        """Retrieves the most recent recorded interaction for a given prompt (checkpoint cache)."""
        rows = self._execute("""
            SELECT interaction_id, prompt, generated_code, syntax_valid,
                   execution_success, stdout, stderr, tests_passed,
                   tests_total, reward_score, retrained, timestamp
            FROM interactions
            WHERE prompt = ?
            ORDER BY timestamp DESC
            LIMIT 1
        """, (prompt,))
        if not rows:
            return None
        row = rows[0]
        return InteractionRecord(
            interaction_id=row[0],
            prompt=row[1],
            generated_code=row[2],
            syntax_valid=bool(row[3]),
            execution_success=bool(row[4]),
            stdout=row[5],
            stderr=row[6],
            tests_passed=row[7],
            tests_total=row[8],
            reward_score=row[9],
            retrained=bool(row[10]),
            timestamp=row[11],
        )

    def mark_retrained(self, interaction_ids: List[str]):
        if not interaction_ids:
            return
        placeholders = ",".join("?" for _ in interaction_ids)
        self._execute(
            f"UPDATE interactions SET retrained = 1 WHERE interaction_id IN ({placeholders})",
            tuple(interaction_ids),
        )

    def export_dpo_dataset(self, output_file: Path) -> List[PreferencePair]:
        records = self.get_unretrained_interactions()
        pairs: List[PreferencePair] = []

        by_prompt: dict[str, List[InteractionRecord]] = {}
        for r in records:
            by_prompt.setdefault(r.prompt, []).append(r)

        for prompt, group in by_prompt.items():
            sorted_group = sorted(group, key=lambda x: x.reward_score, reverse=True)
            best = sorted_group[0]
            worst = sorted_group[-1]

            # Only export pairs when we have at least one verified positive solution (reward >= 1.0)
            if len(sorted_group) >= 2 and best.reward_score > worst.reward_score and best.reward_score >= 1.0:
                pairs.append(
                    PreferencePair(
                        prompt=prompt,
                        chosen=best.generated_code,
                        rejected=worst.generated_code,
                        reward_margin=best.reward_score - worst.reward_score,
                        error_context=worst.stderr or "",
                        tests_passed=worst.tests_passed,
                        tests_total=worst.tests_total,
                    )
                )
            elif best.reward_score >= 1.0:
                synth_rejected = "# Incomplete implementation\npass"
                pairs.append(
                    PreferencePair(
                        prompt=prompt,
                        chosen=best.generated_code,
                        rejected=synth_rejected,
                        reward_margin=best.reward_score,
                        error_context=best.stderr or "",
                        tests_passed=best.tests_passed,
                        tests_total=best.tests_total,
                    )
                )

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(asdict(pair)) + "\n")

        return pairs
