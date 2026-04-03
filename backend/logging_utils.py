"""
backend/logging_utils.py
========================
Structured JSON logging utilities for production monitoring.

Design
------
* JsonFormatter  — drop-in logging.Formatter that emits one JSON object per
  log record.  Compatible with Datadog, CloudWatch, Splunk, and any
  aggregator that expects JSONL on stdout or a file.

* configure_json_logging(log_dir)  — attaches JsonFormatter to the root logger
  and optionally adds a rotating file handler writing to log_dir/events.jsonl.

* emit_event(event, payload, logger)  — writes a structured event record at
  INFO level.  Callers attach arbitrary k/v pairs; the formatter serialises them.

Usage
-----
    from backend.logging_utils import configure_json_logging, emit_event

    configure_json_logging(log_dir=Path("logs"))   # once, at app/script start
    logger = logging.getLogger(__name__)

    emit_event("model_trained", {
        "key": "urine__ciprofloxacin",
        "val_auc": 0.9211,
        "val_brier": 0.0812,
        "n_train": 1975,
    }, logger)
"""

from __future__ import annotations

import datetime
import json
import logging
import socket
from pathlib import Path
from typing import Any, Dict, Optional

# Module-level path; set by configure_json_logging() --------------
_EVENT_LOG_PATH: Optional[Path] = None

# Fields that exist on every LogRecord but are noise in JSON output
_SKIP_FIELDS = frozenset({
    "args", "created", "exc_info", "exc_text", "filename", "funcName",
    "getMessage", "levelname", "levelno", "lineno", "message", "module",
    "msecs", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "thread", "threadName",
})

# Stable host identifier embedded in every event (useful for multi-instance)
_HOSTNAME = socket.gethostname()


# ---------------------------------------------------------------------------
# JsonFormatter
# ---------------------------------------------------------------------------

class JsonFormatter(logging.Formatter):
    """
    Emit each log record as a compact single-line JSON object.

    Standard fields emitted
    -----------------------
    ts       ISO-8601 UTC timestamp with millisecond precision
    level    'INFO' / 'WARNING' / 'ERROR' / 'DEBUG'
    logger   logger name (module path)
    message  formatted log message
    host     hostname of the process
    exc_info formatted exception traceback (only when an exception is active)

    Any extra keyword arguments passed to logger.info(..., extra={...}) are
    merged into the JSON object at the top level.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts":      datetime.datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
            "level":   record.levelname,
            "logger":  record.name,
            "message": record.getMessage(),
            "host":    _HOSTNAME,
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # Merge extra fields attached by the caller
        for k, v in record.__dict__.items():
            if k not in _SKIP_FIELDS and not k.startswith("_"):
                try:
                    json.dumps(v)          # cheap serializability check
                    payload[k] = v
                except (TypeError, ValueError):
                    payload[k] = str(v)
        return json.dumps(payload, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def configure_json_logging(log_dir: Optional[Path] = None) -> None:
    """
    Change #19: Attach JsonFormatter to every existing root handler and,
    optionally, add a RotatingFileHandler writing JSONL to log_dir/events.jsonl.

    Call once at the start of train_models.py or dashboard.py startup.
    Subsequent calls are safe (idempotent guard on the file handler).
    """
    global _EVENT_LOG_PATH

    root = logging.getLogger()
    for handler in root.handlers:
        handler.setFormatter(JsonFormatter())

    if log_dir is not None:
        from logging.handlers import RotatingFileHandler

        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        _EVENT_LOG_PATH = log_dir / "events.jsonl"

        # Avoid adding duplicate file handlers on repeated calls
        existing_paths = {
            getattr(h, "baseFilename", None)
            for h in root.handlers
        }
        if str(_EVENT_LOG_PATH.resolve()) not in existing_paths:
            fh = RotatingFileHandler(
                _EVENT_LOG_PATH,
                maxBytes=50 * 1024 * 1024,   # 50 MB per file
                backupCount=5,
                encoding="utf-8",
            )
            fh.setFormatter(JsonFormatter())
            root.addHandler(fh)


def normalise_hospital_id(hospital_id: Optional[str]) -> Optional[str]:
    """
    Normalise a hospital ID to an uppercase stripped string.

    Returns None if input is None or blank, so callers can use
    ``normalise_hospital_id(x) or "UNKNOWN"`` safely.

    >>> normalise_hospital_id("svh") == normalise_hospital_id("SVH") == "SVH"
    True
    """
    if not hospital_id:
        return None
    cleaned = hospital_id.strip().upper()
    return cleaned if cleaned else None


def emit_event(
    event: str,
    payload: Dict[str, Any],
    logger: logging.Logger,
    level: int = logging.INFO,
) -> None:
    """
    Write a structured event record.

    Parameters
    ----------
    event   : short dot-separated identifier, e.g. "amr.model.trained"
    payload : arbitrary key/value metadata for the event
    logger  : caller's logger (for correct logger.name in the JSON)
    level   : logging level (default INFO)

    The record is emitted as a normal log message so it participates in
    the standard logging hierarchy (respects level filters, handlers, etc.).
    """
    record = {"event": event, **payload}
    logger.log(level, json.dumps(record, default=str))
