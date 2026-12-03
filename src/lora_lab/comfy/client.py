"""Minimal ComfyUI HTTP client (queue, history, view)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx


class ComfyError(RuntimeError):
    pass


class ComfyUnavailable(ComfyError):
    """The known remote state is unchanged; do not re-submit automatically."""


class ComfyRenderFailed(ComfyError):
    """History confirms the prompt finished unsuccessfully."""


class ComfyClient:
    def __init__(
        self, base_url: str, timeout: float = 60.0, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client_id = uuid.uuid4().hex
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ComfyClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- endpoints ---------------------------------------------------------
    def ping(self) -> dict[str, Any]:
        return self._get_json("/system_stats")

    def object_info(self) -> dict[str, Any]:
        return self._get_json("/object_info")

    def _get_json(self, path: str) -> dict[str, Any]:
        try:
            response = self._client.get(path)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ComfyUnavailable(f"ComfyUI {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ComfyUnavailable(f"ComfyUI {path}: expected a JSON object")
        return data

    def queue_prompt(self, prompt: dict[str, Any]) -> str:
        payload = {"prompt": prompt, "client_id": self.client_id}
        try:
            response = self._client.post("/prompt", json=payload)
            if 400 <= response.status_code < 500:
                raise ComfyError(_format_error(response))
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ComfyUnavailable(f"ComfyUI did not confirm submission: {exc}") from exc
        prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUnavailable("ComfyUI did not confirm submission with a prompt ID")
        return prompt_id

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        return self._get_json(f"/history/{prompt_id}").get(prompt_id)

    def knows_prompt(self, prompt_id: str) -> bool:
        queue = self._get_json("/queue")
        if not all(isinstance(queue.get(key), list) for key in ("queue_running", "queue_pending")):
            raise ComfyUnavailable("ComfyUI returned an unrecognized queue; saved prompt retained")
        queued = queue["queue_running"] + queue["queue_pending"]
        return any(isinstance(item, list) and len(item) > 1 and item[1] == prompt_id
                   for item in queued) or self.history(prompt_id) is not None

    def cancel_pending(self, prompt_id: str) -> None:
        """Remove only this ID from the waiting queue; never interrupt the GPU globally."""
        try:
            response = self._client.post("/queue", json={"delete": [prompt_id]})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ComfyUnavailable(f"ComfyUI could not cancel queued prompt {prompt_id}: {exc}") from exc

    def wait(
        self,
        prompt_id: str,
        *,
        poll: float = 1.5,
        timeout: float = 1800.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            if should_cancel is not None and should_cancel():
                return None
            try:
                entry = self.history(prompt_id)
            except ComfyUnavailable as exc:
                last_error = exc
            else:
                if entry:
                    status = entry.get("status") or {}
                    state = status.get("status_str")
                    if state == "error":
                        raise ComfyRenderFailed(f"prompt {prompt_id} failed: {_status_messages(status)}")
                    if state == "success" or entry.get("outputs"):
                        return entry
            time.sleep(min(poll, max(0, deadline - time.monotonic())))
        raise ComfyUnavailable(f"prompt {prompt_id} not confirmed after {timeout:.0f}s") from last_error

    def view(self, filename: str, subfolder: str = "", type_: str = "output") -> bytes:
        params = {"filename": filename, "subfolder": subfolder, "type": type_}
        try:
            response = self._client.get("/view", params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ComfyUnavailable(f"Could not fetch rendered image: {exc}") from exc
        return response.content


def _format_error(response: httpx.Response) -> str:
    try:
        data = response.json()
    except json.JSONDecodeError:
        return f"HTTP {response.status_code}: {response.text[:400]}"
    parts = [f"HTTP {response.status_code}"]
    if data.get("error"):
        err = data["error"]
        if isinstance(err, dict):
            parts.append(str(err.get("message") or err))
        else:
            parts.append(str(err))
    node_errors = data.get("node_errors") or {}
    for node_id, info in node_errors.items():
        errors = info.get("errors") if isinstance(info, dict) else None
        if errors:
            for item in errors:
                parts.append(f"node {node_id}: {item.get('message')} {item.get('details') or ''}".strip())
    return " | ".join(parts)


def _status_messages(status: dict[str, Any]) -> str:
    messages = []
    for item in status.get("messages") or []:
        if isinstance(item, list) and len(item) == 2 and item[0] == "execution_error":
            detail = item[1] or {}
            messages.append(
                f"node {detail.get('node_id')} {detail.get('node_type')}: "
                f"{detail.get('exception_message')}"
            )
    return "; ".join(messages) or "unknown error"
