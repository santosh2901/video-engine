"""Programmatic Google Colab Runtime Manager (Direct Worker URL + Colab REST API v1beta + MCP + CLI Hooks)."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Literal

import requests

COLAB_API_BASE = "https://colaboratory.googleapis.com/v1beta"
COLAB_MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"

ColabLifecycleState = Literal["Disconnected", "Provisioning L4", "Ready", "Rendering"]


class ColabRuntimeManager:
    """Manages Google Colab GPU runtime discovery, L4 provisioning, job dispatch, and idle teardown."""

    def __init__(
        self,
        worker_url: str | None = None,
        api_key: str | None = None,
        oauth_token: str | None = None,
        accelerator: str = "L4",
        auto_shutdown_idle: bool | None = None,
    ):
        self.worker_url = (worker_url if worker_url is not None else os.environ.get("COLAB_WORKER_URL", "")).strip().rstrip("/")
        self.api_key = (api_key if api_key is not None else os.environ.get("COLAB_API_KEY", "")).strip()
        self.oauth_token = (oauth_token if oauth_token is not None else os.environ.get("COLAB_OAUTH_TOKEN", "")).strip()
        self.accelerator = (accelerator or "L4").strip().upper()
        if auto_shutdown_idle is None:
            auto_shutdown_idle = os.environ.get("COLAB_AUTO_SHUTDOWN_IDLE", "1").strip() == "1"
        self.auto_shutdown_idle = bool(auto_shutdown_idle)
        self.state: ColabLifecycleState = "Ready" if self.worker_url else "Disconnected"
        self.runtime_id: str | None = None
        self.subscription_tier: str = "Free"
        self.last_activity_ts: float = time.time()
        self.last_error: str = ""

    def _api_headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        tok = self.oauth_token or self.api_key
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        return hdrs

    @staticmethod
    def check_cli_available() -> bool:
        return bool(shutil.which("google-colab-cli") or shutil.which("colab-cli"))

    def get_mcp_config(self) -> dict:
        return {
            "endpoint": COLAB_MCP_ENDPOINT,
            "api_base": COLAB_API_BASE,
            "auth_configured": bool(self.oauth_token or self.api_key),
            "accelerator": self.accelerator,
            "cli_available": self.check_cli_available(),
        }

    def get_subscription_tier(self) -> dict:
        if self.oauth_token:
            try:
                resp = requests.get(
                    f"{COLAB_API_BASE}/user/subscription",
                    headers=self._api_headers(),
                    timeout=5,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    tier = str(data.get("subscriptionTier") or data.get("tier") or "Pro")
                    self.subscription_tier = tier
                    return {"ok": True, "tier": tier, "source": "colab_api"}
            except Exception as exc:
                self.last_error = str(exc)
        return {"ok": bool(self.worker_url or self.oauth_token), "tier": self.subscription_tier, "source": "local_config"}

    def list_runtimes(self) -> list[dict]:
        if self.oauth_token:
            try:
                resp = requests.get(
                    f"{COLAB_API_BASE}/runtimes",
                    headers=self._api_headers(),
                    timeout=6,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return list(data.get("runtimes") or [])
            except Exception as exc:
                self.last_error = str(exc)
        if self.worker_url:
            return [{
                "runtimeId": self.runtime_id or "direct-tunnel",
                "accelerator": self.accelerator,
                "state": self.state,
                "workerUrl": self.worker_url,
            }]
        return []

    def provision_runtime(self, accelerator: str | None = None) -> dict:
        accel = (accelerator or self.accelerator or "L4").strip().upper()
        self.accelerator = accel
        self.state = f"Provisioning {accel}" if accel == "L4" else "Provisioning L4"  # type: ignore[assignment]
        self.last_activity_ts = time.time()

        # 1. Colab API v1beta runtime allocation when OAuth token is present
        if self.oauth_token:
            try:
                resp = requests.post(
                    f"{COLAB_API_BASE}/runtimes",
                    headers=self._api_headers(),
                    json={"acceleratorType": accel, "idleTimeoutSec": 900 if self.auto_shutdown_idle else 3600},
                    timeout=10,
                )
                if resp.status_code in (200, 201):
                    data = resp.json()
                    self.runtime_id = str(data.get("runtimeId") or data.get("name") or f"colab-{accel.lower()}")
                    if data.get("workerUrl"):
                        self.worker_url = str(data["workerUrl"]).rstrip("/")
                    self.state = "Ready"
                    self.last_error = ""
                    return {"ok": True, "state": self.state, "runtime_id": self.runtime_id, "accelerator": accel, "via": "colab_api"}
            except Exception as exc:
                self.last_error = str(exc)

        # 2. Optional `google-colab-cli` hook if installed
        cli_bin = shutil.which("google-colab-cli") or shutil.which("colab-cli")
        if cli_bin:
            try:
                r = subprocess.run([cli_bin, "runtimes", "create", "--gpu", accel], capture_output=True, text=True, timeout=15)
                if r.returncode == 0:
                    self.runtime_id = self.runtime_id or f"cli-{accel.lower()}"
                    self.state = "Ready"
                    return {"ok": True, "state": self.state, "runtime_id": self.runtime_id, "accelerator": accel, "via": "cli"}
            except Exception as exc:
                self.last_error = str(exc)

        # 3. Direct COLAB_WORKER_URL health probe fallback
        if self.worker_url:
            try:
                hr = requests.get(f"{self.worker_url}/health", headers=self._api_headers(), timeout=5)
                if hr.status_code == 200:
                    self.runtime_id = self.runtime_id or "direct-tunnel"
                    self.state = "Ready"
                    self.last_error = ""
                    return {"ok": True, "state": self.state, "runtime_id": self.runtime_id, "accelerator": accel, "via": "worker_url"}
                self.last_error = f"Worker /health HTTP {hr.status_code}"
            except Exception as exc:
                self.last_error = str(exc)

        self.state = "Disconnected"
        return {"ok": False, "state": self.state, "runtime_id": None, "accelerator": accel, "error": self.last_error or "No Colab credentials/URL configured"}

    def execute_job(self, payload: dict, endpoint: str = "/render_shot", timeout_sec: float = 45.0) -> dict:
        """Execute a shot/upscale/music job on active Colab worker and handle disconnect cleanly."""
        if not self.worker_url:
            self.state = "Disconnected"
            return {"ok": False, "state": self.state, "error": "COLAB_WORKER_URL not configured"}

        prev_state = self.state
        self.state = "Rendering"
        self.last_activity_ts = time.time()
        try:
            ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
            resp = requests.post(
                f"{self.worker_url}{ep}",
                headers=self._api_headers(),
                json=payload,
                timeout=timeout_sec,
            )
            self.last_activity_ts = time.time()
            if resp.status_code == 200:
                self.state = "Ready"
                return {
                    "ok": True,
                    "state": self.state,
                    "content": resp.content,
                    "content_type": resp.headers.get("Content-Type", ""),
                }
            self.state = "Ready" if resp.status_code < 500 else "Disconnected"
            self.last_error = f"HTTP {resp.status_code}"
            return {"ok": False, "state": self.state, "error": self.last_error}
        except Exception as exc:
            self.state = "Disconnected"
            self.last_error = str(exc)
            return {"ok": False, "state": self.state, "error": self.last_error, "prev_state": prev_state}

    def teardown_runtime(self, runtime_id: str | None = None) -> dict:
        """Tear down idle/finished Colab runtime cleanly to conserve compute units."""
        rid = runtime_id or self.runtime_id
        deleted_remote = False
        if self.oauth_token and rid:
            try:
                resp = requests.delete(
                    f"{COLAB_API_BASE}/runtimes/{rid}",
                    headers=self._api_headers(),
                    timeout=8,
                )
                deleted_remote = resp.status_code in (200, 202, 204)
            except Exception as exc:
                self.last_error = str(exc)
        self.runtime_id = None
        self.state = "Disconnected"
        return {"ok": True, "state": self.state, "runtime_id": rid, "deleted_remote": deleted_remote}

    def auto_shutdown_if_idle(self, idle_seconds: float = 300.0, now_ts: float | None = None) -> dict:
        now = time.time() if now_ts is None else float(now_ts)
        idle_for = max(0.0, now - self.last_activity_ts)
        if self.auto_shutdown_idle and self.state == "Ready" and idle_for >= float(idle_seconds):
            td = self.teardown_runtime()
            return {"triggered": True, "idle_for_sec": round(idle_for, 1), **td}
        return {"triggered": False, "idle_for_sec": round(idle_for, 1), "state": self.state}

    def get_status_snapshot(self) -> dict:
        return {
            "state": self.state,
            "runtime_id": self.runtime_id,
            "accelerator": self.accelerator,
            "worker_url": self.worker_url,
            "auto_shutdown_idle": self.auto_shutdown_idle,
            "subscription_tier": self.subscription_tier,
            "last_error": self.last_error,
            "mcp": self.get_mcp_config(),
        }
