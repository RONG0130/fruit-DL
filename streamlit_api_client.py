"""
Streamlit 呼叫植物病蟲害 FastAPI 的 Client。

此檔案只負責 HTTP 通訊，不處理 Streamlit 畫面。
"""

from typing import Any

import httpx


class APIClientError(Exception):
    """呼叫 FastAPI 失敗時使用的錯誤。"""

    def __init__(
        self,
        code: str,
        message: str,
    ):
        self.code = code
        self.message = message
        super().__init__(message)


class PlantDiagnosisAPIClient:
    """封裝三支植物病蟲害 API。"""

    def __init__(
        self,
        base_url: str,
        api_token: str,
        timeout_seconds: float = 10.0,
        *,
        api_version: int = 1,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_path = f"/v{api_version}"
        self.timeout = httpx.Timeout(
            timeout_seconds
        )
        self.headers = (
            {
                "Authorization": (
                    f"Bearer {api_token}"
                )
            }
            if api_token
            else {}
        )

    def _parse_response(
        self,
        response: httpx.Response,
    ) -> dict[str, Any]:
        """解析成功回應，或轉換 API 錯誤。"""

        if response.is_success:
            return response.json()

        try:
            error_data = response.json()
        except ValueError:
            error_data = {}

        raise APIClientError(
            code=error_data.get(
                "code",
                f"HTTP_{response.status_code}",
            ),
            message=error_data.get(
                "message",
                "FastAPI 回傳無法解析的錯誤",
            ),
        )

    def health_check(self) -> bool:
        """檢查所選 API 版本是否可用。"""

        try:
            response = httpx.get(
                f"{self.base_url}{self.api_path}/health",
                headers=self.headers,
                timeout=self.timeout,
            )

            data = self._parse_response(response)
            return data.get("status") == "ok"

        except (
            httpx.RequestError,
            APIClientError,
        ):
            return False

    def create_task(
        self,
        platform_task_id: str,
        images: list[dict],
        context: dict | None = None,
        plant: str = "annona",
        *,
        confidence_threshold: int | None = None,
    ) -> dict:
        """在所選 API 版本建立任務。"""

        payload = {
            "platform_task_id": platform_task_id,
            "images": images,
            "task": {
                "academy_type": "plant_diagnosis",
                # 舊呼叫預設釋迦；新介面送出使用者選定的植物。
                "plant": plant,
            },
            "context": context,
        }
        if confidence_threshold is not None:
            payload["confidence_threshold"] = confidence_threshold

        try:
            response = httpx.post(
                f"{self.base_url}{self.api_path}/tasks",
                json=payload,
                headers=self.headers,
                timeout=self.timeout,
            )

        except httpx.RequestError as error:
            raise APIClientError(
                code="API_CONNECTION_FAILED",
                message="無法連線到 FastAPI",
            ) from error

        return self._parse_response(response)

    def get_task(self, task_id: str) -> dict:
        """查詢所選 API 版本的任務。"""

        try:
            response = httpx.get(
                f"{self.base_url}{self.api_path}/tasks/{task_id}",
                headers=self.headers,
                timeout=self.timeout,
            )

        except httpx.RequestError as error:
            raise APIClientError(
                code="API_CONNECTION_FAILED",
                message="查詢任務時無法連線到 FastAPI",
            ) from error

        return self._parse_response(response)

    def get_reference_image(self, path: str) -> bytes:
        """只向設定的 API 主機取得 Bearer Token 保護的相似照片。"""
        if not path.startswith(f"{self.api_path}/tasks/"):
            raise APIClientError("INVALID_REFERENCE_URL", "參考照片網址格式不正確")
        try:
            response = httpx.get(
                f"{self.base_url}{path}", headers=self.headers, timeout=self.timeout,
            )
        except httpx.RequestError as error:
            raise APIClientError("REFERENCE_CONNECTION_FAILED", "參考照片連線失敗") from error
        if not response.is_success:
            self._parse_response(response)
        return response.content
