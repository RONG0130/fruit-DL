"""Docker 交付入口，只註冊 v1 的 API 路由。"""

from api.main import app


# Docker 以獨立程序載入此入口，並沿用原有的認證和啟動流程。
app.router.routes[:] = [
    route for route in app.router.routes
    if not getattr(route, "path", "").startswith("/v2/")
]
