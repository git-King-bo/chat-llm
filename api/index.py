"""Vercel Python Runtime 入口文件。

Vercel 会把 `api/index.py` 识别成一个 Serverless Function。
这里不重复创建 FastAPI 应用，只复用业务入口 `app.main` 中的 `app`。
"""

from app.main import app
