# backend-python

Python 3 backend for the chat agent.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Config

平台 Key 模式只读取后端环境变量，前端不会发送 API Key：

```bash
AGENT_DEFAULT_API_URL=https://ws-jnefwues8byo66qg.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
AGENT_DEFAULT_API_KEY=your-api-key
AGENT_DEFAULT_MODEL=qwen-plus
```

用户自定义 Key 模式会由前端把用户输入的 `apiUrl/apiKey` 传给后端，后端只转发调用，不落库、不打印。

## API

- `GET /health`
- `POST /api/chat`
- `POST /api/chat/stream`
- `GET /api/chat/stream/resume`

## Vercel Deploy

Vercel 使用 `api/index.py` 作为 Python Serverless Function 入口，并通过 `vercel.json` 把所有路径转发到这个入口。

部署时请确认：

- Framework Preset: `Other`
- Root Directory: 后端仓库根目录
- Install Command: `pip install -r requirements.txt`
- Build Command: 留空
- Output Directory: 留空
