# 行程助手 · 智能旅行规划 Agent

基于 **LangGraph + MCP** 的旅行规划 Agent：缺关键信息时用 `interrupt` 反问挂起，用户补充后 `Command(resume=...)` 继续；调用 MCP 工具（高德地图 / variflight 航班 / 天气）生成行程，再经预算与天气校验，不通过则回到研究节点重来。

## 功能

- 多轮对话规划行程，缺「出发地 / 预算」时反问并挂起图（human-in-the-loop）
- MCP 工具接入：高德地图（地理 / POI）、variflight（航班）、XingYuWeather（天气）
- 预算校验、天气校验 → 条件回环（封顶 `MAX_RESEARCH` 轮）
- 会话持久化：`AsyncPostgresSaver`，`thread_id` = 会话 ID，跨进程重启可恢复
- 接口：`POST /plan`、`POST /resume`、`POST /reset`、`GET /history`；`/ui/` 自带静态前端

## 技术栈

Python 3.12 · LangGraph · MCP（sse / http）· FastAPI · PostgreSQL · DeepSeek · uv

## 图结构

```
collect_info → dynamic_research (ReAct / ToolNode) → budget_check → weather_check
      ↑                                                  |
      └───────── 预算超支 / 天气不达标：退回研究节点 ──────┘
```

## 快速开始

```bash
uv sync
cp .env.example .env        # 填 MOTA_KEY / POSTGRES_* / DEEPSEEK_API_KEY
uv run python -m app.main
```

打开 <http://127.0.0.1:8000/ui/>

## 目录结构

```
app/
  main.py          FastAPI 入口 + lifespan（建图 + PostgresSaver + 挂静态前端）
  config.py        pydantic-settings，读 .env
  db.py            PostgreSQL 连接
  llm/
    graph.py       StateGraph 编排、条件边、interrupt
    llm.py         MCP 工具加载（重试 + 降级）、LLM 绑定工具、路由接口
  static/          单页前端
migrations/        表结构
test/              冒烟测试
```

## 关键设计

- **MCP 工具加载失败不阻塞启动**：重试 2 次后退化成无工具模式并记录日志。之前直接在 `lifespan` 里 `await` 拉工具，一旦超时整个服务 `Application startup failed`，起不来。
- **`interrupt` 只用在无法替用户猜的参数**（出发地、预算）；`Command(resume=...)` 唤醒对应中断点。
- **条件回环有轮数上限**：超限后带着警告出方案，避免无限循环烧 token。

<!-- 界面截图：把截图放到 docs/screenshots/ 后，取消下面注释并改文件名
## 界面截图

![界面截图](docs/screenshots/home.png)
-->
