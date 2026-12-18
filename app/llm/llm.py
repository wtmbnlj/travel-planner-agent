"""
LLM 客户端、MCP 工具、图节点、对外接口。
"""

import asyncio
import json
import logging
import random
from datetime import datetime
from typing import Annotated, Any, TypedDict

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage,BaseMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel
from langchain_core.messages import ToolMessage

from app.config import settings

logger = logging.getLogger("app.llm")

router = APIRouter(prefix="/travel", tags=["travel"])

llm_client = ChatOpenAI(
    model="deepseek-flash",
    base_url=settings.DEEPSEEK_API_BASE,
    api_key=settings.DEEPSEEK_API_KEY,
    temperature=0,
    timeout=60,
    max_retries=2,
)

mota_client = MultiServerMCPClient(
    {
        "12306-mcp": {
            "transport": "sse",
            "url": "https://mcp.api-inference.modelscope.net/4addc5dff72b48/sse",
            "headers": {
                "Authorization": f"Bearer {settings.MOTA_KEY}"
            }
        },
        "GaodeMapMCPServer": {
            "transport": "sse",
            "url": "https://mcp.api-inference.modelscope.net/761748c618894b/sse",
            "headers": {"Authorization": f"Bearer {settings.MOTA_KEY}"},
        },
        "variflight-mcp": {
            "transport": "http",
            "url": "https://mcp.api-inference.modelscope.net/551270ef5b2540/mcp",
            "headers": {"Authorization": f"Bearer {settings.MOTA_KEY}"},
        },
        "XingYuWeather": {
            "transport": "sse",
            "url": "https://mcp.api-inference.modelscope.net/d86ab135740944/sse",
            "headers": {
                "Authorization": f"Bearer {settings.MOTA_KEY}"
            }
        }
    }
)

_TOOLS: list = []
_BOUND_LLM = None

async def get_tools(retries: int = 2) -> list:
    """拉一次 MCP 工具并缓存。

    外部 MCP 服务是不稳定因素，拉不到不能把整个服务拖死——
    以前这里直接 await，一旦超时 lifespan 抛异常，uvicorn 直接
    "Application startup failed. Exiting."，服务完全起不来。
    现在改成重试 + 降级：拉不到就返回空列表，应用照常启动，
    只是工具类功能不可用（模型会凭自身知识回答，并说明没查到实时数据）。
    """
    global _TOOLS
    if _TOOLS:
        return _TOOLS

    last = None
    for i in range(retries + 1):
        try:
            _TOOLS = await mota_client.get_tools()
            logger.info("MCP 工具加载完成：%d 个", len(_TOOLS))
            return _TOOLS
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("MCP 工具加载失败（第 %d/%d 次）：%s",
                           i + 1, retries + 1, str(exc)[:120])
            if i < retries:
                await asyncio.sleep(2 * (i + 1))

    logger.error("MCP 工具全部加载失败，降级为无工具模式：%s", str(last)[:200])
    return []


async def llm_with_tools():
    """绑定工具的 LLM，只 bind 一次。没有工具时退化成普通模型。"""
    global _BOUND_LLM
    if _BOUND_LLM is None:
        tools = await get_tools()
        _BOUND_LLM = llm_client.bind_tools(tools) if tools else llm_client
    return _BOUND_LLM


class TravelState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    origin: str       # 出发城市
    destination: str    # 目的城市
    destination_source: str   # "user" 用户指定 / "recommended" 模型推荐
    destination_options: list  # 推荐时的全部候选，前端用来显示"备选"
    days: int           # 玩几天
    budget: float       # 预算
    transport_cost: float   # 交通成本，单位：元
    budget_ok: str          # 预算是否足够
    weather_ok: bool | None     # 天气是否正常
    bad_weather: bool | None     # 是否有异常天气
    research_rounds: int    # dynamic_research 跑了几次
    plan: str               # 最终成稿
    warnings: list          # 降级时留给用户的提示


# 必须问出来的字段。目的地不在里面——用户常常"还没想好去哪"，
# 那种情况由 recommend_destination() 按季节和预算替他挑一个。
REQUIRED = ("origin", "budget")

# 从用户原话里要抽的字段（比 REQUIRED 多 destination 和 days）
PARSE_FIELDS = ("origin", "destination", "budget", "days")

# dynamic_research 最多跑几次。倒数第二轮仍然是带工具的，最后一轮不绑工具，
# 强制模型输出文字结论，避免留下悬空的 tool_calls。
MAX_RESEARCH = 4



def _strip_fence(raw: str) -> str:
    s = (raw or "").strip()
    for pre in ("```json", "```"):
        if s.startswith(pre):
            s = s[len(pre):]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def _digest(messages: list, limit: int = 3500) -> str:
    """把消息序列压成纯文本摘要，只留角色标识和内容片段。

    为什么不直接转发原始消息：切片（[-6:]）一旦切在 tool_calls 和它的
    ToolMessage 中间，消息序列就非法，OpenAI 兼容接口会返回 400 压成纯文本就绕开了这套校验。
    """
    parts = []
    for m in messages or []:
        kind = type(m).__name__
        content = str(getattr(m, "content", "") or "")
        if kind == "ToolMessage":
            name = getattr(m, "name", "") or "工具"
            parts.append(f"[工具 {name} 返回] {content[:500]}")
        elif kind == "AIMessage":
            calls = getattr(m, "tool_calls", None) or []
            if calls:
                parts.append("[助手调用工具] " + "、".join(c.get("name", "?") for c in calls))
            elif content:
                parts.append(f"[助手] {content[:400]}")
        elif kind == "HumanMessage":
            parts.append(f"[用户] {content[:300]}")
    return "\n".join(parts)[-limit:]


async def _ask_json(prompt: str, context: list|None = None,
                    temperature: float|None = None) -> dict:
    """让模型回一段 JSON。失败一律返回 {}，绝不抛给图。

    temperature 传了就用这次单独的温度，不影响全局 temperature=0：
    其它节点要确定性，只有"挑目的地"这种需要多样性。
    """
    try:
        text = _digest(context or [])
        content = (text + "\n\n" + prompt) if text else prompt
        model = llm_client.bind(temperature=temperature) if temperature is not None else llm_client
        resp = await model.ainvoke([HumanMessage(content=content)])
        return json.loads(_strip_fence(str(resp.content)))#去除可能存在的markdown代码快块
    except Exception as exc:  # noqa: BLE001
        logger.warning("JSON 抽取失败：%s", exc)
        return {}
    
WEATHER_TOOL_KEYWORDS = ("weather", "weather", "天气", "forecast", "climate")

def _is_weather_tool(m) -> bool:
    if not isinstance(m, ToolMessage):
        return False
    name = (getattr(m, "name", "") or "").lower()
    if any(k in name for k in WEATHER_TOOL_KEYWORDS):
        return True
    # 兜底：工具名不含关键字，就看返回内容里有没有天气字段
    content = str(m.content or "").lower()
    return any(k in content for k in ("weather", "天气", "temperature", "precipitation", "forecast"))

def _tail_with_evidence(messages: list, k: int = 6) -> list:
    if not messages:
        return []
    n = len(messages)
    start = max(0, n - k)
    recent = messages[start:]

    if any(_is_weather_tool(m) for m in recent):
        return recent

    for i in range(start - 1, -1, -1):
        if _is_weather_tool(messages[i]):
            # 按原始顺序：补的那条 + 它之后的所有（含 recent）
            return messages[i:]
    return recent

async def _ask_yes_no(messages: list, question: str) -> bool:
    try:
        text = _digest(messages)
        content = (text + "\n\n问题：" + question) if text else question
        resp = await llm_client.ainvoke(
            [SystemMessage(content="只回答 yes 或 no，不要解释。"),
             HumanMessage(content=content)]
        )
        return str(resp.content).strip().lower().startswith("y")
    except Exception as exc:  # noqa: BLE001
        logger.warning("是非判断失败：%s", exc)
        return False

MAX_ASK = 1
HINT = {
    "origin": "出发城市",
    "destination": "目的城市",
    "budget": "预算（元，纯数字）",
}

SEASON_BY_MONTH = {
    12: "冬季", 1: "冬季", 2: "冬季",
    3: "春季", 4: "春季", 5: "春季",
    6: "夏季", 7: "夏季", 8: "夏季",
    9: "秋季", 10: "秋季", 11: "秋季",
}

# 挑目的地用的温度。其它地方都是 0（要确定性），只有这里要高一点。
RECOMMEND_TEMPERATURE = 0.9


async def recommend_destination(origin, budget, days) -> tuple[str, list[str]]:
    """按当前季节、预算、天数替用户挑一个目的地，返回 (选中, 全部候选)。

    随机性怎么来的：全局 temperature=0，同样的输入永远给同一个城市。
    所以这里做两件事——
      1) 单独用高温度调用，让模型每次给的候选不同；
      2) 让它一次给 5 个都合格的城市，代码里 random.choice 挑一个。
    只调温度不行（模型可能每轮都给同一个最热门的），只随机从池子里挑不行
    （池子本身不会变）。两个一起才是真的每次都不同，而且每个候选都符合预算。
    """
    if not origin or not budget:
        return "", []
    try:
        n = int(days or 3)
    except (TypeError, ValueError):
        n = 3
    season = SEASON_BY_MONTH.get(datetime.now().month, "当季")
    prompt = (
        f"用户在{origin}，总预算 {int(float(budget))} 元，计划玩 {n} 天，现在是{season}。\n"
        "给出 5 个符合以下条件的国内目的地：\n"
        "- 从出发地过去的交通费不超过预算的四成\n"
        f"- {n} 天玩得开\n"
        f"- {season}有看点，避开当季不适合去的城市\n"
        "- 5 个之间差异要大：不要全是同一类型、也不要都是最热门的那几个\n"
        '只输出 {"cities": ["城市1","城市2","城市3","城市4","城市5"]}，'
        "每个两到三个字，不要省份、不要理由。"
    )
    got = await _ask_json(prompt, temperature=RECOMMEND_TEMPERATURE)

    raw = got.get("cities")
    if not raw and got.get("city"):
        raw = [got["city"]]
    cities = []
    for c in raw or []:
        name = str(c).strip().strip("。，,.")
        if name and name not in cities and len(name) <= 12:
            cities.append(name)
    if not cities:
        return "", []

    picked = random.choice(cities)
    return picked, cities



async def info_collect_node(state: TravelState) -> dict:
    """
    缺信息就问，拿到回答后解析回 state。

    两个分支：
    1) 出发地/预算缺 → interrupt 问（这两个没法替用户猜）
    2) 目的地缺 → 不问，调 recommend_destination 按季节和预算推荐一个
    """
    collected: dict[str, Any] = {}
    local = dict(state) # 本地拷贝，避免修改原 state

    gap = [k for k in REQUIRED if not local.get(k)]
    if gap:
        answer = interrupt(
            "为了帮你规划行程，还需要：" + "、".join(HINT[k] for k in gap)
        )
        if not answer or not str(answer).strip():
            missing = "、".join(HINT[k] for k in gap)
            return {
                "warnings": [f"未收到补充信息，缺少：{missing}，已停止规划"],
                "plan": f"信息不足，无法规划。请补充：{missing}。",
                "budget_ok": "fail",
            }
        got = await _ask_json(
            "从用户这句话里抽取旅行信息，只输出 JSON，抽不到的字段不要出现。\n"
            f"要抽取的字段：{', '.join(gap)}\n"
            "origin 只要城市名；budget 只要数字。\n"
            f"用户说：{answer}"
        )
        for k in gap:
            v = got.get(k)
            if not v:
                continue
            if k == "budget":
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if v <= 0:          # 预算是 0 或负数视为无效
                    continue
            collected[k] = v
            local[k] = v
        still_gap = [k for k in REQUIRED if not local.get(k)]
        if still_gap:
            missing = "、".join(HINT[k] for k in still_gap)
            return {
                "warnings": [f"未收到补充信息，缺少：{missing}，已停止规划"],
                "plan": f"信息不足，无法规划。请补充：{missing}。",
                "budget_ok": "fail",
            }

    
    if not local.get("destination"):
        city, options = await recommend_destination(
            local.get("origin"), local.get("budget"), local.get("days")
        )
        if city:
            collected["destination"] = city
            collected["destination_source"] = "recommended"
            collected["destination_options"] = options
            local["destination"] = city
        else:
            return {
                **collected,
                "warnings": ["目的地没定，也没能推荐出来"],
                "plan": "你没定去哪，我也没推荐出来。直接告我一座城市，我马上排。",
                "budget_ok": "fail",
            }

    return collected


async def dynamic_research_node(state: TravelState) -> dict:
    """带工具调一次模型；计数器在这里自增，图里所有上限都依赖它。

    最后几轮不再绑定工具，逼模型直接给结论。否则模型可能一直发 tool_calls，
    而图一旦因为轮数上限跳走，就会留下"有 tool_calls 没有 ToolMessage"的
    非法消息序列，下一次调模型直接 400。
    """
    if not state.get("origin") or not state.get("destination") or not (state.get("budget") or 0) > 0:
        return {"messages": [AIMessage(content="信息不足，无法查询。")], "research_rounds": 0}

    rounds = int(state.get("research_rounds") or 0)
    msgs = list(state.get("messages") or [])  # 本地拷贝，避免修改原 state
    if not any(isinstance(m, SystemMessage) for m in msgs):
        recommended = state.get("destination_source") == "recommended"
        tip = ("\n目的地是系统按当季和预算推荐的，开头先用一句话说明为什么推荐它，"
               "不合适的话告诉用户可以换。") if recommended else ""
        msgs.insert(0, SystemMessage(content=(
            "你是行程规划助手。先用工具查真实数据（火车票、航班、地图、天气），"
            "再给方案。价格和时刻必须以工具返回为准，不要编。\n"
            "方案要给出航班和火车票让用户自行选择,如果查不到航班或者火车票，则返回没有直达航班或者火车票。\n"
            f"已知：出发地 {state.get('origin') or '未知'}，"
            f"目的地 {state.get('destination') or '未知'}，"
            f"玩 {state.get('days') or '若干'} 天，"
            f"总预算 {state.get('budget') or '未知'} 元。"
            + tip
        )))

    if rounds >= MAX_RESEARCH - 1:
        # 收口轮：解绑工具 + 明确要求给结论。
        # 只解绑不够——上下文里全是 tool_calls，模型会继续按工具协议输出，
        # DeepSeek 会把这些标记当普通文本吐给用户。
        msgs.append(HumanMessage(content=(
            "不要再调用任何工具。基于上面已经查到的真实数据，"
            "用中文直接给出最终行程方案：怎么走、多少钱、住哪、注意什么。"
        )))
        resp = await llm_client.ainvoke(msgs)
    else:
        bound = await llm_with_tools()
        resp = await bound.ainvoke(msgs)

    return {
        "messages": [resp],
        "research_rounds": rounds + 1,
    }


async def budget_check_node(state: TravelState) -> dict:
    budget = float(state.get("budget") or 0) 
    cost = float(state.get("transport_cost") or 0) 

    if cost <= 0:
        got = await _ask_json(
            "根据上面的查询结果，往返交通的最低总价是多少元？只输出 {\"cost\": 数字}",
            list(state.get("messages") or []),
        )
        try:
            cost = float(got.get("cost") or 0)
        except (TypeError, ValueError):
            cost = 0.0

    ok = "pass" if (budget > 0 and cost > 0 and cost <= budget) else "fail"
    return {"transport_cost": cost, "budget_ok": ok}


async def weather_check_node(state: TravelState) -> dict:
    if not state.get("destination"):
        return {"bad_weather": None, "weather_ok": None}
    bad = await _ask_yes_no(
        list(state.get("messages") or []),
        "目的地未来几天是否有暴雨、台风、暴雪等会导致交通中断的天气？",
    )
    logger.info("天气检查：bad_weather=%s", bad)
    return {"bad_weather": bad, "weather_ok": not bad}




class PlanReq(BaseModel):
    user_id: str
    text: str


class ResumeReq(BaseModel):
    user_id: str
    answer: str


class ResetReq(BaseModel):
    user_id: str


def _clean(text: str) -> str:
    """剥掉模型把工具调用当文本吐出来的标记。

    收口轮解绑工具后，上下文里仍有大量 tool_calls，DeepSeek 会继续按
    工具调用协议输出，形如 <|DSML| invoke name="...">...</|DSML| invoke>。
    这些标记必须清掉，否则用户看到的就是一堆尖括号。
    """
    import re

    s = re.sub(r"<\|DSML\|[^>]*>.*?</\|DSML\|[^>]*>", "", text or "", flags=re.S)
    s = re.sub(r"<\|DSML\|[^>]*>", "", s)
    s = re.sub(r"</\|DSML\|[^>]*>", "", s)
    return s.strip()


def _say(state: dict) -> str:
    #从state中取出最后一条消息，提取最终的回复文本
    msgs = state.get("messages") or []
    if not msgs:
        return ""
    content = getattr(msgs[-1], "content", "")
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    else:
        text = str(content)
    return _clean(text)


def _payload(state: dict) -> dict:
    #预算失败且无交通成本 → 直接终止
    if state.get("plan") and state.get("budget_ok") == "fail" and not state.get("transport_cost"):
        return {"status": "aborted", "answer": state["plan"], "warnings": state.get("warnings") or []}
    # 有中断 → 提示用户
    if "__interrupt__" in state:
        return {
            "status": "need_info",
            "question": state["__interrupt__"][0].value,
        }
    # 有答案 → 返回答案
    answer = _say(state)
    if not answer.strip():         # 最后一条没有文本（tool_calls / 空 content）
        #文本喂空的消息，返回已知信息拼接的答案a
        answer = _fallback_answer(state)

    return {
        "status": "done",
        "answer": answer,
        "origin": state.get("origin"),
        "destination": state.get("destination"),
        "destination_source": state.get("destination_source"),
        "destination_options": state.get("destination_options") or [],
        "days": state.get("days"),
        "budget": state.get("budget"),
        "transport_cost": state.get("transport_cost"),
        "budget_ok": state.get("budget_ok"),
        "bad_weather": state.get("bad_weather"),
        "rounds": state.get("research_rounds", 0),
        "warnings": state.get("warnings") or [],
    }

def _fallback_answer(state: dict) -> str:
    """最终文本为空时，用诊断字段拼一个可读兜底。"""
    parts = []
    origin = state.get("origin") or "未知"
    dest = state.get("destination") or "未知"
    parts.append(f"行程：{origin} → {dest}")

    budget = state.get("budget")
    cost = state.get("transport_cost")
    if budget and cost:
        parts.append(f"预算 {budget:.0f} 元，往返交通约 {cost:.0f} 元，"
                     f"{'在预算内' if state.get('budget_ok') == 'pass' else '超出预算'}。")
    elif budget:
        parts.append(f"预算 {budget:.0f} 元，交通费用未能确认。")

    if state.get("bad_weather"):
        parts.append("目的地近期有致灾天气，建议调整出行时间。")

    if state.get("warnings"):
        parts.append("提示：" + "；".join(map(str, state["warnings"])))

    if len(parts) == 1:
        return parts[0] + "。模型未给出详细方案，请补充信息或重试。"
    return "\n".join(parts)

async def _run(graph_app, payload: Any, thread_id: str) -> dict:
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        return await graph_app.ainvoke(payload, cfg)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"规划失败：{exc}") from exc



def _content_to_text(content) -> str:
    """把 content 统一成字符串。
    - str：原样
    - list（多模态）：拼所有 text / content 字段
    - 其他：str()
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                # OpenAI 多模态：{"type":"text","text":"..."}
                # 或 tool_use：{"type":"tool_use","name":...,"input":...}
                if "text" in p:
                    parts.append(str(p["text"]))
                elif "content" in p:
                    parts.append(str(p["content"]))
                else:
                    parts.append(json.dumps(p, ensure_ascii=False))
            else:
                parts.append(str(p))
        return "".join(parts)
    return str(content)


def _serialize_messages(msgs: list, max_content_len: int = 4000) -> list[dict]:
    """LangChain 消息对象列表 → 可 JSON 序列化的 dict 列表。

    max_content_len: 单条 content 截断长度，防止工具返回巨量数据撑爆响应。
    """
    out: list[dict] = []
    for m in msgs or []:
        if not isinstance(m, BaseMessage):
            # 兜底：不是消息对象，原样塞进去（可能是 dict）
            out.append({"type": "unknown", "content": str(m)})
            continue

        content = _content_to_text(getattr(m, "content", ""))
        truncated = False
        if max_content_len and len(content) > max_content_len:
            content = content[:max_content_len]
            truncated = True

        item: dict = {
            "type": getattr(m, "type", type(m).__name__),   # human/ai/tool/system
            "content": content,
        }
        if truncated:
            item["content_truncated"] = True

        # 消息 id（LangGraph 用，调试有用）
        if getattr(m, "id", None):
            item["id"] = m.id

        # AIMessage 的工具调用
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            item["tool_calls"] = [
                {
                    "id": tc.get("id"),
                    "name": tc.get("name"),
                    "args": tc.get("args"),
                }
                for tc in tool_calls
                if isinstance(tc, dict)
            ]

        # ToolMessage 的元信息
        if isinstance(m, ToolMessage):
            if getattr(m, "name", None):
                item["tool_name"] = m.name
            if getattr(m, "tool_call_id", None):
                item["tool_call_id"] = m.tool_call_id
            if getattr(m, "status", None):
                item["status"] = m.status

        # AIMessage 的额外元数据（token 用量、模型名等）
        usage = getattr(m, "usage_metadata", None)
        if usage:
            item["usage"] = usage
        resp_meta = getattr(m, "response_metadata", None)
        if resp_meta:
            # 只挑常用字段，避免塞入巨大原始响应
            item["response_metadata"] = {
                k: resp_meta.get(k)
                for k in ("model_name", "finish_reason")
                if k in resp_meta
            }

        out.append(item)
    return out

PARSE_PROMPT = (
'''
你是行程需求抽取器。从用户最新这句话里，抽出他对本次行程的明确要求。

【当前需求】
{prev} 为空时写：暂无，这是第一次对话
 否则逐行列出：出发地 泉州 / 目的地 北京 / 预算 3000 元 / 天数 3 天}

【规则】
只输出与上面不同、或者上面还没有的字段。
和上面完全一样的不要输出。
用户只是提问、比较、闲聊，而不是要你改行程的，不要输出。

【示例】

（首轮，当前需求：暂无）
用户：从泉州去北京玩三天，预算三千
→ {"origin":"泉州","destination":"北京","days":3,"budget":3000}

（首轮，当前需求：暂无）
用户：泉州出发，还没想好去哪，预算三千，玩三天
→ {"origin":"泉州","budget":3000,"days":3}

（当前需求：目的地 北京）
用户：改成上海
→ {"destination":"上海"}

（当前需求：目的地 北京）
用户：预算加到四千
→ {"budget":4000}

（当前需求：目的地 北京）
用户：上海比北京贵多少
→ {}

（当前需求：目的地 北京）
用户：北京的酒店贵不贵
→ {}

（当前需求：目的地 北京）
用户：不去北京了,改去上海
→ {"destination":"上海"}

（当前需求：出发地 泉州 目的地 北京 预算 3000）
用户：谢谢
→ {}

【输出】
只输出 JSON，不要解释。没有新要求就输出 {}
'''
)

def _render_prev(state: dict) -> str:
    """把上一版需求渲染成一行自然语言，喂给抽取器当对比基准。"""
    parts = []
    if state.get("origin"):
        parts.append(f"出发地 {state['origin']}")
    if state.get("destination"):
        parts.append(f"目的地 {state['destination']}")
    if state.get("budget"):
        parts.append(f"预算 {int(float(state['budget']))} 元")
    if state.get("days"):
        parts.append(f"天数 {state['days']} 天")
    return " / ".join(parts) if parts else "暂无，这是第一次对话"

async def extract_trip_info(text: str,prev: dict|None=None) -> dict:
    """
    抽取用户这句话里的行程需求。
    prev 是上一版需求，用来判断"这句是修改还是讨论"。
    """
    prompt= PARSE_PROMPT.replace("{prev}",_render_prev(prev or {}))
    got = await _ask_json(prompt + str(text))
    out = {}
    for k in PARSE_FIELDS:
        v = got.get(k)
        if v in (None, "", []):
            continue
        if k == "budget":
            try:
                num = float(str(v).strip())
            except (TypeError, ValueError):
                continue
            if num <= 0:
                continue
            out[k] = num
        elif k == "days":
            try:
                n = int(float(str(v).strip()))
            except (TypeError, ValueError):
                continue
            if 1 <= n <= 30:
                out[k] = n
        else:
            out[k] = str(v).strip()
    return out


@router.post("/plan")
async def plan(req: PlanReq, request: Request):
    graph_app = request.app.state.graph_app
    cfg = {"configurable": {"thread_id": req.user_id}}

    # 1) 读上一版需求，给抽取器做对比基准
    prev: dict = {}
    try:
        snap = await graph_app.aget_state(cfg)
        if snap and snap.values:
            prev = dict(snap.values)
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取上一版需求失败：%s", exc)

    # 2) 带着旧值抽取
    seed = await extract_trip_info(req.text, prev)

    # 3) 只保留真正变化的字段（和旧值一样的丢掉）
    changed = {k: v for k, v in seed.items() if v != prev.get(k)}

    # 4) 需求变了 → 上一轮的检索结果和结论全部作废
    #    不重置 research_rounds，dynamic_research 一进来就判定超过上限、走收口轮、
    #    不绑工具，整轮一次工具都不会调，只能拿旧城市的车票数据凑答案。
    reset: dict = {}
    if changed:
        reset = {
            "research_rounds": 0,
            "transport_cost": None,
            "budget_ok": None,
            "bad_weather": None,
            "plan": None,
        }
        if "destination" in changed:
            reset["destination_source"] = "user"
            reset["destination_options"] = None
        logger.info("需求变更 %s → 作废下游重新检索", changed)

    # 5) 走图
    state = await _run(
        graph_app,
        {**changed, **reset, "messages": [HumanMessage(content=req.text)]},
        req.user_id,
    )
    return _payload(state)


@router.post("/resume")
async def resume(req: ResumeReq, request: Request):
    """用户补充信息后调用。Command(resume=...) 会唤醒对应的 interrupt。"""
    state = await _run(
        request.app.state.graph_app,
        Command(resume=req.answer),
        req.user_id,
    )
    return _payload(state)

@router.post("/reset")
async def reset(req: ResetReq, request: Request):
    """清掉这个 thread 的所有检查点。

    为什么需要：thread_id 就是 user_id，检查点会一直留着。规划完一次行程后
    再发新的，图会接着用旧 state（目的地、预算、消息历史全是上一次的），
    表现出来就是"它还记得上一个行程，新的一直改不动"。
    """
    graph_app = request.app.state.graph_app
    saver = getattr(graph_app, "checkpointer", None)
    deleted = False
    if saver is not None and hasattr(saver, "adelete_thread"):
        try:
            await saver.adelete_thread(req.user_id)
            deleted = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("清理会话失败：%s", exc)
    logger.info("清理会话 thread=%s deleted=%s", req.user_id, deleted)
    return {"status": "ok", "deleted": deleted, "user_id": req.user_id}


@router.get("/history/{user_id}")
async def history(user_id: str, request: Request):
    graph_app = request.app.state.graph_app
    cfg = {"configurable": {"thread_id": user_id}}
    snapshot = await graph_app.aget_state(cfg)
    if snapshot is None or not snapshot.values:
        raise HTTPException(status_code=404, detail="无历史记录")
    values = snapshot.values
    return {
        "messages": _serialize_messages(values.get("messages") or []),
        "origin": values.get("origin"),
        "destination": values.get("destination"),
        "budget": values.get("budget"),
        "transport_cost": values.get("transport_cost"),
        "budget_ok": values.get("budget_ok"),
        "bad_weather": values.get("bad_weather"),
        "rounds": values.get("research_rounds", 0),
        "warnings": values.get("warnings") or [],
        "plan": values.get("plan"),
        "next": snapshot.next,          # 图下一步要跑哪些节点（调试用）
        "created_at": getattr(snapshot, "created_at", None),
    }