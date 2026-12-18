from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from app.llm.llm import (
    MAX_RESEARCH, TravelState, info_collect_node, dynamic_research_node,
    budget_check_node, weather_check_node,
)


def route_after_research(state: TravelState) -> str:
    """
    有未执行的工具调用，就必须先执行完再走。
    """
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "budget_check"


def route_after_budget(state: TravelState) -> str:
    if state.get("budget_ok") == "pass":
        return "weather_check"
    if state.get("research_rounds", 0) >= MAX_RESEARCH:
        return "weather_check"          # 放弃重试，带着警告往下走
    return "dynamic_research"


def route_after_weather(state):
    bad = state.get("bad_weather")
    if bad is None:                 # 无法判断 → 不阻断，但也不回研究
        return END
    if not bad:
        return END
    if state.get("research_rounds", 0) >= MAX_RESEARCH:
        return END
    return "dynamic_research"

def after_info(state):
    if state.get("plan"):          # 已终止
        return END
    return "dynamic_research"

def build_graph(tools):
    wf = StateGraph(TravelState)

    wf.add_node("collect_info", info_collect_node)
    wf.add_node("dynamic_research", dynamic_research_node)
    wf.add_node("tools", ToolNode(tools))
    wf.add_node("budget_check", budget_check_node)
    wf.add_node("weather_check", weather_check_node)

    wf.set_entry_point("collect_info")
    wf.add_conditional_edges("collect_info", after_info,
                             {"dynamic_research": "dynamic_research", END: END})

    wf.add_conditional_edges(
        "dynamic_research",
        route_after_research,
        {"tools": "tools", "budget_check": "budget_check"},
    )
    wf.add_edge("tools", "dynamic_research")

    wf.add_conditional_edges(
        "budget_check",
        route_after_budget,
        {"weather_check": "weather_check", "dynamic_research": "dynamic_research"},
    )

    wf.add_conditional_edges(
        "weather_check",
        route_after_weather,
        {"dynamic_research": "dynamic_research", END: END},
    )

    return wf        