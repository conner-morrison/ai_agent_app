import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from tools import search_tool


load_dotenv()


class AgentState(TypedDict):
    question: str
    research_notes: str
    draft: str
    final_answer: str


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)


def planner(state: AgentState):

    prompt = f"""
    Break this research task into useful steps:

    {state['question']}
    """

    result = llm.invoke(prompt)

    return {"research_notes": result.content}


def researcher(state: AgentState):

    tool_results = search_tool(state["question"])

    prompt = f"""
    Use these search results to create research notes.

    {tool_results}
    """

    result = llm.invoke(prompt)

    return {"research_notes": result.content}


def writer(state: AgentState):

    prompt = f"""
    Write a report using these research notes.

    {state['research_notes']}
    """

    result = llm.invoke(prompt)

    return {"draft": result.content}


def editor(state: AgentState):

    prompt = f"""
    Improve the clarity and structure of this report.

    {state['draft']}
    """

    result = llm.invoke(prompt)

    return {"final_answer": result.content}


builder = StateGraph(AgentState)

builder.add_node("planner", planner)
builder.add_node("researcher", researcher)
builder.add_node("writer", writer)
builder.add_node("editor", editor)

builder.set_entry_point("planner")

builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", "editor")

builder.set_finish_point("editor")

graph = builder.compile()