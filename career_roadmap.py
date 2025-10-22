from typing import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import pandas as pd

# 1️⃣ 상태 구조 정의 (LangGraph 1.0 필수)
class StudentState(TypedDict):
    name: str
    interest: str
    strength: str
    personality: str
    analysis: str
    roadmap: str
    final_report: str

# 2️⃣ LLM 설정
llm = ChatOpenAI(model="gpt-4o-mini")

# 3️⃣ CSV 불러오기
def load_data():
    df = pd.read_csv("sample_students.csv")
    print("CSV 컬럼명:", df.columns.tolist())
    return df

# 4️⃣ 노드 정의
def analyze_profile(state: StudentState):
    name = state["name"]
    interest = state["interest"]
    strength = state["strength"]
    personality = state["personality"]

    analysis = f"{name} has a strong interest in {interest}, is {strength} in thinking, and shows a {personality} personality."
    return {**state, "analysis": analysis}

def generate_roadmap(state: StudentState):
    prompt = f"""
    Based on this profile:
    {state['analysis']}

    Create a 3-step career roadmap in Korean.
    Each step should have a title and a short explanation.
    """
    result = llm.invoke(prompt)
    return {**state, "roadmap": result.content}

def summarize_output(state: StudentState):
    report = f"""
🎯 Career Roadmap for {state['name']}

{state['roadmap']}
"""
    return {**state, "final_report": report}

# 5️⃣ LangGraph 구성 (state_schema 추가)
graph = StateGraph(StudentState)

graph.add_node("analyze", analyze_profile)
graph.add_node("roadmap", generate_roadmap)
graph.add_node("summary", summarize_output)

graph.add_edge("analyze", "roadmap")
graph.add_edge("roadmap", "summary")

graph.set_entry_point("analyze")
graph.set_finish_point("summary")

app = graph.compile()

# 6️⃣ 실행
if __name__ == "__main__":
    df = load_data()
    for _, row in df.iterrows():
        student_dict = row.to_dict()
        result = app.invoke(student_dict)
        print("\n" + "=" * 40)
        print(result["final_report"])
