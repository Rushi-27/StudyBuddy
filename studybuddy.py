from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.tools import DuckDuckGoSearchRun
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.tools import tool
from typing import Optional, List


load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature = 0.4
)

search_tool = DuckDuckGoSearchRun()

student_state = {
    "student":None,
    "exam_time":None
}

class UnderstandingOutput(BaseModel):
    rewritten_request : str = Field(description="Clear restatement of student's request")
    subject : Optional[str] = Field(default=None,description="Subject name if mentioned")
    exam_time : Optional[str] = Field(default=None,description='Exam date or days left')
    needs_clarification : bool = Field(description="whether more info is needed")
    is_greeting: bool


class PlanOutput(BaseModel):
    steps: List[str] = Field(description="Simple step-by-step revision plan")


understanding_parser = PydanticOutputParser(pydantic_object = UnderstandingOutput)

prompt_understanding = ChatPromptTemplate.from_messages([
      ("system","""
You are an AI agent whose job is to understand what the student is asking.

Rules:
- If the subject is clearly mentioned, extract it
- If time like "in X days" or a date is mentioned, extract it as exam_time
- If BOTH subject and exam_time are present, set needs_clarification = false
- Only set needs_clarification = true if information is missing
- Rewrite the request clearly in one sentence
- If the user message is a single topic name AND subject already exists in memory,treat it as a follow-up topic.
- In this case, do NOT ask for subject or exam time again.
- Set needs_clarification = false.
- Rewrite the request as: "Revise <topic> in <subject>".
Existing memory:
Subject: {existing_subject}
Exam time: {existing_exam_time}
{format_instructions}
"""),("human", "{message}")
]).partial(format_instructions=understanding_parser.get_format_instructions())


understanding_chain = prompt_understanding | llm | understanding_parser

def update_state(understanding: UnderstandingOutput):
    if understanding.subject:
        student_state['subject'] = understanding.subject
    
    if understanding.exam_time:
        student_state['exam_time'] = understanding.exam_time


def search_with_duckduckgo(subject: str, request: str) -> str:
    query = f"{subject} {request} basics explanation for students"
    try:
        return search_tool.run(query)
    except Exception:
        return "No external information found."


plan_parser = PydanticOutputParser(pydantic_object=PlanOutput)

prompt_planner = ChatPromptTemplate.from_messages([
    ("system","""
You are a revision planner for a student.

Based on the understood request and stored state, create a step-by-step or use bullet points plan.
Decide what needs to be done first.
Use the reference information only to guide planning.
Do NOT copy explanations.
Focus on revision steps, not theory.
- ONLY help with exam revision and study planning
- Do NOT give mental health, lifestyle, or motivational advice
- Do NOT talk about sleep, exercise, stress management, or habits
- If the student feels stressed or under pressure, convert stress into study clarity
- Keep steps simple, practical, and study-focused
{format_instructions}exit
"""),("human","""
Student request:
{request}

Student memory:
Subject: {subject}
Exam_time: {exam_time}
Reference information (from search):
{search_info}
""")
]).partial(format_instructions=plan_parser.get_format_instructions())


planner_chain = prompt_planner | llm | plan_parser


prompt_output = ChatPromptTemplate.from_messages([
    ("system", """
You are StudyBuddy AI chatting with a student.
Respond in a calm, supportive tone.
Use simple language.
Prefer bullet points or numbered steps.
Rules:
- Acknowledge feelings in ONE short line only (if any)
- Focus only on study-related actions
- Avoid generic or blog-style advice
- Keep the response short and structured
- ALWAYS end with one clarifying or narrowing question
"""),("human","""
Revision plan:
{steps}

Clarification needed: {clarify}
""")
])


def studybuddy_chatbot(user_message: str):
    # Layer 1: Understand
    understanding = understanding_chain.invoke({
        "message":user_message,
        "existing_subject": student_state.get("subject"),
        "existing_exam_time": student_state.get("exam_time")
    })

    if understanding.is_greeting:
        return (
            "Hi, I'm StudyBuddy AI.\n\n"
            "I help students revise for exams.\n"
            "Tell me about subject you're studying or what you want help with."
        )

    #Layer 2: Update memory
    update_state(understanding)

    #If clarification needed, skip planning
    if understanding.needs_clarification:
        return "I can help. Could you tell me the subject and when your exam is?"
    
    search_info = search_with_duckduckgo(
        student_state.get("subject"),
        understanding.rewritten_request
    )

    #Layer 3: Plan
    plan = planner_chain.invoke({
        "request": understanding.rewritten_request,
        "subject": student_state.get("subject"),
        "exam_time": student_state.get("exam_time"),
        "search_info": search_info
    })

    #Layer 4: Respond
    final_response = (prompt_output | llm).invoke({
        "steps": plan.steps,
        "clarify": understanding.needs_clarification
    }).content

    return final_response

print("StudyBuddy AI (type 'exit' to stop)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    reply = studybuddy_chatbot(user_input)
    print("\n Studybuddy:",reply, "\n")
