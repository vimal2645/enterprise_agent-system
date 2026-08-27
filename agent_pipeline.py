import os
import json
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq

# ==========================================
# EXERCISE 1 & 5: Function Calling & Tools
# ==========================================

class MathInput(BaseModel):
    expression: str = Field(description="The mathematical expression to evaluate (e.g., '25 * 48')")

class WeatherInput(BaseModel):
    city: str = Field(description="The city to get the weather for")

@tool("CalculatorTool", args_schema=MathInput)
def calculate(expression: str) -> str:
    """Evaluates a mathematical expression."""
    try:
        # Ex 5: Robust Error Recovery
        allowed_chars = "0123456789+-*/(). "
        if not all(c in allowed_chars for c in expression):
            raise ValueError("Invalid characters in math expression.")
        result = eval(expression)
        return f"The result of {expression} is {result}"
    except Exception as e:
        return f"Error executing calculation: {str(e)}. Please try again."

@tool("WeatherTool", args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """Fetches the current weather for a given city."""
    try:
        # Mock weather API for demonstration
        weather_db = {"paris": "72°F and Sunny", "london": "60°F and Rainy", "tokyo": "80°F and Clear"}
        city_lower = city.lower()
        if city_lower in weather_db:
            return f"The weather in {city} is {weather_db[city_lower]}."
        return f"Weather data not available for {city}."
    except Exception as e:
        return f"Error fetching weather: {str(e)}"

# ==========================================
# EXERCISE 3: Memory Management
# ==========================================

class MemoryManager:
    def __init__(self, window_size=3):
        self.history: List[Dict[str, str]] = []
        self.window_size = window_size
        self.summary = ""

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self.prune_memory()

    def prune_memory(self):
        """Context Pruning & Sliding Window"""
        if len(self.history) > self.window_size * 2:
            old_messages = self.history[:-self.window_size * 2]
            self.summary = f"Summary of past conversation: User asked {len(old_messages)} previous questions."
            self.history = self.history[-self.window_size * 2:]

    def get_context(self) -> str:
        context = f"[{self.summary}]\n" if self.summary else ""
        for msg in self.history:
            context += f"{msg['role'].capitalize()}: {msg['content']}\n"
        return context

# ==========================================
# EXERCISE 2 & 4: ReAct Agent & Multi-Agent
# ==========================================

class EnterpriseSupervisor:
    """Supervisor-Worker Multi-Agent Orchestration"""
    
    def __init__(self, api_key: str):
        # FIXED: Switched to openai/gpt-oss-20b, which is active and supports tool calling
        self.llm = ChatGroq(temperature=0, groq_api_key=api_key, model_name="openai/gpt-oss-20b")
        self.memory = MemoryManager()
        
        # Define Worker Agents
        self.math_worker = create_react_agent(self.llm, [calculate])
        self.research_worker = create_react_agent(self.llm, [get_weather])

    def route_task(self, user_query: str) -> str:
        """Exercise 4: Supervisor task delegation"""
        self.memory.add_message("user", user_query)
        context = self.memory.get_context()
        
        print(f"\n[Supervisor] Analyzing task: '{user_query}'")
        
        # Try LLM-based Routing first
        workers = []
        try:
            routing_prompt = (
                f"You are a supervisor routing queries to worker agents.\n"
                f"Worker options:\n"
                f"- 'research': for questions about weather, cities, geography, general knowledge, or conversational history.\n"
                f"- 'math': for math problems, numbers, equations, calculations, or arithmetic.\n"
                f"Given the user query, determine which worker(s) are required to answer it. You can select one, both, or none.\n"
                f"Context: {context}\n"
                f"Query: {user_query}\n"
                f"Respond with a JSON list of active workers, for example: ['research'] or ['research', 'math'] or []. Return ONLY the raw JSON list, no other text or explanation."
            )
            routing_decision = self.llm.invoke(routing_prompt).content.strip()
            # Clean up potential markdown formatting (e.g. ```json ... ```)
            if routing_decision.startswith("```"):
                lines = routing_decision.splitlines()
                if len(lines) >= 2:
                    routing_decision = "".join(lines[1:-1]) if lines[-1].startswith("```") else "".join(lines[1:])
            routing_decision = routing_decision.strip()
            workers = json.loads(routing_decision)
        except Exception as e:
            print(f"[Supervisor] LLM routing failed: {e}. Falling back to keyword routing.")
            # Fallback to simple keyword routing
            workers = []
            if "weather" in user_query.lower() or "city" in user_query.lower() or "ask" in user_query.lower():
                workers.append("research")
            if any(char in user_query for char in "0123456789+-*/"):
                workers.append("math")

        final_response = ""
        
        if "research" in workers:
            print("[Supervisor] Delegating to Research Worker...")
            prompt = f"System: You are a Research Expert. Use tools to find the answer directly.\nContext: {context}\nQuery: {user_query}"
            result = self.research_worker.invoke({"messages": [HumanMessage(content=prompt)]})
            final_response += result["messages"][-1].content + "\n"
            
        if "math" in workers:
            print("[Supervisor] Delegating to Math Worker...")
            prompt = f"System: You are a Math Expert. Use tools to solve the equation directly.\nContext: {context}\nQuery: {user_query}"
            result = self.math_worker.invoke({"messages": [HumanMessage(content=prompt)]})
            final_response += result["messages"][-1].content
            
        if not final_response:
            final_response = "I cannot process this request with my current workers."
            
        self.memory.add_message("assistant", final_response.strip())
        return final_response.strip()