import os
import sys
import io
from agent_pipeline import EnterpriseSupervisor

# Reconfigure standard output to UTF-8 to prevent UnicodeEncodeError on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def main():
    # Placeholder API Key for GitHub Security (No real keys!)
    os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY"
    
    print("=====================================================")
    print(" ENTERPRISE MULTI-AGENT SYSTEM INITIALIZATION")
    print("=====================================================\n")
    
    supervisor = EnterpriseSupervisor(api_key=os.environ["GROQ_API_KEY"])
    
    print("--- SCENARIO 1: Multi-Agent Delegation ---")
    query1 = "What is the weather in Paris? Also, what is 250 * 14?"
    print(f"\nUser: {query1}")
    response1 = supervisor.route_task(query1)
    print(f"\n[Final Synthesized Response]:\n{response1}")
    
    print("\n--- SCENARIO 2: Memory & Context Pruning ---")
    query2 = "What city did I just ask about?"
    print(f"\nUser: {query2}")
    response2 = supervisor.route_task(query2)
    print(f"\n[Final Synthesized Response]:\n{response2}")
    
    print("\n--- SCENARIO 3: Tool Error Recovery ---")
    query3 = "Calculate 100 / abc"
    print(f"\nUser: {query3}")
    response3 = supervisor.route_task(query3)
    print(f"\n[Final Synthesized Response]:\n{response3}")

    print("\n=====================================================")
    print(" System Execution Completed.")
    print("=====================================================")

if __name__ == "__main__":
    main()