import pytest
from agent_pipeline import calculate, get_weather, MemoryManager, MathInput

# Ex 6: Automated Testing & Validation

def test_math_tool_valid():
    """Test Tool Execution & JSON Schema Output"""
    result = calculate.invoke({"expression": "10 + 5"})
    assert "15" in result

def test_math_tool_error_recovery():
    """Test Error Recovery for invalid inputs"""
    result = calculate.invoke({"expression": "10 / abc"})
    assert "Error executing calculation" in result

def test_weather_tool():
    """Test standard tool logic"""
    result = get_weather.invoke({"city": "Paris"})
    assert "72°F" in result

def test_schema_validation():
    """Test Pydantic JSON Schema validation"""
    math_input = MathInput(expression="5 * 5")
    assert math_input.expression == "5 * 5"
    
    with pytest.raises(Exception):
        # Should fail if we pass an int instead of required string (schema validation)
        MathInput(wrong_field="5")

def test_memory_sliding_window():
    """Test Context Pruning and Memory Management"""
    memory = MemoryManager(window_size=1)
    memory.add_message("user", "Hello 1")
    memory.add_message("assistant", "Hi 1")
    memory.add_message("user", "Hello 2")
    memory.add_message("assistant", "Hi 2")
    
    context = memory.get_context()
    # Ensure pruning worked (first messages should be summarized/removed)
    assert "Summary of past conversation" in context
    assert "Hello 1" not in context 
    assert "Hello 2" in context