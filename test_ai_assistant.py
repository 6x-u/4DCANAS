import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_assistant import MEROAIAssistant, ChatBot, create_assistant

def test_assistant_creation():
    assistant = create_assistant(use_g4f=False)
    assert assistant is not None
    print("✓ Assistant creation test passed")

def test_library_info():
    assistant = create_assistant(use_g4f=False)
    info = assistant.get_library_info()
    assert 'name' in info
    assert info['name'] == '4DCANAS'
    print("✓ Library info test passed")

def test_chat():
    assistant = create_assistant(use_g4f=False)
    response = assistant.chat("What is a tesseract?")
    assert isinstance(response, str)
    assert len(response) > 0
    print("✓ Chat test passed")

def test_code_generation():
    assistant = create_assistant(use_g4f=False)
    code = assistant.generate_code("create a rotating tesseract")
    assert isinstance(code, str)
    print("✓ Code generation test passed")

def test_concept_explanation():
    assistant = create_assistant(use_g4f=False)
    explanation = assistant.explain_concept("4d")
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    print("✓ Concept explanation test passed")

def run_all_tests():
    print("Running AI Assistant tests...")
    test_assistant_creation()
    test_library_info()
    test_chat()
    test_code_generation()
    test_concept_explanation()
    print("All AI Assistant tests passed!")

if __name__ == "__main__":
    run_all_tests()
