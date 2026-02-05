"""
Command-Line Interface for MerchantAssist Bot
Interactive chat interface for testing and demo
"""

import sys
from .assistant import MerchantAssistant


def main():
    """Run the interactive CLI."""
    print("\n" + "=" * 50)
    print("🤖 MerchantAssist Bot")
    print("=" * 50)
    print("Your AI assistant for business questions.")
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to start a new conversation.")
    print("=" * 50 + "\n")
    
    # Initialize assistant
    try:
        assistant = MerchantAssistant()
    except Exception as e:
        print(f"Error initializing assistant: {e}")
        print("Running in demo mode with mock responses.\n")
        assistant = MerchantAssistant()
    
    session_id = "cli_session"
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Check for commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using MerchantAssist Bot. Goodbye! 👋\n")
                break
            
            if user_input.lower() == 'clear':
                assistant.reset_conversation(session_id)
                print("\n✓ Conversation cleared. Starting fresh!\n")
                continue
            
            if user_input.lower() == 'help':
                print_help()
                continue
            
            # Get response
            response = assistant.chat(user_input, session_id)
            
            # Print response
            print(f"\nBot: {response.message}\n")
            
            # Show suggestions if available
            if response.suggestions:
                print("💡 You might also want to ask:")
                for suggestion in response.suggestions[:3]:
                    print(f"   • {suggestion}")
                print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye! 👋\n")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.\n")


def print_help():
    """Print help information."""
    print("""
📚 MerchantAssist Bot Help
--------------------------

I can help you with:
• Payment processing (refunds, chargebacks, disputes)
• Business operations (inventory, sales, customer service)
• Technical support (POS systems, integrations)
• General business guidance

Commands:
• 'clear' - Start a new conversation
• 'help' - Show this help message
• 'quit' or 'exit' - End the session

Example questions:
• "How do I handle a chargeback?"
• "What's the best way to increase sales?"
• "How do I process a refund?"
• "What are my payment processing fees?"
""")


if __name__ == "__main__":
    main()
