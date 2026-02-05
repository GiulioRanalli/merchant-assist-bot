# MerchantAssist Bot 🤖

An LLM-powered intelligent assistant that helps small business owners with common questions about payments, sales, inventory, and business operations.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-green.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Problem Statement

Small business owners face challenges getting quick answers:
- **Limited support hours**: Can't always reach customer service
- **Generic responses**: FAQ pages don't address specific situations
- **Time constraints**: Busy running their business
- **Technical complexity**: Payment and financial terms are confusing

## 💡 Solution

MerchantAssist Bot provides 24/7 intelligent support:
- **Natural Language Understanding**: Ask questions in plain English
- **Context-Aware Responses**: Understands business context
- **Actionable Guidance**: Step-by-step instructions
- **Multi-Domain Knowledge**: Payments, inventory, taxes, and more
- **Conversation Memory**: Maintains context across messages

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  User           │────▶│  Intent          │────▶│  Knowledge      │
│  Message        │     │  Classification  │     │  Retrieval      │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
┌─────────────────┐     ┌──────────────────┐              │
│  Response       │◀────│  LLM Response    │◀─────────────┘
│  to User        │     │  Generation      │
└─────────────────┘     └──────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/merchant-assist-bot.git
cd merchant-assist-bot
pip install -r requirements.txt
```

### Set up API Key

```bash
export OPENAI_API_KEY='your-api-key-here'
```

### Basic Usage

```python
from src.assistant import MerchantAssistant

# Initialize assistant
assistant = MerchantAssistant()

# Start conversation
response = assistant.chat("How do I handle a chargeback?")
print(response)

# Continue conversation (maintains context)
response = assistant.chat("What if the customer disputes it?")
print(response)
```

### Interactive CLI

```bash
python -m src.cli

# MerchantAssist Bot 🤖
# Type 'quit' to exit
# 
# You: How can I increase my sales?
# Bot: Here are some proven strategies to increase sales...
```

### API Server

```python
from src.api import run_server

run_server(host='0.0.0.0', port=8000)

# POST /chat
# {
#   "message": "How do I process a refund?",
#   "session_id": "user123"
# }
```

## 📊 Capabilities

### Payment Support
- Chargeback handling
- Refund processing
- Payment disputes
- Transaction troubleshooting
- Fee explanations

### Business Operations
- Inventory management tips
- Sales strategies
- Customer service best practices
- Pricing guidance

### Financial Guidance
- Cash flow basics
- Tax preparation tips
- Revenue analysis
- Cost optimization

### Technical Help
- POS system troubleshooting
- Integration guidance
- Report generation
- Data export assistance

## 🔧 Features

### RAG (Retrieval-Augmented Generation)
- Knowledge base of 500+ merchant FAQs
- Real-time document retrieval
- Context-aware responses

### Intent Classification
- Automatic topic detection
- Route to specialized handlers
- Fallback to general assistance

### Conversation Management
- Session-based memory
- Context window optimization
- Multi-turn conversations

### Safety & Compliance
- PII detection and masking
- Disclaimer for financial advice
- Escalation to human support

## 📁 Project Structure

```
merchant-assist-bot/
├── src/
│   ├── __init__.py
│   ├── assistant.py       # Main assistant class
│   ├── llm.py             # LLM wrapper
│   ├── rag.py             # Retrieval system
│   ├── intents.py         # Intent classification
│   ├── memory.py          # Conversation memory
│   ├── api.py             # FastAPI endpoints
│   └── cli.py             # Command-line interface
├── data/
│   ├── knowledge_base/    # FAQ documents
│   └── prompts/           # System prompts
├── tests/
│   └── test_assistant.py
├── requirements.txt
└── README.md
```

## 🎯 Example Conversations

### Payment Help
```
User: A customer is disputing a charge from last week. What should I do?

Bot: I understand you're dealing with a payment dispute. Here's what you should do:

1. **Gather Documentation**
   - Find the original transaction receipt
   - Collect any delivery confirmation
   - Save communication with the customer

2. **Review the Dispute**
   - Check if the charge was legitimate
   - Verify the amount matches the sale

3. **Respond Promptly**
   - You typically have 7-10 days to respond
   - Submit your evidence through your payment dashboard

Would you like me to walk you through the dispute response process step by step?
```

### Business Advice
```
User: My sales have been slow this month. Any suggestions?

Bot: I'd be happy to help you boost your sales! Here are some strategies that work well for small businesses:

**Quick Wins:**
- Run a limited-time promotion (creates urgency)
- Reach out to past customers with a special offer
- Update your social media with fresh content

**Medium-term Strategies:**
- Analyze which products sell best and promote them
- Consider bundle deals to increase average order value
- Ask satisfied customers for reviews

Would you like me to dive deeper into any of these strategies?
```

## 🤝 Economic Empowerment

MerchantAssist Bot supports small businesses by:
- **24/7 Availability**: Get help anytime, not just business hours
- **Instant Answers**: No waiting on hold for support
- **Personalized Guidance**: Advice tailored to your situation
- **Knowledge Democratization**: Enterprise-level support for everyone

## 📈 Future Roadmap

- [ ] Voice interface integration
- [ ] Multi-language support
- [ ] Integration with Square APIs for personalized insights
- [ ] Proactive notifications and tips
- [ ] Mobile app companion

## ⚠️ Disclaimer

MerchantAssist Bot provides general guidance and information. For specific legal, tax, or financial advice, please consult with qualified professionals.

## 📄 License

MIT License - empowering merchants with AI assistance.

## 🙏 Acknowledgments

Built with the goal of making business support accessible to all merchants.
