---
title: "Understanding Agentic RAG and How It’s Different From RAG With Code"
description: "How agentic RAG differs from standard RAG, with a LangChain proof of concept of an agent that picks its own retrieval tools and a side-by-side comparison."
date: 2025-01-28
tags: ["rag", "agents", "llm"]
draft: false
---
In the world of Large Language Models (LLMs), Retrieval Augmented Generation (RAG) has emerged as a game-changer. Traditional RAG, while groundbreaking, often follows a predictable pattern: fetch information based on a user’s query, then use that information to generate a response. But what if we could make this process more intelligent, more adaptable? Enter Agentic RAG, a significant leap forward that’s as different from traditional RAG as a smartphone is from a flip phone.

Imagine asking a customer service chatbot a complex question that requires information from multiple sources. Traditional RAG might struggle to provide a comprehensive answer, but Agentic RAG, with its AI-powered agents, can navigate through knowledge bases, product manuals, and customer history to deliver a personalized solution. That’s the power of Agentic RAG — it transforms LLMs from passive information processors into active knowledge seekers.

## RAG

RAG enhances LLMs by combining their generative power with the ability to access and retrieve relevant information from external knowledge sources. This approach allows LLMs to generate more informed and comprehensive responses, grounded in factual knowledge and real-world data.

A typical RAG system involves the following steps:

1. **Question Encoding:** The user’s query or prompt is encoded into a vector representation that captures its semantic meaning.
2. **Knowledge Retrieval:** The encoded query is used to search through an external knowledge base, which could be a collection of documents, a database, or even the internet. The most relevant information to the query is retrieved.
3. **Information Augmentation:** The retrieved information is combined with the original query to provide a richer context for the LLM.
4. **Response Generation:** The LLM generates a response based on the augmented information, ensuring that the output is grounded in factual knowledge and relevant to the user’s query.

<figure>
  <img src="/images/blog/agentic-rag-vs-rag/01.png" alt="Standard RAG pipeline: documents and the user query are encoded by an embedding model and indexed and searched in a vector database; the similar documents plus the query form the prompt for the LLM, which produces the response" width="1592" height="740" loading="lazy" />
  <figcaption>Image from: <a href="https://arxiv.org/pdf/2501.09136">https://arxiv.org/pdf/2501.09136</a></figcaption>
</figure>

While RAG makes LLMs more useful for practical purposes, it often follows a relatively linear and straightforward process. RAG cannot understand user intent and plan retrieval strategies, as in whether it should search the internet or a knowledge base. Its scope of solving the problem at hand is limited, largely because of following a fixed process.

## Agentic RAG

Agentic RAG infuses the core principles of RAG with the capabilities of AI agents. These agents act as intermediaries between the user’s query and external knowledge sources, enabling a more dynamic and nuanced approach to information retrieval. Instead of simply relying on keywords or semantic similarity, these agents can understand the user’s intent, plan and reason, and adapt their strategies on the fly.

But how does Agentic RAG achieve this? Let’s break it down:

1. **Prompt:** It all starts with the user’s query or request to the LLM.
2. **LLM:** This is the brain of the operation, a large language model that generates responses based on the user’s query and the information retrieved by the agent.
3. **Agent:** These are the AI-powered workhorses that use tools and functions to retrieve and process information from various sources to solve tasks.
4. **Tools/Functions:** This is the arsenal at the agent’s disposal, including APIs, databases, and other external resources used to gather and process information.

<figure>
  <img src="/images/blog/agentic-rag-vs-rag/02.png" alt="Single-agent agentic RAG: a retrieval router agent receives the prompt and chooses among tools (vector search X, vector search Y, web search) over different data sources before the LLM generates the response" width="1506" height="448" loading="lazy" />
  <figcaption>Image from: <a href="https://arxiv.org/pdf/2501.09136">https://arxiv.org/pdf/2501.09136</a></figcaption>
</figure>

**Code Example (Conceptual)**

```python
class Agent:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = tools

    def solve_task(self, prompt):
        # 1. Understand the prompt using the LLM
        intent = self.llm.understand_intent(prompt)

        # 2. Plan retrieval strategy based on intent
        plan = self.llm.plan_retrieval(intent)

        # 3. Execute the plan using available tools
        results = self.execute_plan(plan)

        # 4. Generate a response using the LLM
        response = self.llm.generate_response(results)

        return response
```

Agentic RAG architectures can have varying levels of complexity, ranging from single-agent systems that act as routers to multi-agent systems with more intricate interactions. In a single-agent system, the agent acts as a router, deciding which knowledge source to retrieve information from. Multi-agent systems involve multiple agents that can collaborate and communicate to solve more complex tasks.

Furthermore, Agentic RAG breaks the linear flow of standard RAG systems by giving the agent the ability to take multiple steps to achieve a goal. This allows the agent to not only retrieve information but also to manipulate the query, summarize results, and even generate new data to answer the question effectively.

## Code with LangChain

I will provide a small proof of concept on how an agentic RAG could be implemented and also how this is better.

```python
from langchain.agents import initialize_agent, Tool
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory

# Dummy KnowledgeBase class
class KnowledgeBase:
    def __init__(self):
        self.data = {
            "battery_issue": "Recent software updates may temporarily increase battery drain due to background processes.",
            "battery_optimization_tips": "To improve battery life, try enabling Battery Saver mode and closing unused apps."
        }

    def search(self, query):
        # Search for relevant entries in the knowledge base
        for key, value in self.data.items():
            if key in query.lower():
                return value
        return "No relevant information found in the knowledge base."

# Dummy ProductManual class
class ProductManual:
    def __init__(self):
        self.manual = {
            "battery_saver": "Battery Saver mode reduces power consumption by limiting background activity.",
            "restart_steps": "To restart your phone, hold the power button for 5 seconds and select 'Restart'."
        }

    def search(self, query):
        # Search for relevant details in the product manual
        for key, value in self.manual.items():
            if key in query.lower():
                return value
        return "No relevant details found in the product manual."

# Context analysis tool
def analyze_user_context(user_data):
    import ast
    user_data = ast.literal_eval(user_data)
    print(user_data)
    if user_data.get("recent_update", False):
        return "Recent updates may cause temporary background activity spikes. This is a known issue."
    if user_data.get("high_usage_hours", 0) > 8:
        return "Your usage pattern suggests heavy battery usage. Consider optimizing app usage and screen brightness."
    return "No specific context found for the provided data."

# Initialize dummy data sources
knowledge_base = KnowledgeBase()
product_manual = ProductManual()

# Define tools
tools = [
    Tool(
        name="KnowledgeBase",
        func=lambda query: knowledge_base.search(query),
        #biasing the invocation as we are using dictionary in knowledge base & product manual and not actual semantic similarity
        description="Searches the knowledge base for relevant product information. Some query are battery_issue, battery_optimization_tips",
    ),
    Tool(
        name="ProductManual",
        func=lambda query: product_manual.search(query),
        #biasing the invocation as we are using dictionary in knowledge base & product manual and not actual semantic similarity
        description="Searches the product manual for device-specific instructions. Some query are battery_saver, restart_steps",
    ),
    Tool(
        name="UserContextAnalyzer",
        func=lambda user_data: analyze_user_context(user_data),
        description="Analyzes user-provided data to give tailored insights.",
    ),
]

# Initialize LLM and memory
llm = ChatOpenAI(temperature=0)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Create an agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    memory=memory,
    verbose=True,
)

# Simulated user query with context
user_query = "Why is my phone's battery draining so quickly?"
user_data = {
    "recent_update": True,
    "high_usage_hours": 2# Simulating light usage
}

# Run the agent
response = agent.run(
    f"{user_query} User data: {user_data}"
)
print(response)
```

To make the difference more clear and show how the above code works, imagine Priya, a busy professional, noticing her new smartphone’s battery draining faster than expected. Frustrated, she asks the customer service chatbot, *“Why is my phone’s battery draining quickly, and how can I fix it?”*

Traditional RAG might retrieve a generic response from FAQs: *“Battery life depends on usage. Try closing background apps or lowering screen brightness.”* While technically correct, this answer is too broad to address Priya’s specific issue.

Agentic RAG, on the other hand (which we just implemented), dives deeper. It first checks the data provided to get the entire context, then pulls details from the knowledge base about battery optimization. It then provides a tailored response: *“The phone’s battery may be draining quickly due to recent updates causing background activity spikes. Enable Battery Saver mode and close unused apps to optimize battery life.”*

Providing logs from the above execution.

```text
We should analyze the user data provided to understand the context of the issue.
Action: UserContextAnalyzer
Action Input: {'recent_update': True, 'high_usage_hours': 10}{'recent_update': True, 'high_usage_hours': 10}

Observation: Recent updates may cause temporary background activity spikes. This is a known issue.
Thought:We should provide the user with tips on battery optimization to help address the issue.
Action: KnowledgeBase
Action Input: battery_optimization_tips
Observation: To improve battery life, try enabling Battery Saver mode and closing unused apps.
Thought:The user should follow the battery optimization tips provided to improve battery life.
Final Answer: The phone's battery may be draining quickly due to recent updates causing background activity spikes. Enable Battery Saver mode and close unused apps to optimize battery life.

> Finished chain.
The phone's battery may be draining quickly due to recent updates causing background activity spikes. Enable Battery Saver mode and close unused apps to optimize battery life.
```

## Agentic RAG vs. Traditional RAG: A Comparative Analysis

While both Agentic RAG and traditional RAG aim to enhance LLMs with external knowledge, they differ significantly in their approach and capabilities. Here’s a closer look at their key distinctions:

| Feature | Traditional RAG | Agentic RAG | Example |
| --- | --- | --- | --- |
| Retrieval Mechanism | Relies on basic keyword matching or semantic similarity to retrieve relevant information. | Employs AI agents that can understand user intent, plan retrieval strategies, and dynamically adapt to new information. | In a customer support scenario, traditional RAG might retrieve documents based on keywords in the customer's query, while Agentic RAG could analyze the query's intent and retrieve information from various sources like knowledge bases, product manuals, and customer history. |
| Decision-Making | Primarily focuses on retrieving and processing information; limited decision-making capabilities. | Agents can make autonomous decisions about which information to retrieve, how to process it, and what actions to take. | Imagine a user asks, "What are the pros and cons of using solar panels for my home?" Traditional RAG retrieves general information on solar panels but may miss user-specific details. Agentic RAG, by using tools like location APIs and energy consumption data (with permission), can tailor responses by factoring in local incentives, energy needs, and other personalized factors for a more relevant answer. |
| Complexity Handling | Well-suited for simple queries and straightforward information retrieval tasks. | Can handle complex, multi-step queries that require reasoning, planning, and the use of external tools. | If a user asks for a comparison of different products, traditional RAG might struggle to synthesize information from multiple sources, while Agentic RAG could gather data from various websites, analyze reviews, and present a comparative table. |
| Real-time Adaptation | Typically relies on pre-indexed knowledge sources; limited ability to adapt to real-time information changes. | Agents can access and integrate real-time data, ensuring responses are up-to-date and relevant. | When asked about the current stock price of a company, traditional RAG might provide outdated information, while Agentic RAG could access a live stock ticker and provide the latest price. |

## Conclusion

Agentic RAG is a paradigm shift in how we leverage external knowledge to enhance LLMs. By moving beyond the limitations of traditional RAG, it unlocks new possibilities for creating AI systems that can better understand, reason, and act upon information. This has significant implications for various domains, from customer service and content creation to research and decision-making.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/understanding-agentic-rag-and-how-its-different-from-rag-with-code-cf627a8f3ef3).*
