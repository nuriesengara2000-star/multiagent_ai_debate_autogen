#  Multi-Agent AI Debate System (AutoGen)

##  About the project

This project is a **multi-agent debate system** built with Microsoft AutoGen.

The idea is simple: instead of one AI, I created **a group of AI agents**.
Each agent has a different role and opinion. They discuss one topic together like real people.

The agents:

* Moderator
* Optimist
* Skeptic
* Financial Analyst

They talk, argue, ask questions, and give different views.

---

##  Project goal
The goal of this project is:

* to show how **multi-agent systems** work
* to create a **structured debate** between AI agents
* to get a **more balanced and deep analysis** than a single AI

This approach is useful in:

* business decision making
* research
* education

---

##  Debate topic example

Example topic used:

> "Artificial Intelligence will do more good than harm for humanity over the next 20 years."

The agents discuss this topic in several rounds.

---

##  How it works

The system uses:

* `AutoGen GroupChat`
* `GroupChatManager`
* custom speaker order
* evaluation system after debate

Each round has this order:

Moderator → Optimist → Skeptic → Analyst → Moderator summary

---

##  Project structure

project-15-multiagent-debate/
│
├── agents/
│   ├── moderator.py
│   ├── optimist.py
│   ├── skeptic.py
│   ├── analyst.py
│   └── evaluator.py
│
├── utils/
│   ├── logger.py
│   └── speaker_selector.py
│
├── config/
│   └── llm_config.py
│
├── output/
│   └── debate_log.md
│
├── main.py
├── requirements.txt
└── README.md

---

##  How to run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API key

This project uses a `.env` file to store API keys.

Create a file named `.env` in the root folder:

OPENAI_API_KEY=your_api_key_here

The project automatically loads this file using `python-dotenv`.
`

### 3. Run project

```bash
python main.py
```

Optional parameters:

```bash
python main.py --rounds 4
python main.py --topic "Will AI replace programmers?"
python main.py --no-eval
```

---

##  Output

After running the program you will get:

```
output/debate_log.md
```

Inside you will see:

* Round 1, Round 2, Round 3
* Final summary
* Evaluation results

---

##  Evaluation system

After the debate, there is an **evaluation step**.

It checks:

* which agent was most persuasive
* strengths and weaknesses of each agent
* logical fallacies
* key disagreements
* consensus points

In my run, the winner was:

 **Financial Analyst**

because it gave balanced and data-based arguments.

---

##  Problems I had and how I solved them

During this project I had several problems.

### 1. AutoGen version problem

Error:

```
LLMConfig got unexpected keyword max_retries
```

Solution:
➡ I updated the code and removed `max_retries` from config.

---

### 2. Python module errors

Error:

```
ModuleNotFoundError: agents
```

Solution:
➡ I created folders `agents/`, `utils/`, `config/`
➡ and added `__init__.py` files

---

### 3. Environment variable not working

Problem:
`OPENAI_API_KEY is not set`

Solution:
➡ for that i created a .env and set API key

---

### 4. API key safety

I learned that API keys must not be shared.
So I deleted the old key and created a new one.

---

##  What I learned

From this project I learned:

* how **multi-agent systems** work
* how to design **system prompts for different roles**
* how to control **dialogue flow**
* how to build **evaluation systems**
* how to debug real AI pipelines

---

##  My conclusions

Using many agents is better than one agent because:

* we get different opinions
* we see risks and benefits
* we get more balanced answers

The Moderator is important because it keeps the discussion structured.

The Analyst was the strongest because it used **data + logic + balance**.

---

##  Demo summary (short version)

In this project I created a multi-agent AI debate system.

Instead of one AI, I built a system of different agents with different roles.
They discuss a topic and produce a structured, balanced analysis.

This shows how AI can simulate real decision-making discussions.

---

##  Final note

This project helped me understand how modern AI systems can work together as a team.

Multi-agent architecture is very powerful and useful for real-world problems.

---

**Author:** Nursultan
**Course:** Generative AI Engineer
