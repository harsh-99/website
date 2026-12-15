---
title: "Diving Deeper into LLM Agents along with Code"
description: "How LLM agents work (brain, tools, memory), with Python implementations of ReAct and Reflexion for multi-hop question answering on HotpotQA."
date: 2024-12-15
tags: ["llm", "agents"]
draft: false
---
Many of us have seen the Iron Man movies, where Jarvis was an AI assistant for Iron Man, conducting various tasks for him. Well, with the advent of LLMs, don’t you feel that to some extent it has actually become possible, as LLMs have the capability of thinking, reasoning and to some extent executing an action (by writing code). This is where LLM agents come into play. In simple words, LLM agents are the ones that can do certain tasks by themselves with the help of using some external tool. For example, using a calculator (external tool) to do complex calculations, providing factually correct answers to very niche questions using Google or Wikipedia search (external tool), buying items you want by using Amazon (external tool), etc. The use cases are endless, but in this blog I want to focus on the implementation of some of the approaches which are commonly employed to improve the success rate of agents for conducting these tasks.

I will first highlight the essential components of an LLM agent, as knowing them is essential from an implementation standpoint as well as to understand the workflow.

**Agent Components**

- Brain → For any agent to do the assigned task they need to understand the task and then create a plan of action. This is done using LLMs, as they have the inherent capability of understanding a wide variety of things, have commonsense knowledge, and actionable insights on which tool to use and how to use it. It is not essential that a single LLM needs to be used; depending on the use case or strategy, multiple LLMs could also be used.
- Tool → These are essentially APIs which give LLMs access to do things they might not be able to do or are not good at. For example, LLMs are not as good as a calculator at performing plain arithmetic calculations, or an LLM by itself cannot place an order to buy anything until and unless it has API access to an e-commerce site to do that.
- Memory → A lot of tasks could be multi-step tasks, where a lot of back and forth might happen to eventually complete the task. For example, if I want an agent to buy a phone of less than \$500 with a good battery, then it will have to search for phones less than \$500 and, among the multiple phones, compare them for battery backup and then finally place an order. In such cases, an agent should have memory to know the historical steps it has already taken. For short-term memory we can simply provide the history in context, as is done while chatting with LLMs, and long-term memory is usually stored in a DB and retrieved as per the requirement.

For the sake of ease of understanding in the rest of the blog, we will discuss an agent which can provide answers to questions taken from the [HotpotQA](https://hotpotqa.github.io/) dataset. A one-liner about the dataset from its website: “HotpotQA is a question answering dataset featuring natural, multi-hop questions, with strong supervision for supporting facts to enable more explainable question answering systems”. So basically the questions require a lot of factual knowledge to be answered correctly. What do you think should be the flow of the agent for this dataset?

<figure>
  <img src="/images/blog/llm-agents-react-reflexion/01.png" alt="Basic agent workflow: a question goes to an LLM, which picks a topic to search; Wikipedia search returns content to a second LLM, which outputs the answer" width="901" height="181" loading="lazy" />
  <figcaption>Source: By Author</figcaption>
</figure>

Above is the most basic workflow, but I hope that reading so far has given a good feel of how agents work. If you want to dive deeper into understanding various types of agents, I would recommend reading [this](https://medium.com/the-modern-scientist/a-complete-guide-to-llms-based-autonomous-agents-part-i-69515c016792) blog. Now I will discuss two approaches, ReAct and Reflexion, along with their code, as they are among the popularly used approaches for implementing agents.

## ReAct

This approach draws a parallel from how humans complete a task. Well, let’s say I want to answer the question “What profession do Nicholas Ray and Elia Kazan have in common?”. Now, if I don’t have any prior knowledge of either of them, then my thought process would be something like: I will search for “Nicholas Ray”, then observe or understand who he was, what he did, etc., then I will search for “Elia Kazan” and, similar to Nicholas, I will observe the background of Elia as well, and at last I will come to a conclusion about what is common between them. If you noticed, there is a pattern here. I first understand the problem at hand and think about how to solve it, then do an action, then observe the result and, using the observation, think again about my next step and take action. I keep doing this till I get my final answer. Likewise, in the ReAct framework, an agent “Thinks”, then does an “Action”, then “Observes” the outcome, and keeps doing this till a final conclusion is reached or the maximum number of such steps are done.

Now when implementing an LLM agent, kindly keep in mind that it’s more about prompt tuning than any other thing. For my implementation, I am borrowing code from [this](https://github.com/noahshinn/reflexion/tree/main) repository.

The prompt which we are going to use looks something like this:

```python
REACT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types: 
(1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
(2) Lookup[keyword], which returns the next sentence containing keyword in the last passage successfully found by Search.
(3) Finish[answer], which returns the answer and finishes the task.
You may take as many steps as necessary.
Here are some examples:
{examples}
(END OF EXAMPLES)
Question: {question}{scratchpad}"""
```

As mentioned above, we will be using some in-context examples which will help the LLM understand the task and actions better. Go over at least one example to get the hang of the process, and you can find more examples [here](https://github.com/noahshinn/reflexion/blob/main/hotpotqa_runs/fewshots.py#L1).

```python
react_examples = """Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?
Thought 1: I need to search Colorado orogeny, find the area that the eastern sector of the Colorado orogeny extends into, then find the elevation range of the area.
Action 1: Search[Colorado orogeny]
Observation 1: The Colorado orogeny was an episode of mountain building (an orogeny) in Colorado and surrounding areas.
Thought 2: It does not mention the eastern sector. So I need to look up eastern sector.
Action 2: Lookup[eastern sector]
Observation 2: (Result 1 / 1) The eastern sector extends into the High Plains and is called the Central Plains orogeny.
Thought 3: The eastern sector of Colorado orogeny extends into the High Plains. So I need to search High Plains and find its elevation range.
Action 3: Search[High Plains]
Observation 3: High Plains refers to one of two distinct land regions:
Thought 4: I need to instead search High Plains (United States).
Action 4: Search[High Plains (United States)]
Observation 4: The High Plains are a subregion of the Great Plains. From east to west, the High Plains rise in elevation from around 1,800 to 7,000 ft (550 to 2,130 m).[3]
Thought 5: High Plains rise in elevation from around 1,800 to 7,000 ft, so the answer is 1,800 to 7,000 ft.
Action 5: Finish[1,800 to 7,000 ft]

Question: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who Matt Groening named after who?
Thought 1: The question simplifies to "The Simpsons" character Milhouse is named after who. I only need to search Milhouse and find who it is named after.
Action 1: Search[Milhouse]
Observation 1: Milhouse Mussolini Van Houten is a recurring character in the Fox animated television series The Simpsons voiced by Pamela Hayden and created by Matt Groening.
Thought 2: The paragraph does not tell who Milhouse is named after, maybe I can look up "named after".
Action 2: Lookup[named after]
Observation 2: (Result 1 / 1) Milhouse was named after U.S. president Richard Nixon, whose middle name was Milhous. 
Thought 3: Milhouse was named after U.S. president Richard Nixon, so the answer is Richard Nixon.
Action 3: Finish[Richard Nixon]"""
```

Now we will set some important hyperparameters: the question which we are going to ask, the answer to it, the prompt template and, most importantly, the tool (“search_data”) which will be used for doing the action.

```python
from langchain.prompts import PromptTemplate
from langchain import Wikipedia
from langchain.agents.react.base import DocstoreExplorer

question = "Were Pavel Urysohn and Leonid Levin known for the same type of work?"
key = "yes"
max_steps = 6
agent_prompt = PromptTemplate(input_variables=["examples", "question", "scratchpad"], 
                                                   template = REACT_INSTRUCTION,)
search_data = DocstoreExplorer(Wikipedia())
```

Now comes the main loop. We will append the question to the main prompt and ask the LLM to generate a thought. Once the thought is generated, based on the thought we will invoke the LLM to generate an action in the required format. Once the action is generated, we perform the action and add the outcome as observation. This loop continues till the action type is Finish or the maximum number of steps is reached.

```python
# invoke_llm_with_text --> Function for calling LLM which task prompt and stop sequence as input
string_scratchpad = ""
for step_n in range(1, 1+max_steps):
    #Think
    string_scratchpad += f'\nThought {step_n}:'
    generated_prompt = agent_prompt.format(examples = react_examples, question = question, scratchpad = string_scratchpad)
    llm_output = invoke_llm_with_text(generated_prompt, stop_sequence = ["\n"])
    llm_output = llm_output.strip('\n').strip().replace('\n', '')
    string_scratchpad += ' ' + llm_output

    # Act
    string_scratchpad += f'\nAction {step_n}:'
    generated_prompt = agent_prompt.format(examples = react_examples, question = question, scratchpad = string_scratchpad)
    llm_output = invoke_llm_with_text(generated_prompt, stop_sequence = ["\n"])
    llm_output = llm_output.strip('\n').strip().replace('\n', '')
    string_scratchpad += ' ' + llm_output
    # parse_action function extract the function from LLM generated output (string)
    action_type, argument = parse_action(llm_output)
    print(string_scratchpad.split('\n')[-1])

    # Observe
    string_scratchpad += f'\nObservation {step_n}: '
    if action_type == 'Finish':
        answer = argument
        #key is the ground truth
        if answer==key:
            string_scratchpad += 'Answer is CORRECT'
        else: 
            string_scratchpad += 'Answer is INCORRECT'
        finished = True
        break

    if action_type == 'Search':
        try:
            string_scratchpad += search_data.search(argument).strip('\n').strip().replace('\n', '')
        except Exception as e:
            print(e)
            string_scratchpad += f'Could not find that page, please try again.'
        
    elif action_type == 'Lookup':
        try:
            string_scratchpad += search_data.lookup(argument).strip('\n').strip().replace('\n', '')
        except ValueError:
            string_scratchpad += f'The last page Searched was not found, so you cannot Lookup a keyword in it. Please try one of the similar pages given.'

    else:
        string_scratchpad += 'Invalid Action. Valid Actions are Lookup[<topic>] Search[<topic>] and Finish[<answer>].'

    print(string_scratchpad.split('\n')[-1])
```

## Reflexion

So Reflexion is an extension of the ReAct approach. In ReAct we had a stopping criterion apart from successfully finding the answer, i.e. if the maximum number of allowed loops of Think → Act → Observe are done, then stop, and it will be counted as a failure. Reflexion extends this one step further: they propose that, as we humans tend to learn from our failures, likewise LLM agents could also learn from their failures, i.e. use past failures. So we send our thoughts, actions and observations from the failed attempt to another agent (secondary) to understand where and why the agent (primary) failed, and use this as reinforcement when the agent (primary) is trying to solve the task again. This ensures that the primary agent does not make the same mistake again.

<figure>
  <img src="/images/blog/llm-agents-react-reflexion/02.png" alt="Reflexion architecture: an Actor LM acts in the environment, an Evaluator LM scores the trajectory (short-term memory), and a Self-reflection LM writes reflective text into experience (long-term memory) for the Actor" width="471" height="403" loading="lazy" />
  <figcaption>Source: <a href="https://arxiv.org/pdf/2303.11366">https://arxiv.org/pdf/2303.11366</a></figcaption>
</figure>

Let’s start with the code as it will give more clarity about the workflow. Here we will have two prompts, one for our primary agent and another for the secondary agent summarising the failure of the main agent.

```python
primary_agent = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types: 
(1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
(2) Lookup[keyword], which returns the next sentence containing keyword in the last passage successfully found by Search.
(3) Finish[answer], which returns the answer and finishes the task.
You may take as many steps as necessary.
Here are some examples:
{examples}
(END OF EXAMPLES)

{reflections}

Question: {question}{scratchpad}"""

secondary_agent = """You are an advanced reasoning agent that can improve based on self refection. You will be given a previous reasoning trial in which you were given access to an Docstore API environment and a question to answer. You were unsuccessful in answering the question either because you guessed the wrong answer with Finish[<answer>], or you used up your set number of reasoning steps. In a few sentences, Diagnose a possible reason for failure and devise a new, concise, high level plan that aims to mitigate the same failure. Use complete sentences.  
Here are some examples:
{examples}

Previous trial:
Question: {question}{scratchpad}

Reflection:"""
```

The examples for the primary agent will remain the same. I will add one example for the secondary agent below. More could be found [here](https://github.com/noahshinn/reflexion/blob/main/hotpotqa_runs/fewshots.py#L68).

```python
reflect_examples = """
Previous Trial:
Question: The Rome Protocols were signed by three Prime Ministers one of which was assassinated as part of what?
Thought 1: I need to search Rome Protocols, find the three Prime Ministers, then find what they were assassinated as part of.
Action 1: Search[Rome Protocols]
Observation 1: The Rome Protocols were a series of three international agreements concluded in Rome on 17 March 1934 between the governments of Austria, Hungary and Italy. They were signed by Italian Prime Minister Benito Mussolini, Austrian Chancellor Engelbert Dollfuss and Hungarian Prime Minister Gyula Gömbös. All of the protocols went into effect on 12 July 1934 and were registered in League of Nations Treaty Series on 12 December 1934.
Thought 2: The three Prime Ministers were Benito Mussolini, Engelbert Dollfuss, and Gyula Gömbös. I need to search Benito Mussolini and find what he was assassinated as part of.
Action 2: Search[Benito Mussolini]
Observation 2: Benito Amilcare Andrea Mussolini (UK:  MU(U)SS-ə-LEE-nee, US:  MOOSS-, Italian: [beˈniːto aˈmilkare anˈdrɛːa mussoˈliːni]; 29 July 1883 – 28 April 1945) was an Italian politician and journalist who founded and led the National Fascist Party (PNF). He was Prime Minister of Italy from the March on Rome in 1922 until his deposition in 1943, as well as "Duce" of Italian fascism from the establishment of the Italian Fasces of Combat in 1919 until his summary execution in 1945 by Italian partisans. As dictator of Italy and principal founder of fascism, Mussolini inspired and supported the international spread of fascist movements during the inter-war period.Mussolini was originally a socialist politician and a journalist at the Avanti! newspaper. In 1912, he became a member of the National Directorate of the Italian Socialist Party (PSI), but he was expelled from the PSI for advocating military intervention in World War I, in opposition to the party's stance on neutrality. In 1914, Mussolini founded a new journal, Il Popolo d'Italia, and served in the Royal Italian Army during the war until he was wounded and discharged in 1917. Mussolini denounced the PSI, his views now centering on Italian nationalism instead of socialism, and later founded the fascist movement which came to oppose egalitarianism and class conflict, instead advocating "revolutionary nationalism" transcending class lines. On 31 October 1922, following the March on Rome (28–30 October), Mussolini was appointed prime minister by King Victor Emmanuel III, becoming the youngest individual to hold the office up to that time. After removing all political opposition through his secret police and outlawing labor strikes, Mussolini and his followers consolidated power through a series of laws that transformed the nation into a one-party dictatorship. Within five years, Mussolini had established dictatorial authority by both legal and illegal means and aspired to create a totalitarian state. In 1929, Mussolini signed the Lateran Treaty with the Holy See to establish Vatican City.
Mussolini's foreign policy aimed to restore the ancient grandeur of the Roman Empire by expanding Italian colonial possessions and the fascist sphere of influence. In the 1920s, he ordered the Pacification of Libya, instructed the bombing of Corfu over an incident with Greece, established a protectorate over Albania, and incorporated the city of Fiume into the Italian state via agreements with Yugoslavia. In 1936, Ethiopia was conquered following the Second Italo-Ethiopian War and merged into Italian East Africa (AOI) with Eritrea and Somalia. In 1939, Italian forces annexed Albania. Between 1936 and 1939, Mussolini ordered the successful Italian military intervention in Spain in favor of Francisco Franco during the Spanish Civil War. Mussolini's Italy initially tried to avoid the outbreak of a second global war, sending troops at the Brenner Pass to delay Anschluss and taking part in the Stresa Front, the Lytton Report, the Treaty of Lausanne, the Four-Power Pact and the Munich Agreement. However, Italy then alienated itself from Britain and France by aligning with Germany and Japan. Germany invaded Poland on 1 September 1939, resulting in declarations of war by France and the UK and the start of World War II.
On 10 June 1940, Mussolini decided to enter the war on the Axis side. Despite initial success, the subsequent Axis collapse on multiple fronts and eventual Allied invasion of Sicily made Mussolini lose the support of the population and members of the Fascist Party. As a consequence, early on 25 July 1943, the Grand Council of Fascism passed a motion of no confidence in Mussolini; later that day King Victor Emmanuel III dismissed him as head of government and had him placed in custody, appointing Pietro Badoglio to succeed him as Prime Minister. After the king agreed to an armistice with the Allies, on 12 September 1943 Mussolini was rescued from captivity in the Gran Sasso raid by German paratroopers and Waffen-SS commandos led by Major Otto-Harald Mors. Adolf Hitler, after meeting with the rescued former dictator, then put Mussolini in charge of a puppet regime in northern Italy, the Italian Social Republic (Italian: Repubblica Sociale Italiana, RSI), informally known as the Salò Republic, causing a civil war. In late April 1945, in the wake of near total defeat, Mussolini and his mistress Clara Petacci attempted to flee to Switzerland, but both were captured by Italian communist partisans and summarily executed by firing squad on 28 April 1945 near Lake Como. The bodies of Mussolini and his mistress were then taken to Milan, where they were hung upside down at a service station to publicly confirm their demise.
Thought 3: Benito Mussolini was assassinated as part of the collapse of the Axis powers during World War II. So the Rome Protocols were signed by three Prime Ministers one of which was assassinated as part of World War II.
Action 3: Finish[World War II]

Reflection: I searched one of the prime ministers involved in the signing, then attemted to answer right away. I should have searched each of the prime ministers, then looked up 'death' on each of their pages in order to get more information before answering."""
```

Almost all the parameters are the same, just that a new template is introduced here for the secondary agent.

```python
from langchain.prompts import PromptTemplate
from langchain import Wikipedia
from langchain.agents.react.base import DocstoreExplorer

question = "Were Pavel Urysohn and Leonid Levin known for the same type of work?"
key = "yes"
max_steps = 6
primary_agent_prompt = PromptTemplate(
                        input_variables=["examples", "reflections", "question", "scratchpad"],
                        template = primary_agent,
                        )

secondary_agent_prompt = PromptTemplate(
                        input_variables=["examples", "question", "scratchpad"],
                        template = secondary_agent,
                        )
search_data = DocstoreExplorer(Wikipedia())
reflections = []
reflection_str = ""
```

Coming to the main loop! Here we have added one more outer for loop, where if the agent is unable to finish the task then we call the secondary agent, which reflects upon the steps the primary agent has taken and concludes why the primary agent might have failed. Then, when the primary agent retries to solve the task, this reflection is also given in the prompt to avoid the same mistake again.

```python
# invoke_llm_with_text --> Function for calling LLM which task prompt and stop sequence as input
for outer in range(5):
    string_scratchpad = ""
    for step_n in range(1, 1+max_steps):
        #Think
        string_scratchpad += f'\nThought {step_n}:'
        generated_prompt = primary_agent_prompt.format(examples = react_examples, reflections = reflection_str, question = question, scratchpad = string_scratchpad)
        llm_output = invoke_llm_with_text(generated_prompt, stop_sequence=["\n"])
        llm_output = llm_output.strip('\n').strip().replace('\n', '')
        string_scratchpad += ' ' + llm_output

        # Act
        string_scratchpad += f'\nAction {step_n}:'
        generated_prompt = primary_agent_prompt.format(examples = react_examples, reflections = reflection_str, question = question, scratchpad = string_scratchpad)
        llm_output = invoke_llm_with_text(generated_prompt, stop_sequence=["\n"])
        llm_output = llm_output.strip('\n').strip().replace('\n', '')
        string_scratchpad += ' ' + llm_output
        action_type, argument = parse_action(llm_output)
        print(string_scratchpad.split('\n')[-1])

        # Observe
        string_scratchpad += f'\nObservation {step_n}: '
        if action_type == 'Finish':
            answer = argument
            if answer==key:
                string_scratchpad += 'Answer is CORRECT'
            else: 
                string_scratchpad += 'Answer is INCORRECT'
            finished = True
            break

        if action_type == 'Search':
            try:
                string_scratchpad += search_data.search(argument).strip('\n').strip().replace('\n', '')
            except Exception as e:
                print(e)
                string_scratchpad += f'Could not find that page, please try again.'
            
        elif action_type == 'Lookup':
            try:
                string_scratchpad += search_data.lookup(argument).strip('\n').strip().replace('\n', '')
            except ValueError:
                string_scratchpad += f'The last page Searched was not found, so you cannot Lookup a keyword in it. Please try one of the similar pages given.'

        else:
            string_scratchpad += 'Invalid Action. Valid Actions are Lookup[<topic>] Search[<topic>] and Finish[<answer>].'

        print(string_scratchpad.split('\n')[-1])
    if finished:
        break
    #Reflexion
    generated_prompt = secondary_agent_prompt.format(examples = reflect_examples, question = question, scratchpad = string_scratchpad)
    reflections += [invoke_llm_with_text(generated_prompt, stop_sequence=["\n"]).strip('\n').strip().replace('\n', '')]
    reflections_str = REFLECTION_HEADER + 'Reflections:\n- ' + '\n- '.join([r.strip() for r in reflections])
```

I hope the above implementation gave you a good understanding of how agents are usually implemented and that it’s not very difficult to implement one of these. Certainly the prompt and in-context examples play a crucial role in determining the success rates of your agents. Note that this is an implementation of an agent for HotpotQA questions; you will have to change the prompts and actions if the task at hand is different.

---

*Originally published on [Medium](https://medium.com/@AnveeNaik/diving-deeper-into-llm-agents-along-with-code-2e6f7a66395f).*
