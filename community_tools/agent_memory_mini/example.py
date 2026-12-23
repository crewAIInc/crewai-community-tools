"""Example use of agent-memory-mini with CrewAI.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.
"""

from crewai import Agent, Task

from community_tools.agent_memory_mini.tool import memory_tools

researcher = Agent(
    role="Researcher",
    goal="Remember useful facts across tasks.",
    backstory="A researcher with local persistent memory.",
    tools=memory_tools("./.memory", namespace="research"),
)

task = Task(
    description="Remember that the user prefers concise answers.",
    expected_output="Confirmation that the preference was saved.",
    agent=researcher,
)

if __name__ == "__main__":
    print(task)
