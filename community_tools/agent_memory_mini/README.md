# agent-memory-mini

Local persistent memory tools for CrewAI agents, backed by SQLite FTS5. No API key or external service is required.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Project: https://github.com/Xylos-Labs/crewai-agent-memory-mini

## Install

```bash
pip install crewai-agent-memory-mini
```

## Use

```python
from community_tools.agent_memory_mini.tool import memory_tools

tools = memory_tools("./.memory", namespace="research")
```

The tools let an agent remember, recall and forget namespaced facts across runs.
