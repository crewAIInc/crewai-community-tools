# Optional environment variables:
#   OURS_MCP_URL (defaults to https://api.ours.meme/api/mcp; set to https://devapi.ours.meme/api/mcp for testnet sandbox)

from crewai import Agent
from community_tools.ours.tool import OursPerpTool


def main() -> None:
    tool = OursPerpTool()

    # 1. Direct invocation: query 24/7 XAU Gold perpetual market on BNB Chain
    direct_result = tool.run(action="get_markets", market_symbol="XAU")
    print("Direct tool output:\n", direct_result)

    # 2. Pass the same tool instance to a CrewAI Agent
    trader_analyst = Agent(
        role="BNB Chain Perpetuals Analyst",
        goal="Inspect 24/7 XAU Gold perpetual markets and live T+1 LossMining status on Ours.meme.",
        backstory="Specializes in Pyth-backed perpetuals and non-custodial DeFi execution.",
        tools=[tool],
        verbose=True,
    )
    print("Agent initialized with tool:", trader_analyst.tools[0].name)


if __name__ == "__main__":
    main()
