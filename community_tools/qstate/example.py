"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
    QSTATE_WALLET_PRIVATE_KEY  optional; a Base wallet holding a few dollars of USDC.
                               Without it, qstate_notarize only reports its price.
    OPENAI_API_KEY or MODEL    optional; runs the crew at the end.

The verify and swap quote tools are free and need no key.
"""

import json
import os
import urllib.request

from crewai import Agent, Crew, Process, Task

from tool import QstateNotarizeTool, QstateSwapQuoteTool, QstateVerifyReceiptTool

SAMPLE_RECEIPT = "https://qstate.tensorust.com/samples/single-receipt.json"
BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"


def direct_calls(notarize, verify, quote) -> None:
    print("Notarize (0.01 USDC on Base when QSTATE_WALLET_PRIVATE_KEY is set)")
    print(notarize.run(text="Q3 board minutes, final", context="minutes-2026-q3.pdf"))
    print()
    print("Verify a published sample receipt")
    with urllib.request.urlopen(SAMPLE_RECEIPT, timeout=30) as response:
        receipt = json.load(response)
    print(verify.run(receipt=receipt))
    print()
    print("Quote 0.01 ETH -> USDC on Base")
    print(
        quote.run(
            chain="base",
            sell_token="native",
            buy_token=BASE_USDC,
            sell_amount="10000000000000000",
            taker="0x1111111111111111111111111111111111111111",
        )
    )


def run_crew(notarize, verify, quote) -> None:
    agent = Agent(
        role="Records clerk",
        goal="Keep tamper-evident records and answer swap price questions",
        backstory=(
            "You notarize final documents with qstate_notarize, check receipts with "
            "qstate_verify_receipt, and price swaps with qstate_swap_quote. You never sign "
            "transactions; you hand them to the user."
        ),
        tools=[notarize, verify, quote],
        verbose=True,
    )
    task = Task(
        description=(
            "Notarize the text 'Q3 board minutes, final' with context minutes-2026-q3.pdf, "
            "then tell the user how much USDC 0.01 ETH buys on Base for wallet "
            "0x1111111111111111111111111111111111111111 and what fee the quote includes."
        ),
        expected_output="The receipt (or why it could not be issued) and the quote with its fee.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    notarize = QstateNotarizeTool()
    verify = QstateVerifyReceiptTool()
    quote = QstateSwapQuoteTool()
    direct_calls(notarize, verify, quote)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print("Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL, then run this file again.")
        return

    print()
    run_crew(notarize, verify, quote)


if __name__ == "__main__":
    main()
