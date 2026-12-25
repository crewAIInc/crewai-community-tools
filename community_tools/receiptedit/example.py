"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

ReceiptEdit is a free receipt maker and invoice generator: https://receiptedit.com/receipt-maker

Environment variables:
    RECEIPTEDIT_API_KEY  optional. Only the receipt and invoice tools need it.
                         Get a free key at https://receiptedit.com/account/developer
    OPENAI_API_KEY or MODEL  optional, only to kick off the crew.

The sales tax and VAT lookups are free and need no key.
"""

import json
import os

from crewai import Agent, Crew, Process, Task
from tool import (
    ReceiptEditCreateInvoiceTool,
    ReceiptEditCreateReceiptTool,
    ReceiptEditSalesTaxTool,
    ReceiptEditVATRateTool,
)


def show(label: str, text: str) -> None:
    print(f"Direct call: {label}")
    try:
        print(json.dumps(json.loads(text), indent=2)[:600])
    except ValueError:
        print(text)
    print()


def direct_call(
    sales_tax: ReceiptEditSalesTaxTool,
    vat_rate: ReceiptEditVATRateTool,
    receipt: ReceiptEditCreateReceiptTool,
) -> None:
    show("sales tax for ZIP 78701", sales_tax.run(zip_code="78701"))
    show("sales tax for Texas", sales_tax.run(state="TX"))
    show("VAT in Germany", vat_rate.run(country="DE"))
    if not os.environ.get("RECEIPTEDIT_API_KEY"):
        print("Set RECEIPTEDIT_API_KEY to also make a receipt.")
        print()
        return
    show(
        "receipt link",
        receipt.run(
            seller={"name": "Elm Street Bakehouse", "address": "5 Elm Street\nAustin, TX 78701"},
            items=[{"description": "Sourdough loaf", "quantity": 2, "unit_price": 6.5}],
            tax_rate=8.25,
            payment_method="Card",
        ),
    )


def run_crew(tools: list) -> None:
    agent = Agent(
        role="Bookkeeping assistant",
        goal="Make correct receipts and invoices with the right local tax",
        backstory=(
            "You look up the sales tax or VAT rate with the ReceiptEdit tools before "
            "you make a receipt or invoice, and you give the customer the download link."
        ),
        tools=tools,
        verbose=True,
    )
    task = Task(
        description=(
            "Elm Street Bakehouse in Austin, TX 78701 sold 2 sourdough loaves at $6.50 "
            "each, paid by card. Find the sales tax rate for that ZIP code, then make a receipt."
        ),
        expected_output="The tax rate used, the receipt total and the download link.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    sales_tax = ReceiptEditSalesTaxTool()
    vat_rate = ReceiptEditVATRateTool()
    receipt = ReceiptEditCreateReceiptTool()
    invoice = ReceiptEditCreateInvoiceTool()
    direct_call(sales_tax, vat_rate, receipt)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    run_crew([sales_tax, vat_rate, receipt, invoice])


if __name__ == "__main__":
    main()
