from typing import Iterable


SUPPORTED_STYLES = ("zero_shot", "few_shot", "reasoned")


def format_context(examples: Iterable[dict]) -> str:
    blocks = []
    for index, item in enumerate(examples, start=1):
        issue = item.get("customer_issue", "").strip()
        reply = item.get("reference_reply", "").strip()
        blocks.append(f"Example {index}\nCustomer issue: {issue}\nApproved reply: {reply}")
    return "\n\n".join(blocks) if blocks else "No retrieved examples were provided."


def build_prompt(customer_issue: str, prompt_style: str, retrieved_examples: list[dict] | None = None) -> str:
    if prompt_style not in SUPPORTED_STYLES:
        raise ValueError(f"Unsupported prompt style: {prompt_style}")

    context = format_context(retrieved_examples or [])
    base_rules = (
        "You are SwiftDesk's IT support drafting assistant. "
        "Write a short, polite, practical support reply for a human agent to review. "
        "Do not ask for passwords, one-time codes, full payment card numbers, or government IDs. "
        "Escalate security incidents, suspected compromise, data loss, and billing disputes that need verification. "
        "Do not claim that an action has already been completed unless the customer said so."
    )

    if prompt_style == "zero_shot":
        return f"{base_rules}\n\nCustomer issue:\n{customer_issue}\n\nDraft reply:"

    if prompt_style == "few_shot":
        return (
            f"{base_rules}\n\nUse these approved examples as style and policy guidance:\n{context}\n\n"
            f"New customer issue:\n{customer_issue}\n\nDraft reply:"
        )

    return (
        f"{base_rules}\n\nUse these retrieved examples as guidance:\n{context}\n\n"
        "Think briefly about the likely support category and risk level, but only output the final customer-facing reply. "
        "The reply should acknowledge the issue, give safe next steps, and mention escalation when needed.\n\n"
        f"Customer issue:\n{customer_issue}\n\nDraft reply:"
    )
