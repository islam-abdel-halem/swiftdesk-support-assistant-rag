import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.rag_chain import generate_reply
from src.settings import settings


TEST_ISSUES = [
    "I cannot log in after resetting my password. The new password is still rejected.",
    "My VPN says connected but I cannot open internal company pages.",
    "The office printer is powered on but appears offline.",
    "I deleted emails but my mailbox still says it is full.",
    "Teams keeps freezing after my laptop installed updates.",
    "Please give me access to the finance shared folder.",
    "Uploading a PDF invoice to the portal gives a 500 error.",
    "I got an email from support asking for my password.",
    "My account is locked because of too many login attempts.",
    "Our license shows expired even though renewal was paid.",
]


def run_experiments() -> list[dict]:
    outputs = []
    for issue in TEST_ISSUES:
        for style in ("zero_shot", "few_shot", "reasoned"):
            result = generate_reply(issue, prompt_style=style, use_rag=(style != "zero_shot"), top_k=3)
            outputs.append(
                {
                    "customer_issue": issue,
                    "prompt_style": style,
                    "use_rag": style != "zero_shot",
                    "reply": result["reply"],
                    "retrieved_sources": result["retrieved_sources"],
                    "mock_mode": result["mock_mode"],
                }
            )
    return outputs


if __name__ == "__main__":
    settings.outputs_dir.mkdir(exist_ok=True)
    output_path = settings.outputs_dir / "baseline_outputs.json"
    output_path.write_text(json.dumps(run_experiments(), indent=2), encoding="utf-8")
    print(f"Saved baseline prompt outputs to {output_path}")
