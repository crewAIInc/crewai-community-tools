"""Set GNANI_API_KEY to a Gnani key with access to speech and Evon.

Run inside this folder with a recording of up to 30 seconds:

    pip install -r requirements.txt
    python example.py question.wav
    python example.py question.wav --stt-model prisma-v2.5 --tts-model timbre-v2.5 --language hi-IN

The example sends your recording to Prisma, answers it with Evon v3.5 and
saves the spoken reply in the current directory. Add --agent to also run a
CrewAI agent with the same tools. Both workflows make billable API calls.
"""

import argparse
import os
from pathlib import Path

from crewai import LLM, Agent
from gnani.stt.exceptions import GnaniSTTError
from gnani.tts.exceptions import GnaniTTSError
from openai import APIStatusError
from tool import GnaniPrismaTool, GnaniTimbreTool


def run_agent(
    llm: LLM, stt: GnaniPrismaTool, tts: GnaniTimbreTool, language: str | None
) -> None:
    agent = Agent(
        role="Voice assistant",
        goal="Answer the speaker in their language and provide a spoken reply.",
        backstory="You use Prisma to hear a question and Timbre to voice your answer.",
        llm=llm,
        tools=[stt, tts],
        max_iter=5,
    )
    instruction = "Transcribe the configured recording"
    if language:
        instruction += f" with language_code={language}"
    result = agent.kickoff(
        instruction + ". Answer in one short sentence in the speaker's language, "
        "synthesize your answer, and return only the WAV path from the tool."
    )
    output = Path(result.raw.strip())
    if (
        output.parent.resolve() != tts.output_dir.resolve()
        or output.suffix != ".wav"
        or not output.is_file()
    ):
        raise RuntimeError(f"The agent did not return a spoken reply: {result.raw}")
    print("Agent:", output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a short recording with Gnani.")
    parser.add_argument("recording", type=Path)
    parser.add_argument(
        "--stt-model", choices=("prisma-v3.0", "prisma-v2.5"), default="prisma-v3.0"
    )
    parser.add_argument(
        "--tts-model", choices=("timbre-v3.0", "timbre-v2.5"), default="timbre-v3.0"
    )
    parser.add_argument("--language", help="Spoken language, e.g. hi-IN or en-IN.")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--agent", action="store_true", help="Also run the agent example."
    )
    args = parser.parse_args()
    if not (api_key := os.environ.get("GNANI_API_KEY")):
        parser.exit(1, "Set GNANI_API_KEY before running this example.\n")

    stt = GnaniPrismaTool(audio_file=args.recording, model=args.stt_model)
    tts = GnaniTimbreTool(
        output_dir=args.output_dir, model=args.tts_model, result_as_answer=True
    )
    llm = LLM(
        model="evon-v3.5",
        provider="openai",
        base_url="https://api.vachana.ai/v1",
        api_key=api_key,
        reasoning_effort="none",
        max_tokens=256,
    )

    try:
        transcript = stt.run(language_code=args.language)
        if not transcript.strip():
            print("Prisma heard no speech. No reply was generated.")
            return
        print("Transcript:", transcript)
        reply = llm.call(
            [
                {
                    "role": "system",
                    "content": "Answer in one short sentence in the speaker's language.",
                },
                {"role": "user", "content": transcript},
            ]
        )
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Evon returned no spoken reply.")
        print("Evon:", reply)
        print("Spoken reply:", tts.run(text=reply))

        if args.agent:
            run_agent(llm, stt, tts, args.language)
    except APIStatusError as exc:
        parser.exit(
            1,
            f"Evon request failed (HTTP {exc.status_code}, {exc.code or 'API error'}).\n",
        )
    except (GnaniSTTError, GnaniTTSError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
