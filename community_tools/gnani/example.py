"""Set GNANI_API_KEY to a Gnani key with access to speech and Evon.

Run inside this folder with a short recording:

    pip install -r requirements.txt
    python example.py question.wav
    python example.py question.wav --stt-model prisma-v2.5 --tts-model timbre-v2.5 --language hi-IN

The example sends your recording to Prisma, answers it with Evon v3.5 and
saves the spoken reply in a private temporary directory unless --output-dir
is provided. The provider applies recording limits. Add --agent to also run
a CrewAI agent with the same tools. Both workflows make billable API calls.
"""

import argparse
import os
from pathlib import Path

from crewai import LLM, Agent
from openai import APIError, APIStatusError
from tool import NO_SPEECH, GnaniPrismaTool, GnaniTimbreTool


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
        instruction + f'. If the tool returns "{NO_SPEECH}", return that notice '
        "without synthesizing anything. Otherwise answer in one short sentence in "
        "the speaker's language, synthesize the answer, and return only the WAV path."
    )
    if result.raw.strip() == NO_SPEECH:
        print(NO_SPEECH, "No reply was generated.")
        return
    output = Path(result.raw.strip())
    if (
        output.parent.resolve() != tts.output_dir.resolve()
        or output.suffix != ".wav"
        or not output.is_file()
    ):
        raise RuntimeError("The agent did not return a spoken reply.")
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="WAV output directory (default: private temp directory).",
    )
    parser.add_argument(
        "--agent", action="store_true", help="Also run the agent example."
    )
    args = parser.parse_args()
    if not (api_key := os.environ.get("GNANI_API_KEY")):
        parser.exit(1, "Set GNANI_API_KEY before running this example.\n")

    stt = GnaniPrismaTool(audio_file=args.recording, model=args.stt_model)
    tts_options = {"output_dir": args.output_dir} if args.output_dir is not None else {}
    try:
        tts = GnaniTimbreTool(
            model=args.tts_model, result_as_answer=True, **tts_options
        )
    except OSError:
        parser.exit(1, "Could not create the temporary WAV output directory.\n")
    llm = LLM(
        model="evon-v3.5",
        provider="openai",
        base_url="https://api.vachana.ai/v1",
        api_key=api_key,
        # Pass Evon's setting explicitly; CrewAI omits reasoning_effort for this model.
        extra_body={"enable_thinking": False},
        max_tokens=768,
    )

    try:
        transcript = stt.run(language_code=args.language)
        if transcript == NO_SPEECH:
            print(NO_SPEECH, "No reply was generated.")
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
            f"Evon request failed (HTTP {exc.status_code}).\n",
        )
    except APIError:
        parser.exit(1, "Evon request failed. Check the API key and connection.\n")
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
