"""CrewAI tools for Gnani's Prisma transcription and Timbre speech synthesis."""

from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from typing import Literal

from crewai.tools import BaseTool
from gnani.stt import GnaniSTTClient
from gnani.stt.exceptions import APIError as STTAPIError
from gnani.tts import GnaniTTSClient
from gnani.tts.exceptions import APIError as TTSAPIError
from pydantic import BaseModel, Field


NO_SPEECH = "Prisma heard no speech."


class PrismaInput(BaseModel):
    language_code: str | None = Field(
        default=None,
        description="Spoken language, e.g. hi-IN. Omit for auto-detection on "
        "Prisma v3.0 or English (en-IN) on Prisma v2.5.",
    )


class GnaniPrismaTool(BaseTool):
    name: str = "gnani_transcribe"
    description: str = (
        "Transcribe the configured local recording with Gnani Prisma. Returns the "
        "spoken words or a no-speech notice. The provider applies recording limits."
    )
    args_schema: type[BaseModel] = PrismaInput
    audio_file: Path
    model: Literal["prisma-v3.0", "prisma-v2.5"] = "prisma-v3.0"

    def _run(self, language_code: str | None = None) -> str:
        # The REST API selects Prisma v2.5 when the model field is absent.
        model = self.model if self.model == "prisma-v3.0" else None
        try:
            result = GnaniSTTClient().transcribe(
                self.audio_file,
                model=model,
                language_code=language_code or ("indic-auto" if model else "en-IN"),
            )
        except STTAPIError as exc:
            raise RuntimeError(
                f"Prisma request failed (HTTP {exc.status_code})."
            ) from None
        except Exception:
            # The SDK may propagate transport or file errors with private details.
            raise RuntimeError(
                "Prisma could not transcribe the recording. Check the file, API key and connection."
            ) from None

        if (
            not isinstance(result, dict)
            or result.get("success") is False
            or not isinstance(result.get("transcript"), str)
        ):
            raise ValueError("Prisma did not return a transcript.")
        return result["transcript"].strip() or NO_SPEECH


class TimbreInput(BaseModel):
    text: str = Field(min_length=1, max_length=2048, description="Text to read aloud.")
    language: str = Field(
        default="auto", description="Language to speak, e.g. hi-IN or auto."
    )


class GnaniTimbreTool(BaseTool):
    name: str = "gnani_synthesize"
    description: str = (
        "Read up to 2,048 characters aloud with Gnani Timbre. Returns the path "
        "of a new WAV file in the configured output directory, or a private temporary "
        "directory by default."
    )
    args_schema: type[BaseModel] = TimbreInput
    model: Literal["timbre-v3.0", "timbre-v2.5"] = "timbre-v3.0"
    voice: str | None = None
    output_dir: Path = Field(
        default_factory=lambda: Path(mkdtemp(prefix="gnani-timbre-"))
    )

    def _run(self, text: str, language: str = "auto") -> str:
        if not text.strip() or len(text) > 2048:
            raise ValueError("Timbre needs 1 to 2,048 characters of non-blank text.")
        voice = self.voice or ("Shivani" if self.model == "timbre-v3.0" else "Pranav")
        try:
            audio = GnaniTTSClient().synthesize(
                text, voice=voice, model=self.model, language=language
            )
        except TTSAPIError as exc:
            raise RuntimeError(
                f"Timbre request failed (HTTP {exc.status_code})."
            ) from None

        except Exception:
            # Do not expose SDK exceptions, which can include request details.
            raise RuntimeError(
                "Timbre could not synthesize speech. Check the inputs, API key and connection."
            ) from None

        if (
            not isinstance(audio, (bytes, bytearray))
            or audio[:4] != b"RIFF"
            or audio[8:12] != b"WAVE"
        ):
            raise ValueError("Timbre did not return WAV audio.")
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                dir=self.output_dir, prefix="timbre-", suffix=".wav", delete=False
            ) as wav:
                wav.write(audio)
            return wav.name
        except OSError:
            raise RuntimeError(
                "Timbre could not save the WAV. Check the output directory."
            ) from None
