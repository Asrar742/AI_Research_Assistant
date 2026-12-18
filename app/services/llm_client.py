from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def get_llm(settings: Settings, provider_override: str | None = None) -> BaseChatModel:
    """Create a provider-agnostic LangChain chat model (Gemini or OpenAI)."""
    provider = (provider_override or settings.LLM_PROVIDER).strip().lower()

    if provider == "gemini":
        if not settings.GEMINI_API_KEY.strip():
            raise ValueError(
                "GEMINI_API_KEY is missing. Set it in your .env file to use Gemini."
            )
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=settings.LLM_TEMPERATURE,
            max_retries=2,
        )

    if provider == "openai":
        if not settings.OPENAI_API_KEY.strip():
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in your .env file to use OpenAI."
            )
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=settings.LLM_TEMPERATURE,
            max_retries=2,
        )

    raise ValueError(
        f"Unsupported LLM provider '{provider}'. Supported providers: ['gemini', 'openai']."
    )
