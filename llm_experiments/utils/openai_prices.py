""" OpenAI prices

Prices used by TikDollar to estimate and track the cost of OpenAI calls.

PRICES_PER_1M_TOKENS has to be updated by hand when OpenAI releases a model or changes a price:
https://openai.com/api/pricing/

The prices were copied from langchain-community 0.4.2 (MIT License, released May 2026), which is no longer maintained.
"""

__all__ = ['openai_token_cost']

# model: (input, output) in USD per 1 million tokens.
PRICES_PER_1M_TOKENS = {
    "gpt-5": (1.25, 10.0),
    "gpt-5-2025-08-07": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-5-mini-2025-08-07": (0.25, 2.0),
    "gpt-5-nano": (0.05, 0.4),
    "gpt-5-nano-2025-08-07": (0.05, 0.4),
    "gpt-5-chat-latest": (1.25, 10.0),
    "gpt-5-chat-latest-2025-08-07": (1.25, 10.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-2025-04-14": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-mini-2025-04-14": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4.1-nano-2025-04-14": (0.1, 0.4),
    "gpt-4.5-preview": (75.0, 150.0),
    "gpt-4.5-preview-2025-02-27": (75.0, 150.0),
    "o1": (15.0, 60.0),
    "o1-2024-12-17": (15.0, 60.0),
    "o1-pro": (150.0, 600.0),
    "o1-pro-2025-03-19": (150.0, 600.0),
    "o3": (2.0, 8.0),
    "o3-2025-04-16": (2.0, 8.0),
    "o4-mini": (1.1, 4.4),
    "o4-mini-2025-04-16": (1.1, 4.4),
    "o3-mini": (1.1, 4.4),
    "o3-mini-2025-01-31": (1.1, 4.4),
    "o1-mini": (1.1, 4.4),
    "o1-mini-2024-09-12": (1.1, 4.4),
    "o1-preview": (15.0, 60.0),
    "o1-preview-2024-09-12": (15.0, 60.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-2024-05-13": (5.0, 15.0),
    "gpt-4o-2024-08-06": (2.5, 10.0),
    "gpt-4o-2024-11-20": (2.5, 10.0),
    "gpt-4o-audio-preview": (2.5, 10.0),
    "gpt-4o-audio-preview-2024-12-17": (2.5, 10.0),
    "gpt-4o-audio-preview-2024-10-01": (2.5, 10.0),
    "gpt-4o-realtime-preview": (5.0, 20.0),
    "gpt-4o-realtime-preview-2024-12-17": (5.0, 20.0),
    "gpt-4o-realtime-preview-2024-10-01": (5.0, 20.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4o-mini-2024-07-18": (0.15, 0.6),
    "gpt-4o-mini-audio-preview": (0.15, 0.6),
    "gpt-4o-mini-audio-preview-2024-12-17": (0.15, 0.6),
    "gpt-4o-mini-realtime-preview": (0.6, 2.4),
    "gpt-4o-mini-realtime-preview-2024-12-17": (0.6, 2.4),
    "gpt-4o-mini-search-preview": (0.15, 0.6),
    "gpt-4o-mini-search-preview-2025-03-11": (0.15, 0.6),
    "gpt-4o-search-preview": (2.5, 10.0),
    "gpt-4o-search-preview-2025-03-11": (2.5, 10.0),
    "computer-use-preview": (3.0, 12.0),
    "computer-use-preview-2025-03-11": (3.0, 12.0),
    "gpt-4": (30.0, 60.0),
    "gpt-4-0314": (30.0, 60.0),
    "gpt-4-0613": (30.0, 60.0),
    "gpt-4-32k": (60.0, 120.0),
    "gpt-4-32k-0314": (60.0, 120.0),
    "gpt-4-32k-0613": (60.0, 120.0),
    "gpt-4-vision-preview": (10.0, 30.0),
    "gpt-4-1106-preview": (10.0, 30.0),
    "gpt-4-0125-preview": (10.0, 30.0),
    "gpt-4-turbo-preview": (10.0, 30.0),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4-turbo-2024-04-09": (10.0, 30.0),
    "gpt-3.5-turbo": (1.5, 2.0),
    "gpt-3.5-turbo-0125": (0.5, 1.5),
    "gpt-3.5-turbo-0301": (1.5, 2.0),
    "gpt-3.5-turbo-0613": (1.5, 2.0),
    "gpt-3.5-turbo-1106": (1.0, 2.0),
    "gpt-3.5-turbo-instruct": (1.5, 2.0),
    "gpt-3.5-turbo-16k": (3.0, 4.0),
    "gpt-3.5-turbo-16k-0613": (3.0, 4.0),
    "gpt-35-turbo": (1.5, 2.0),
    "gpt-35-turbo-0125": (0.5, 1.5),
    "gpt-35-turbo-0301": (2.0, 2.0),
    "gpt-35-turbo-0613": (1.5, 2.0),
    "gpt-35-turbo-instruct": (1.5, 2.0),
    "gpt-35-turbo-16k": (3.0, 4.0),
    "gpt-35-turbo-16k-0613": (3.0, 4.0),
    "text-ada-001": (0.4, 0.4),
    "ada": (0.4, 0.4),
    "text-babbage-001": (0.5, 0.5),
    "babbage": (0.5, 0.5),
    "text-curie-001": (2.0, 2.0),
    "curie": (2.0, 2.0),
    "text-davinci-003": (20.0, 20.0),
    "text-davinci-002": (20.0, 20.0),
    "code-davinci-002": (20.0, 20.0),
    "babbage-002-finetuned": (1.6, 1.6),
    "davinci-002-finetuned": (12.0, 12.0),
    "gpt-3.5-turbo-0613-finetuned": (3.0, 6.0),
    "gpt-3.5-turbo-1106-finetuned": (3.0, 6.0),
    "gpt-3.5-turbo-0125-finetuned": (3.0, 6.0),
    "gpt-4o-mini-2024-07-18-finetuned": (0.3, 1.2),
    "babbage-002-azure-finetuned": (0.4, 0.4),
    "davinci-002-azure-finetuned": (2.0, 2.0),
    "gpt-35-turbo-0613-azure-finetuned": (1.5, 2.0),
    "ada-finetuned-legacy": (1.6, 1.6),
    "babbage-finetuned-legacy": (2.4, 2.4),
    "curie-finetuned-legacy": (12.0, 12.0),
    "davinci-finetuned-legacy": (120.0, 120.0),
}


def _price_key(model_name: str) -> str:
    """ Maps a model name to its key in the price table. Fine-tuned models are priced by their base model."""
    name = model_name.lower()
    if ".ft-" in name:  # Azure, e.g. gpt-35-turbo-0613.ft-abc
        return name.split(".ft-")[0] + "-azure-finetuned"
    if ":ft-" in name:  # legacy, e.g. curie:ft-org-2023
        return name.split(":")[0] + "-finetuned-legacy"
    if "ft:" in name:  # e.g. ft:gpt-3.5-turbo-0613:org::id
        return name.split(":")[1] + "-finetuned"
    return name


def openai_token_cost(model_name: str, num_input_tokens: int = 0, num_output_tokens: int = 0) -> float:
    """
    Cost in USD of the input and output tokens for an OpenAI model.
    :raises ValueError: if the model is not in the price table.
    """
    key = _price_key(model_name)
    if key not in PRICES_PER_1M_TOKENS:
        raise ValueError(f"No price for OpenAI model: {key}. Add it to PRICES_PER_1M_TOKENS in {__name__}. "
                         f"Known models are: {', '.join(PRICES_PER_1M_TOKENS)}")
    input_price, output_price = PRICES_PER_1M_TOKENS[key]
    return (input_price * num_input_tokens + output_price * num_output_tokens) / 1_000_000
