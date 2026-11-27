import json
import re


JSON_FENCE = re.compile(r'```json\b\s*', re.IGNORECASE)


def parse_gemma_response(model_response: str, logger) -> str:
    try:
        result = json.loads(model_response)
    except json.JSONDecodeError:
        # raw_decode handles a fence inside the translated text as part of the JSON.
        fence = JSON_FENCE.search(model_response)
        if fence is None:
            result = None
        else:
            try:
                result, _ = json.JSONDecoder().raw_decode(model_response[fence.end():])
            except json.JSONDecodeError:
                result = None

    if isinstance(result, dict) and isinstance(result.get('translation'), str):
        logger.info('Model recognized source language: %s', result.get('source_language', 'N/A'))
        logger.info('Model recognized target language: %s', result.get('target_language', 'N/A'))
        return result['translation']

    logger.warning('Unable to parse the model response: %s', model_response)
    return 'Translation failed'
