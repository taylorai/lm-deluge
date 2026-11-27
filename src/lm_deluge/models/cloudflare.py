CLOUDFLARE_MODELS = {
    # --- Moonshot AI ---
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "kimi-k2.7-code-cf": {
    #         "id": "kimi-k2.7-code-cf",
    #         "name": "@cf/moonshotai/kimi-k2.7-code",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "supports_images": True,
    #         "reasoning_efforts": ["low", "medium", "high", "max"],
    #     },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "kimi-k2.6-cf": {
    #         "id": "kimi-k2.6-cf",
    #         "name": "@cf/moonshotai/kimi-k2.6",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "supports_images": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "kimi-k2.5-cf": {
    #         "id": "kimi-k2.5-cf",
    #         "name": "@cf/moonshotai/kimi-k2.5",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "supports_images": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    # --- Zhipu AI ---
    "glm-5.3-cf": {
        "id": "glm-5.3-cf",
        "name": "@cf/zai-org/glm-5.3",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "supports_json": True,
        "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "glm-5.3-flash-cf": {
    #         "id": "glm-5.3-flash-cf",
    #         "name": "@cf/zai-org/glm-5.3-flash",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "supports_images": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "glm-5.2-cf": {
    #         "id": "glm-5.2-cf",
    #         "name": "@cf/zai-org/glm-5.2",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    "glm-4.7-flash-cf": {
        "id": "glm-4.7-flash-cf",
        "name": "@cf/zai-org/glm-4.7-flash",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "supports_json": True,
        "reasoning_efforts": ["low", "medium", "high"],
    },
    # --- Qwen ---
    "qwen3.8-27b-cf": {
        "id": "qwen3.8-27b-cf",
        "name": "@cf/qwen/qwen3.8-27b",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "supports_json": True,
        "supports_images": True,
        "reasoning_efforts": ["low", "medium", "high"],
    },
    # --- DeepSeek ---
    "deepseek-v4.1-flash-1017-cf": {
        "id": "deepseek-v4.1-flash-1017-cf",
        "name": "@cf/deepseek-ai/deepseek-v4.1-flash-1017",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "input_cost": 0.30,
        "cached_input_cost": 0.006,
        "output_cost": 1.20,
        "supports_json": True,
        "supports_images": True,
        "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "deepseek-v4-pro-0813-cf": {
    #         "id": "deepseek-v4-pro-0813-cf",
    #         "name": "@cf/deepseek-ai/deepseek-v4-pro-0813",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "deepseek-v4-flash-0731-cf": {
    #         "id": "deepseek-v4-flash-0731-cf",
    #         "name": "@cf/deepseek-ai/deepseek-v4-flash-0731",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "supports_json": True,
    #         "reasoning_efforts": ["none", "low", "medium", "high", "max"],
    #     },
    # --- OpenAI open-source ---
    "gpt-oss-120b-cf": {
        "id": "gpt-oss-120b-cf",
        "name": "@cf/openai/gpt-oss-120b",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "reasoning_efforts": ["low", "medium", "high"],
    },
    # --- Meta ---
    "llama-4-scout-cf": {
        "id": "llama-4-scout-cf",
        "name": "@cf/meta/llama-4-scout-17b-16e-instruct",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "supports_images": True,
    },
    # --- Google ---
    "gemma-4-26b-cf": {
        "id": "gemma-4-26b-cf",
        "name": "@cf/google/gemma-4-26b-a4b-it",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare",
        "reasoning_efforts": ["low", "medium", "high"],
    },
    # --- NVIDIA ---
    # Retired upstream (Cloudflare 410, deprecated 2026-11-20); kept for reference.
    #     "nemotron-3-120b-cf": {
    #         "id": "nemotron-3-120b-cf",
    #         "name": "@cf/nvidia/nemotron-3-120b-a12b",
    #         "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    #         "api_key_env_var": "CLOUDFLARE_API_TOKEN",
    #         "api_spec": "cloudflare",
    #         "reasoning_efforts": ["low", "medium", "high"],
    #     },
    # --- Moondream ---
    "moondream3.1-9b-a2b-cf": {
        "id": "moondream3.1-9b-a2b-cf",
        "name": "@cf/moondream/moondream3.1-9B-A2B",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare-moondream",
        "supports_images": True,
    },
    # --- Cloudflare Clef decision models (System One API) ---
    "clef-cf": {
        "id": "clef-cf",
        "name": "@cf/cloudflare/clef",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare-clef",
        "input_cost": 0.24,
        "output_cost": 0.0,
        "supports_images": True,
    },
    "clef-omni-cf": {
        "id": "clef-omni-cf",
        "name": "@cf/cloudflare/clef-omni",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare-clef",
        "input_cost": 0.15,
        "output_cost": 0.0,
        "supports_images": True,
    },
    "clef-flash-cf": {
        "id": "clef-flash-cf",
        "name": "@cf/cloudflare/clef-flash",
        "api_base": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run",
        "api_key_env_var": "CLOUDFLARE_API_TOKEN",
        "api_spec": "cloudflare-clef",
        "input_cost": 0.038,
        "output_cost": 0.0,
        "supports_images": True,
    },
}
