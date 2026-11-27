GOOGLE_MODELS = {
    #   .oooooo.                                   oooo                  .o.       ooooo
    #  d8P'  `Y8b                                  `888                 .888.      `888'
    # 888            .ooooo.   .ooooo.   .oooooooo  888   .ooooo.      .8"888.      888
    # 888           d88' `88b d88' `88b 888' `88b   888  d88' `88b    .8' `888.     888
    # 888     ooooo 888   888 888   888 888   888   888  888ooo888   .88ooo8888.    888
    # `88.    .88'  888   888 888   888 `88bod8P'   888  888    .o  .8'     `888.   888
    #  `Y8bood8P'   `Y8bod8P' `Y8bod8P' `8oooooo.  o888o `Y8bod8P' o88o     o8888o o888o
    #                                   d"     YD
    #                                   "Y88888P'
    # Native Gemini API versions with file support
    "gemini-2.5-pro": {
        "id": "gemini-2.5-pro",
        "name": "gemini-2.5-pro",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 1.25,
        "cached_input_cost": 0.125,
        "output_cost": 10.0,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    "gemini-2.5-flash": {
        "id": "gemini-2.5-flash",
        "name": "gemini-2.5-flash",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.3,
        "cached_input_cost": 0.03,
        "output_cost": 2.5,
        "reasoning_efforts": ["none", "minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    "gemini-2.5-flash-lite": {
        "id": "gemini-2.5-flash-lite",
        "name": "gemini-2.5-flash-lite",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.1,
        "cached_input_cost": 0.01,
        "output_cost": 0.4,
        "reasoning_efforts": ["none", "minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    # Gemini 3 models - advanced reasoning with thought signatures
    "gemini-3.5-flash": {
        "id": "gemini-3.5-flash",
        "name": "gemini-3.5-flash",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 1.5,
        "cached_input_cost": 0.15,
        "output_cost": 9.0,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    "gemini-3.5-flash-lite": {
        "id": "gemini-3.5-flash-lite",
        "name": "gemini-3.5-flash-lite",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.3,
        "cached_input_cost": 0.03,
        "output_cost": 2.5,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    **{
        model_name: {
            "id": model_name,
            "name": model_name,
            "api_base": "https://generativelanguage.googleapis.com/v1beta",
            "api_key_env_var": "GEMINI_API_KEY",
            "supports_json": True,
            "supports_logprobs": False,
            "api_spec": "gemini",
            "input_cost": 0.75,
            "cached_input_cost": 0.075,
            "output_cost": 3.75,
            "reasoning_efforts": (
                ["minimal"] if model_name == "gemini-3.6-flash" else []
            )
            + ["low", "medium", "high"],
            "supports_images": True,
            "omit_default_sampling_params": True,
        }
        for model_name in (
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
        )
    },
    # Gemini 4 Neon: flat pricing across the 1M context window; implicit
    # caching only (explicit caching is not supported). Same thinking levels
    # as Hydrogen (low, medium, high, xhigh; defaults to high).
    "gemini-4-neon": {
        "id": "gemini-4-neon",
        "name": "gemini-4-neon",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 3.0,
        "cached_input_cost": 0.15,
        "output_cost": 15.0,
        "reasoning_efforts": ["low", "medium", "high", "xhigh"],
        "supports_images": True,
        "omit_default_sampling_params": True,
    },
    # Gemini 4 Hydrogen: flat pricing across the 1M context window; implicit
    # caching only (explicit caching is not supported).
    "gemini-4-hydrogen": {
        "id": "gemini-4-hydrogen",
        "name": "gemini-4-hydrogen",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 1.5,
        "cached_input_cost": 0.075,
        "output_cost": 7.5,
        "reasoning_efforts": ["low", "medium", "high", "xhigh"],
        "supports_images": True,
        "omit_default_sampling_params": True,
    },
    # Gemini 4 Carbon and Argon share launch pricing through 2026-11-30;
    # standard pricing after that is $4/$20 per million with cached input at
    # $0.20.
    **{
        model_name: {
            "id": model_name,
            "name": model_name,
            "api_base": "https://generativelanguage.googleapis.com/v1beta",
            "api_key_env_var": "GEMINI_API_KEY",
            "supports_json": True,
            "supports_logprobs": False,
            "api_spec": "gemini",
            "input_cost": 2.0,
            "cached_input_cost": 0.1,
            "output_cost": 10.0,
            "reasoning_efforts": ["low", "medium", "high"],
            "supports_images": True,
            "omit_default_sampling_params": True,
        }
        for model_name in (
            "gemini-4-carbon",
            "gemini-4-argon",
        )
    },
    "gemini-3.1-pro-preview": {
        "id": "gemini-3.1-pro-preview",
        "name": "gemini-3.1-pro-preview",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 2.0,  # <200k tokens
        "cached_input_cost": 0.2,  # <200k tokens
        "output_cost": 12.0,  # <200k tokens
        # Note: >200k tokens pricing is $4/$18 per million
        "reasoning_efforts": ["low", "medium", "high"],
        "supports_images": True,
    },
    "gemini-3-flash-preview": {
        "id": "gemini-3-flash-preview",
        "name": "gemini-3-flash-preview",
        "api_base": "https://generativelanguage.googleapis.com/v1alpha",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.5,
        "cached_input_cost": 0.05,
        "output_cost": 3.0,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    # Gemini 3.1 Flash Lite
    "gemini-3.1-flash-lite": {
        "id": "gemini-3.1-flash-lite",
        "name": "gemini-3.1-flash-lite",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.25,
        "cached_input_cost": 0.025,
        "output_cost": 1.5,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    "gemini-3.1-flash-lite-preview": {
        "id": "gemini-3.1-flash-lite-preview",
        "name": "gemini-3.1-flash-lite-preview",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 0.25,
        "cached_input_cost": 0.025,
        "output_cost": 1.5,
        "reasoning_efforts": ["minimal", "low", "medium", "high"],
        "supports_images": True,
    },
    # Gemini 2.5 Computer Use model
    "gemini-2.5-computer-use": {
        "id": "gemini-2.5-computer-use",
        "name": "gemini-2.5-computer-use-preview-10-2025",
        "api_base": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env_var": "GEMINI_API_KEY",
        "supports_json": True,
        "supports_logprobs": False,
        "api_spec": "gemini",
        "input_cost": 1.25,  # same as gemini-2.5-pro for now
        "cached_input_cost": 0.31,
        "output_cost": 10.0,
        "reasoning_efforts": ["none", "minimal", "low", "medium", "high"],
        "supports_images": True,
    },
}

# Models confirmed to answer on Vertex (global endpoint) with an API key, 2026-10-02.
# Not every model is served from every location: e.g. the "us" multi-region
# endpoint lacks gemini-2.5-*, gemini-3-flash-preview, and gemini-3.1-pro-preview.
# gemini-4-argon answers on the "us" and "eu" endpoints but returns 404 on
# "global" as of 2026-10-13, even though Google's docs list it there.
# gemini-4-carbon behaves the same way as of 2026-11-10, gemini-4-hydrogen
# as of 2026-11-13, and gemini-4-neon as of 2026-11-18.
VERTEX_GEMINI_MODELS = (
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
)

GOOGLE_MODELS.update(
    {
        f"{model_id}-vertex": {
            **GOOGLE_MODELS[model_id],
            "id": f"{model_id}-vertex",
            "api_base": "https://aiplatform.googleapis.com/v1beta1",
            "api_key_env_var": "VERTEX_API_KEY",
            "api_spec": "vertex",
        }
        for model_id in VERTEX_GEMINI_MODELS
    }
)
