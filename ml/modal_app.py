"""Modal deployment entrypoint for the Fitfolio ML FastAPI service."""

import os
import modal

app = modal.App("fitfolio-ml")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "PYTHONPATH": "/root/app",
            "FITFOLIO_MOCK": "false",
            "FITFOLIO_PRELOAD": "true",
            "FITFOLIO_DEVICE": "auto",
        }
    )
    .add_local_dir(
        ".",
        remote_path="/root/app",
        ignore=[
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            ".pytest_cache",
            "*.pyc",
        ],
    )
)


@app.function(
    image=image,
    memory=4096,
    timeout=300,
    secrets=[modal.Secret.from_name("fitfolio-ml-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    """Create and return the FastAPI ASGI app inside the Modal container."""
    os.chdir("/root/app")
    from service.main import create_app

    return create_app()
