"""Custom application errors and FastAPI exception handlers."""
from typing import Any
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class AppError(Exception):
    """Base class for application errors with code and status code."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class InvalidImageError(AppError):
    def __init__(self, message: str = "Invalid or unsupported image file") -> None:
        super().__init__(code="INVALID_IMAGE", message=message, status_code=400)


class FileTooLargeError(AppError):
    def __init__(self, message: str = "File size exceeds upload limit") -> None:
        super().__init__(code="FILE_TOO_LARGE", message=message, status_code=413)


class ModelUnavailableError(AppError):
    def __init__(self, message: str = "Requested model is not loaded or available") -> None:
        super().__init__(code="MODEL_UNAVAILABLE", message=message, status_code=503)


class BadRequestError(AppError):
    def __init__(self, message: str = "Bad request") -> None:
        super().__init__(code="BAD_REQUEST", message=message, status_code=400)


class InternalServerError(AppError):
    def __init__(self, message: str = "Internal server error") -> None:
        super().__init__(code="INTERNAL", message=message, status_code=500)


def create_error_response(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def register_error_handlers(app: FastAPI) -> None:
    """Register uniform error response handlers on the FastAPI application."""

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return create_error_response(exc.code, exc.message, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Convert 422 to 400 BAD_REQUEST per contract
        err_details: list[str] = []
        for err in exc.errors():
            loc = " -> ".join(str(item) for item in err.get("loc", []) if item != "body")
            msg = err.get("msg", "invalid")
            err_details.append(f"{loc}: {msg}" if loc else msg)
        msg_str = "; ".join(err_details) if err_details else "Invalid request data"
        return create_error_response("BAD_REQUEST", msg_str, 400)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code_map = {
            400: "BAD_REQUEST",
            404: "BAD_REQUEST",
            413: "FILE_TOO_LARGE",
            422: "BAD_REQUEST",
            503: "MODEL_UNAVAILABLE",
            500: "INTERNAL",
        }
        code = code_map.get(exc.status_code, "BAD_REQUEST" if exc.status_code < 500 else "INTERNAL")
        return create_error_response(code, str(exc.detail), exc.status_code)

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        return create_error_response("INTERNAL", "Internal server error", 500)
