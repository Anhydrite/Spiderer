"""Module de gestion de configuration."""

import argparse
from typing import Optional, List, Dict


def setup_arguments_parser():
    parser = argparse.ArgumentParser(prog="Spiderer", description="Scrap each single url without pity")
    parser.add_argument("url", help="Starting url or domain.")
    parser.add_argument(
        "-i",
        "--max-iteration",
        action="store",
        default="0",
        help="Maximum number of iterations, defaults to 0 which is unlimited.",
    )
    parser.add_argument("-v", "--verbose", help="Adds more logs", action="store_true")
    parser.add_argument(
        "-j",
        "--json",
        default="",
        nargs="?",
        action="store",
        help="Outputs the result as JSON. Also stored inside a file if the path is provided.",
    )
    parser.add_argument(
        "-ae",
        "--allowed-extensions",
        nargs="*",
        help="Removed all found urls that do not match the provided extensions.",
    )
    parser.add_argument(
        "-as",
        "--allowed-status-code",
        nargs="*",
        help="Removed all found urls that do not match the provided status codes.",
        type=int,
    )
    parser.add_argument(
        "-xe", "--excluded-extensions", nargs="*", help="Removed all found urls that match the provided extensions."
    )
    parser.add_argument(
        "-xs",
        "--excluded-status-code",
        nargs="*",
        help="Removed all found urls that match the provided status codes.",
        type=int,
    )
    parser.add_argument(
        "-re",
        "--remove-external",
        help="Removed all found urls that are not from the initial domain.",
        action="store_true",
        # default=False,
    )
    parser.add_argument("--timeout", help="Timeout for the requests.", type=int, default=60)
    parser.add_argument("--cookies", help="Cookies to send with the request.", type=str, default=r"{}")
    parser.add_argument("--data", help="Data to send with the request.", type=str, default=r"{}")
    parser.add_argument("--headers", help="Headers to send with the request.", type=str, default=r"{}")
    return parser


def parse_arguments(parser: argparse.ArgumentParser):
    args = parser.parse_args()

    target: str = args.url

    user_max_iteration: str = args.max_iteration
    if not user_max_iteration.isnumeric():
        raise ValueError(f"The maximum depth must be a number, got {user_max_iteration}")

    max_iteration: int = int(user_max_iteration)
    verbose: bool = args.verbose
    timeout: bool = args.timeout

    allowed_extensions: Optional[List[str]] = args.allowed_extensions
    allowed_status_code: Optional[List[int]] = args.allowed_status_code
    excluded_extensions: Optional[List[str]] = args.excluded_extensions
    excluded_status_code: Optional[List[int]] = args.excluded_status_code
    remove_external: bool = args.remove_external

    # Handle cookies as string
    cookies = args.cookies if args.cookies and args.cookies.strip() else None
    # Handle data and headers as strings
    data = args.data if args.data and args.data.strip() else None
    headers = args.headers if args.headers and args.headers.strip() else None

    return {
        "target": target,
        "max_iteration": max_iteration,
        "verbose": verbose,
        "timeout": timeout,
        "allowed_extensions": allowed_extensions,
        "allowed_status_code": allowed_status_code,
        "excluded_extensions": excluded_extensions,
        "excluded_status_code": excluded_status_code,
        "remove_external": remove_external,
        "cookies": cookies,
        "data": data,
        "headers": headers,
    }