"""Module de gestion des URLs."""

import string
import re
from enum import Enum
from typing import Any, Optional
from attrs import define, field


class MatchTypeEnum(Enum):
    HTTP = "http"
    SCHEME_SEPARATOR = "://"
    RELATIVE_URL = "./"
    RELATIVE_URL_WITHOUT_POINT = "/"
    WITHOUT_SLASH = ""
    STARTING_URL = "starting_url"

    @classmethod
    def _missing_(cls, value: object) -> Any:
        if str(value).startswith("http"):
            return MatchTypeEnum.HTTP

        if value is None:
            return MatchTypeEnum.WITHOUT_SLASH

        return super()._missing_(value)


@define(unsafe_hash=True)
class Url:
    ALLOWED_URL_CHARACTERS = string.ascii_lowercase + string.digits + "-" + "_" + "." + "~" + "%"

    path: str = field(hash=True)
    base_path: str = field(init=False)
    domain: str = field(init=False)
    protocol: Optional[str] = field(init=False)
    tld: str = field(init=False)
    extension: Optional[str] = field(init=False, default=None)

    def __attrs_post_init__(self):
        self.path = Url._clean_path_from_parameters(self.path)
        self.tld = Url._parse_tld(self.path)
        self.base_path = Url._parse_base_path(self.path, self.tld)
        self.extension = Url._parse_extension(self.path, self.base_path)

        self.domain = Url._parse_domain(self.base_path)
        self.protocol = Url.parse_protocol(self.path)
        self.tld = self._parse_tld(self.path)

    @staticmethod
    def _parse_extension(path: str, base_path: str) -> Optional[str]:
        draft_path = path.replace(base_path, "")
        draft_path = draft_path.split("/")[-1]
        if "." not in draft_path:
            return None

        return draft_path.split(".")[-1]

    @staticmethod
    def _parse_tld(path: str) -> str:
        if "//" not in path:
            raise ValueError(f"Could not guess the TLD of {path}")

        cleaned_string = "".join(path.split("//")[1])
        if "/" in cleaned_string:
            cleaned_string = "".join(cleaned_string).split("/")[0]

        # Handle localhost case
        if cleaned_string.startswith("localhost"):
            return "local"

        if "." not in cleaned_string:
            raise ValueError(f"Could not guess the TLD of {path}, cleaned string {cleaned_string}")

        tld: str = cleaned_string.split(".")[-1]
        return tld

    @staticmethod
    def _clean_path_from_parameters(path: str) -> str:
        clean_path: str = path.split("?")[0]
        return clean_path

    @staticmethod
    def _parse_base_path(path: str, tld: str) -> str:
        base_url_array = path.partition(tld)
        if len(base_url_array) > 2:
            base_url_array = base_url_array[:2]

        base_url: str = "".join(base_url_array)
        return base_url

    @staticmethod
    def _parse_domain(base_url: str) -> str:
        domain: str = base_url.split("://")[1]

        domain_regex: re.Pattern[str] = re.compile(r"[a-z\.]*")
        domain = domain_regex.match(domain).string  # type: ignore
        return domain

    @staticmethod
    def parse_protocol(path: str) -> Optional[str]:
        if "://" not in path:
            return None
        protocol: str = path.split("://")[0]
        if not protocol:
            return None
        return protocol

    def __str__(self) -> str:
        return self.path

    def __repr__(self) -> str:
        return self.__str__()