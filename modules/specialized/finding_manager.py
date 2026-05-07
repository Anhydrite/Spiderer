"""Module de gestion des découvertes (Findings)."""

from typing import Dict, Optional, List, Tuple, Iterator, cast
from attrs import define, field
from typing import TYPE_CHECKING
import validators

from modules.specialized.url_manager import Url, MatchTypeEnum
from logger import Logger

if TYPE_CHECKING:
    pass


@define(unsafe_hash=True)
class Finding:
    raw_path: str = field(hash=True)
    url: Url = field(hash=True)
    match_type: Optional[MatchTypeEnum] = field(default=None)
    from_url: Optional[Url] = field(default=None)
    scrapped: bool = field(default=False)
    status_code: Optional[int] = field(init=False, default=None)
    context: Optional[str] = field(default=None)

    def __str__(self) -> str:
        return str(self.url)

    def __repr__(self) -> str:
        return self.__str__()

    def __eq__(self, __value: object) -> bool:
        if not isinstance(__value, Finding):
            return False

        return self.url == __value.url  # type: ignore

    def __ne__(self, __value: object) -> bool:
        if not hasattr(__value, "path"):
            return False

        return self.path != __value.path  # type: ignore


class FindingsManager:
    findings: Dict[int, Finding] = {}

    def __init__(self, reset=False) -> None:
        if not reset:
            Logger.warning(
                "FindingsManager must be called with reset=True to reinitialize all findings. Otherwise consider removing parenthese"
            )
            return

        FindingsManager.findings = {}

    @staticmethod
    def create_finding(
        raw_path: str, match_type: MatchTypeEnum, from_url: Optional[Url] = None, context: Optional[str] = None
    ) -> Optional[Finding]:
        if from_url is None and match_type != MatchTypeEnum.STARTING_URL:
            Logger.warning(
                f"Error creating {raw_path} from url is None and match type is not starting url. Finding will not be created."
            )
            return None

        if match_type == MatchTypeEnum.STARTING_URL:
            corresponding_url = FindingsManager.create_url(raw_path)
        else:
            from_url = cast(Url, from_url)
            clean_path = FindingsManager._reconstruct_and_clean_full_url(raw_path, from_url, match_type)
            corresponding_url = FindingsManager.create_url(clean_path)

        if corresponding_url is None:
            Logger.warning(f"Invalid url {raw_path} provided. Finding will not be created.")
            return None

        finding = Finding(raw_path, url=corresponding_url, match_type=match_type, from_url=from_url, context=context)

        finding_hash = hash(finding)
        if finding_hash in FindingsManager.findings:
            return None

        FindingsManager.findings[hash(finding)] = finding
        return finding

    @staticmethod
    def delete_finding(finding: Finding) -> None:
        finding_hash = hash(finding)
        if finding_hash in FindingsManager.findings:
            FindingsManager.findings.pop(finding_hash)

    @staticmethod
    def create_url(raw_path: str) -> Optional[Url]:
        if not FindingsManager.validate_url(raw_path):
            return None

        return Url(raw_path)

    @staticmethod
    def _reconstruct_and_clean_full_url(raw_path: str, from_url: Url, match_type: MatchTypeEnum) -> str:
        full_path: str = raw_path

        if from_url.domain in raw_path:
            raw_path = raw_path.split(from_url.domain)[1]

        if raw_path.startswith("./") or match_type == MatchTypeEnum.RELATIVE_URL:
            clean_raw_path: str = raw_path.split("./")[1]
            full_path = f"{from_url.base_path}/{clean_raw_path}"
        elif raw_path.startswith("/") or match_type == MatchTypeEnum.RELATIVE_URL_WITHOUT_POINT:
            full_path = f"{from_url.base_path}{raw_path}"
        elif match_type == MatchTypeEnum.WITHOUT_SLASH:
            full_path = f"{from_url.base_path}/{raw_path}"

        while full_path.endswith("//") or full_path.endswith(r"\\"):
            full_path = full_path[:-1]

        if full_path.endswith("/") and full_path[:-1] == from_url.domain:
            full_path = full_path[:-1]

        return full_path

    @staticmethod
    def validate_url(path: str) -> bool:
        path = path.strip("")

        if path == "/":
            return False

        # Allow localhost URLs
        if path.startswith("http://localhost") or path.startswith("https://localhost"):
            return True

        validated = validators.url(path)  # type: ignore
        if validated is True:
            return validated

        # Check if the path has a tld. If not, it's not a valid url
        try:
            Url._parse_tld(path)
        except ValueError:
            return False

        if "/" in path:
            split_string: List[str] = path.split("/")
            url_path: str
            if len(split_string) > 1:
                url_path = split_string[1]
            else:
                url_path = split_string[0]

            if all(char.lower() in Url.ALLOWED_URL_CHARACTERS for char in url_path.strip("/")):
                return True

        # Mystique
        if not path.startswith("/") and path:
            return FindingsManager.validate_url(f"/{path}")

        return False