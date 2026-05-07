"""Module de parsing HTML."""

import re
from typing import List, Tuple, Optional
import bs4
import requests

from modules.specialized.url_manager import Url, MatchTypeEnum
from modules.specialized.finding_manager import Finding, FindingsManager
from logger import Logger


class HTMLParser:
    MASTER_REGEX = r"(?P<url>(?<!<)(?P<match_type>[a-z]*\://|\./|\/)[a-zA-Z0-9][0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\.\-\_\~\!\,\+\*\:\@\/]*)"

    @staticmethod
    def parse_with_tag(response: requests.Response, source_url: Url) -> List[Finding]:
        findings: List[Finding] = []

        bs4_response = bs4.BeautifulSoup(response.text, "html.parser")
        tags = bs4_response.find_all()
        raw_links: List[Tuple[str, str]] = []

        allowed_attributes = [
            "action",
            "archive",
            "background",
            "cite",
            "classid",
            "codebase",
            "data",
            "formaction",
            "href",
            "icon",
            "longdesc",
            "manifest",
            "poster",
            "profile",
            "src",
            "usemap",
        ]
        for tag in tags:
            for attribute in allowed_attributes:
                if tag.has_attr(attribute):
                    raw_links.append((tag.name, tag[attribute]))

        for raw_link in raw_links:
            regex: re.Pattern[str] = re.compile(HTMLParser.MASTER_REGEX, re.MULTILINE)
            regexed_link: re.Match[str] | None = regex.match(raw_link[1])

            if regexed_link is None:
                Logger.debug(f"Regex could not match raw_link {raw_link[1]}")
                continue

            raw_path: str = regexed_link.group("url")
            try:
                raw_matched_type = MatchTypeEnum(regexed_link.group("match_type"))
            except ValueError:
                Logger.debug(f"Invalid match type {regexed_link.group('match_type')} for {raw_path}")
                continue

            new_finding = FindingsManager.create_finding(raw_path, raw_matched_type, from_url=source_url)

            if new_finding is None or new_finding in findings:
                Logger.debug(f"New finding {raw_path} else invalid or already in existing findings")
                continue

            findings.append(new_finding)

        return findings

    @staticmethod
    def parse_with_regex(response: requests.Response, source_url: Url) -> List[Finding]:
        regex: re.Pattern[str] = re.compile(HTMLParser.MASTER_REGEX, re.MULTILINE)
        response_text = response.text
        response_text = re.sub(r".*?(?:<!DOCTYPE).*(?:>)", "", response_text)

        findings: List[Finding] = list()

        raw_links_list = regex.finditer(response_text)

        for raw_link in raw_links_list:
            if not raw_link.group("url"):
                continue
            raw_path: str = raw_link.group("url")
            try:
                raw_matched_type: MatchTypeEnum = MatchTypeEnum(raw_link.group("match_type"))
            except ValueError:
                Logger.debug(f"Invalid match type {raw_link.group('match_type')} for {raw_path}")
                continue

            new_finding = FindingsManager.create_finding(raw_path, raw_matched_type, from_url=source_url)

            if new_finding is None or new_finding in findings:
                Logger.debug(f"New finding {raw_path} else invalid or already in existing findings")
                continue

            findings.append(new_finding)

        return findings

    @staticmethod
    def find_urls(response: requests.Response, source_url: Url) -> List[Finding]:
        findings: List[Finding] = list()
        findings.extend(HTMLParser.parse_with_tag(response, source_url))
        new_regex_findings: List[Finding] = HTMLParser.parse_with_regex(response, source_url)

        # Give priority to tag findings
        for new_regex_finding in new_regex_findings:
            if new_regex_finding in findings:
                continue
            findings.append(new_regex_finding)

        return findings