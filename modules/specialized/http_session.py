"""Module de gestion de session HTTP."""

import requests
import urllib3
from typing import Optional, Dict, List
from modules.specialized.finding_manager import Finding
from modules.specialized.html_parser import HTMLParser
from logger import Logger

# Disable insecure request warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class HTTPSession:
    def __init__(self, timeout: int = 60) -> None:
        self.session: requests.Session = requests.Session()
        self.timeout: int = timeout

    def parse(self, scrapped_finding: Finding) -> List[Finding]:
        Logger.info(f"Parsing: {scrapped_finding}")
        try:
            try:
                response: requests.Response = self.session.get(
                    scrapped_finding.url.path,
                    verify=False,
                    timeout=self.timeout,
                    allow_redirects=True,
                )
            except Exception as e:
                Logger.error(f"Error in session.get: {e}")
                raise
        except Exception as e:
            Logger.error(f"The target is not accessible: {e}")
            return []

        scrapped_finding.status_code = response.status_code

        # Filters image, weird files
        if response.apparent_encoding is None:
            Logger.debug("Apparent encoding is None, which means the the content will certainly be encoded. Skipping.")
            return []

        if response.status_code != 200:
            Logger.warning(f"Status code {response.status_code} for {scrapped_finding.url}")

        urls: List[Finding] = HTMLParser.find_urls(response, scrapped_finding.url)
        return list(urls)