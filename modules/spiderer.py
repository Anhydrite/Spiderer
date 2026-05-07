"""Module principal de Spiderer."""

import time
import json
from attrs import asdict
from typing import List, Optional, Dict

from modules.specialized.url_manager import Url, MatchTypeEnum
from modules.specialized.finding_manager import Finding, FindingsManager
from modules.specialized.filter_manager import FilterManager
from modules.specialized.http_session import HTTPSession
from modules.generic.config_manager import parse_arguments, setup_arguments_parser
from logger import Logger


class ScrapResult:
    scrapped_links: List[Finding]
    not_scrapped_links: List[Finding]
    iteration_count: int
    start_timestamp: float
    end_timestamp: float
    duration: float

    def __init__(
        self,
        scrapped_links: List[Finding],
        not_scrapped_links: List[Finding],
        iteration_count: int,
        start_timestamp: float,
        end_timestamp: float,
        duration: float,
    ) -> None:
        self.scrapped_links = scrapped_links
        self.not_scrapped_links = not_scrapped_links
        self.iteration_count = iteration_count
        self.start_timestamp = start_timestamp
        self.end_timestamp = end_timestamp
        self.duration = duration

    @property
    def links_count(self) -> int:
        return len(self.scrapped_links) + len(self.not_scrapped_links)


class Spiderer:
    def __init__(
        self,
        website_url: str,
        max_iteration: int = 0,
        verbose: bool = False,
        timeout: int = 60,
        allowed_extensions: Optional[List[str]] = None,
        allowed_status_code: Optional[List[int]] = None,
        excluded_extensions: Optional[List[str]] = None,
        excluded_status_code: Optional[List[int]] = None,
        remove_external: bool = False,
        cookies: Optional[str] = None,
        data: Optional[str] = None,
        headers: Optional[str] = None,
    ) -> None:
        temp_protocol = Url.parse_protocol(website_url)
        if not temp_protocol:
            website_url = f"https://{website_url}"
            Logger.warning(f"No scheme/protocol provided, defaulting to {website_url}")

        initial_link = FindingsManager.create_finding(website_url, match_type=MatchTypeEnum.STARTING_URL)
        if initial_link is None:
            Logger.error(f"Could not create initial link from {website_url}")
            raise ValueError(f"Could not create initial link from {website_url}")

        self.initial_link: Finding = initial_link
        self.http_session: HTTPSession = HTTPSession(timeout)
        self.maximum_iteration: int = max_iteration
        self.verbose: bool = verbose
        if self.verbose:
            Logger.add_verbose()

        self.filter_manager = FilterManager(
            allowed_extensions=allowed_extensions,
            allowed_status_code=allowed_status_code,
            excluded_extensions=excluded_extensions,
            excluded_status_code=excluded_status_code,
            remove_external=remove_external,
            initial_full_domain=self.initial_full_domain,
        )

        self.cookies: Optional[str] = cookies
        self.data: Optional[str] = data
        self.headers: Optional[str] = headers

    @property
    def initial_full_domain(self) -> str:
        return self.initial_link.url.domain

    def scrap(self) -> ScrapResult:
        start_timestamp = time.time()
        scrapped_link: List[Finding] = list()
        to_be_scrapped: List[Finding] = [self.initial_link]
        iteration_counter: int = 1

        # Ca faut multithread bonhomme
        while len(to_be_scrapped) > 0:
            if self.maximum_iteration > 0 and iteration_counter > self.maximum_iteration:
                break

            current_finding: Finding = to_be_scrapped.pop()
            current_finding.scrapped = True
            scrapped_link.append(current_finding)

            if current_finding.url is None:
                Logger.warning(f"Could not parse {current_finding.path}, could not identify url.")
                continue

            if current_finding.url.domain != self.initial_full_domain:
                continue

            iteration_counter += 1
            findings: List[Finding] = self.http_session.parse(current_finding)
            for found_finding in findings:

                if found_finding in scrapped_link:
                    continue

                if found_finding in to_be_scrapped:
                    continue

                to_be_scrapped.append(found_finding)

        scrapped_link = self.filter_manager.apply_filters(scrapped_link)
        to_be_scrapped = self.filter_manager.apply_filters(to_be_scrapped)

        end_timestamp: float = time.time()
        duration: float = end_timestamp - start_timestamp

        scrap_result = ScrapResult(
            scrapped_link, to_be_scrapped, iteration_counter - 1, start_timestamp, end_timestamp, duration
        )

        return scrap_result


def main():
    parser = setup_arguments_parser()
    args = parse_arguments(parser)

    scrap_result = Spiderer(
        args["target"],
        args["max_iteration"],
        args["verbose"],
        args["timeout"],
        args["allowed_extensions"],
        args["allowed_status_code"],
        args["excluded_extensions"],
        args["excluded_status_code"],
        args["remove_external"],
        args["cookies"],
        args["data"],
        args["headers"],
    ).scrap()

    if args.get("json", "") != "":
        dict_res = asdict(scrap_result)
        if args["json"] is not None:
            with open(args["json"], "w") as f:
                json.dump(dict_res, indent=4, fp=f)
        Logger.info(json.dumps(dict_res, indent=4))
    else:
        # Removes duplicates among scrapped and not scrapped links
        all_links = set(scrap_result.scrapped_links)
        all_links.update(scrap_result.not_scrapped_links)

        # filters links by source url
        smart_from_dict = dict()
        for link in all_links:
            if link.from_url is None:
                continue
            smart_from_dict.setdefault(link.from_url, []).append(link)

        # Default print by url source
        for key, value in smart_from_dict.items():
            Logger.info(key)
            for link in value:
                Logger.info(" " * 4, link)

    Logger.result(
        f"Found {scrap_result.links_count} url(s) with {scrap_result.iteration_count} iteration(s) in {scrap_result.duration:.2f} second(s)."
    )


if __name__ == "__main__":
    main()