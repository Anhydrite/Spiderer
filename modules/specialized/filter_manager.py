"""Module de filtrage."""

from typing import List, Optional
from modules.specialized.finding_manager import Finding


class FilterManager:
    def __init__(
        self,
        allowed_extensions: Optional[List[str]] = None,
        allowed_status_code: Optional[List[int]] = None,
        excluded_extensions: Optional[List[str]] = None,
        excluded_status_code: Optional[List[int]] = None,
        remove_external: bool = False,
        initial_full_domain: Optional[str] = None,
    ) -> None:
        self.allowed_extensions = allowed_extensions
        self.allowed_status_code = allowed_status_code
        self.excluded_extensions = excluded_extensions
        self.excluded_status_code = excluded_status_code
        self.remove_external = remove_external
        self.initial_full_domain = initial_full_domain

    def apply_filters(self, findings: List[Finding]) -> List[Finding]:
        findings = self._filter_by_extension(findings)
        findings = self._filter_by_status_code(findings)
        findings = self._filter_external_links(findings)
        return findings

    def _filter_external_links(self, findings: List[Finding]) -> List[Finding]:
        if not self.remove_external:
            return findings
        return [finding for finding in findings if finding.url.domain == self.initial_full_domain]

    def _filter_by_extension(self, findings: List[Finding]) -> List[Finding]:
        filtered_findings: List[Finding] = list()

        for finding in findings:
            if self.excluded_extensions and finding.url.extension in self.excluded_extensions:
                continue
            if self.allowed_extensions and finding.url.extension not in self.allowed_extensions:
                continue

            filtered_findings.append(finding)

        return filtered_findings

    def _filter_by_status_code(self, findings: List[Finding]) -> List[Finding]:
        filtered_findings: List[Finding] = list()

        for finding in findings:
            if self.excluded_status_code and finding.status_code in self.excluded_status_code:
                continue
            if self.allowed_status_code and finding.status_code not in self.allowed_status_code:
                continue

            filtered_findings.append(finding)

        return filtered_findings